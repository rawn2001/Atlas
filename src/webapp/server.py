"""Application web de démonstration — Personal Knowledge & Reasoning Agent (backend FastAPI + frontend statique).

Lancement : `python -m webapp.server` depuis `src/` (ou `start_demo.bat`). Interface : http://127.0.0.1:8000

- Les modèles sont chargés UNE fois, en arrière-plan, au démarrage (l'interface affiche l'avancement).
- Toutes les opérations GPU (questions, imports, quiz LLM) sont sérialisées par un verrou : une RTX 2050 (4 Go) ne
  supporte pas deux inférences simultanées.
- Authentification JWT ; utilisateurs, conversations, tâches → PostgreSQL Neon (DATABASE_URL) ou SQLite locale.
- Graphe : NetworkX en mémoire (toujours) + Neo4j si NEO4J_URI / NEO4J_USERNAME / NEO4J_PASSWORD sont définis.
"""

from __future__ import annotations

import json
import os
import queue
import shutil
import sys
import threading
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
os.environ.setdefault("PKA_PROJECT_ROOT", str(ROOT))


def _load_dotenv(path: Path) -> None:
    """Lecture minimale de `.env` (KEY=VALUE) sans dépendance ; les variables déjà définies ne sont pas écrasées."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        v = v.strip().strip('"').strip("'")
        if k.strip() and v and k.strip() not in os.environ:
            os.environ[k.strip()] = v


_load_dotenv(ROOT / ".env")

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Request, UploadFile  # noqa: E402
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from core.config import load_settings  # noqa: E402
from core.io import get_logger, read_json, write_json  # noqa: E402

from .auth import EMAIL_RE, TokenService, hash_password, password_problems, verify_password  # noqa: E402
from .db import AppConversation, AppDocument, AppJob, AppMessage, AppQuizResult, AppUser, make_engine  # noqa: E402
from . import services as SV  # noqa: E402

log = get_logger("webapp")
STAGES = [("validation", "Validation du fichier"), ("extraction", "Extraction native (M1)"), ("ocr", "Routage + OCR"),
          ("chunking", "Nettoyage & chunking (M2)"), ("embedding", "Embeddings bge-m3 + index FAISS/BM25"),
          ("graph", "Knowledge graph & relations"), ("neo4j", "Synchronisation Neo4j")]


# ============================================================================================ état d'exécution
class Runtime:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.settings = load_settings(root / "configs" / "config.yaml", root)
        self.engine, self.Session, self.db_info = make_engine(self.settings.artifacts_dir)
        self.tokens = TokenService(self.settings.artifacts_dir)
        self.platform = None
        self.phase, self.message, self.error = "starting", "Démarrage…", None
        self.t0, self.ready_at = time.time(), None
        self.gpu = threading.RLock()
        self.jobs: dict[str, dict] = {}
        self.neo4j_state: dict = {"status": "unknown"}
        self._neo4j_cache: tuple[float, dict] | None = None

    # ---------------------------------------------------------------- chargement en arrière-plan
    def start(self) -> None:
        threading.Thread(target=self._load, daemon=True, name="platform-loader").start()

    def _load(self) -> None:
        try:
            from agents.platform import KnowledgePlatform

            from .kaggle_import import import_kaggle_results
            self.phase, self.message = "loading", "Import des résultats Kaggle (M1 + M2, DeepSeek-OCR)…"
            imp = import_kaggle_results(self.root)
            log.info("Import Kaggle : %s", imp)
            self.phase, self.message = "loading", "Chargement des modèles (bge-m3, reranker, LLM) et des index…"
            with self.gpu:
                self.platform = KnowledgePlatform.open(self.settings)
            self._sync_documents_table()
            self.phase, self.message, self.ready_at = "ready", "Prêt", time.time()
            log.info("Plateforme prête en %.1f s", self.ready_at - self.t0)
            self.auto_sync_neo4j()
        except Exception as exc:
            self.phase, self.error = "error", f"{type(exc).__name__}: {exc}"
            self.message = "Échec du chargement"
            log.error("Échec du chargement : %s\n%s", exc, traceback.format_exc())

    def _sync_documents_table(self) -> None:
        store = self.platform.store
        with self.Session() as s:
            known = {d.document_id for d in s.query(AppDocument)}
            for d in store.active_documents():
                if d not in known:
                    m = store.documents[d]
                    s.add(AppDocument(document_id=d, owner_id=None, original_name=m.get("file_name") or d,
                                      source="kaggle" if m.get("source") == "dataset" else (m.get("source") or "upload")))
            s.commit()

    # ---------------------------------------------------------------- accès
    def P(self):
        if self.phase != "ready":
            raise HTTPException(503, {"phase": self.phase, "message": self.message, "error": self.error})
        return self.platform

    def allowed_docs(self, user_id: str) -> list[str]:
        active = set(self.platform.store.active_documents())
        with self.Session() as s:
            rows = s.query(AppDocument).all()
        return sorted(r.document_id for r in rows if r.document_id in active and (r.owner_id is None or r.owner_id == user_id))

    def owner_of(self, doc_id: str) -> str | None:
        with self.Session() as s:
            d = s.get(AppDocument, doc_id)
            return d.owner_id if d else None

    # ---------------------------------------------------------------- Neo4j
    def neo4j_status(self, force: bool = False) -> dict:
        from knowledge_graph.neo4j_adapter import Neo4jAdapter, neo4j_env
        env = neo4j_env()
        if env is None:
            return {"configured": False, "connected": False, "detail": "NEO4J_URI / NEO4J_USERNAME / NEO4J_PASSWORD non définis (.env)",
                    "sync": self.neo4j_state}
        if self._neo4j_cache and not force and time.time() - self._neo4j_cache[0] < 30:
            return {**self._neo4j_cache[1], "sync": self.neo4j_state}
        out = {"configured": True, "uri_host": env["uri"].split("://")[-1].split("/")[0], "database": env["database"]}
        try:
            with Neo4jAdapter.from_env() as ad:
                ok, msg = ad.is_available()
                out.update(connected=ok, detail=msg)
                if ok:
                    rows = ad.run("MATCH (n) RETURN labels(n)[0] AS label, count(*) AS n")
                    rels = ad.run("MATCH ()-[e]->() RETURN type(e) AS t, count(*) AS n")
                    out["nodes"] = {r["label"]: r["n"] for r in rows}
                    out["relationships"] = {r["t"]: r["n"] for r in rels}
        except Exception as exc:
            out.update(connected=False, detail=f"{type(exc).__name__}: {str(exc)[:200]}")
        self._neo4j_cache = (time.time(), out)
        return {**out, "sync": self.neo4j_state}

    def auto_sync_neo4j(self) -> None:
        from knowledge_graph.neo4j_adapter import neo4j_env
        if neo4j_env() is None or self.platform is None or self.platform.kg is None:
            self.neo4j_state = {"status": "SKIP", "detail": "Neo4j non configuré"}
            return
        marker = self.settings.artifacts_dir / "neo4j_sync.json"
        fp = self.platform.kg.fingerprint()
        if (read_json(marker, {}) or {}).get("fingerprint") == fp:
            self.neo4j_state = {"status": "PASS", "detail": "graphe déjà synchronisé (empreinte identique)", **read_json(marker, {})}
            return
        threading.Thread(target=self.sync_neo4j_now, daemon=True, name="neo4j-sync").start()

    def sync_neo4j_now(self) -> dict:
        self.neo4j_state = {"status": "RUNNING", "detail": "import MERGE par lots en cours…", "started_at": time.time()}
        t0 = time.time()
        try:
            res = self.platform.sync_neo4j(None)
        except Exception as exc:
            res = {"status": "FAIL", "detail": f"{type(exc).__name__}: {exc}"}
        res["seconds"] = round(time.time() - t0, 1)
        self.neo4j_state = {k: v for k, v in res.items() if k != "verify"} | {"consistent": (res.get("verify") or {}).get("consistent")}
        if res.get("status") in ("PASS", "WARN"):
            write_json(self.settings.artifacts_dir / "neo4j_sync.json",
                       {"fingerprint": self.platform.kg.fingerprint(), "at": time.time(), "counts": res.get("counts")})
        self._neo4j_cache = None
        return res


RT: Runtime | None = None


# ============================================================================================ schémas
class RegisterIn(BaseModel):
    full_name: str = Field(min_length=2, max_length=120)
    email: str = Field(max_length=254)
    password: str = Field(max_length=200)


class LoginIn(BaseModel):
    email: str
    password: str


class ChatIn(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    document_ids: list[str] | None = None
    conversation_id: str | None = None
    format: str | None = None


class ExplainIn(BaseModel):
    kind: str = "slide"
    number: int
    language: str = "fr"


class StudioIn(BaseModel):
    document_ids: list[str] = Field(min_length=1)
    n: int = Field(8, ge=1, le=30)
    mode: str = "extractive"           # extractive | llm
    difficulty: str = "medium"
    language: str = "fr"
    format: str = "md"


class ResultIn(BaseModel):
    kind: str = "quiz"
    score: int
    total: int
    document_ids: list[str] = []


class CypherIn(BaseModel):
    name: str
    params: dict = {}


# ============================================================================================ application
def create_app(root: Path = ROOT, start_loading: bool = True) -> FastAPI:
    global RT
    RT = Runtime(root)
    if start_loading:
        RT.start()
    app = FastAPI(title="Personal Knowledge & Reasoning Agent — Démo", version="2.2")

    def db():
        s = RT.Session()
        try:
            yield s
        finally:
            s.close()

    def user(authorization: str = Header(None), s=Depends(db)) -> AppUser:
        if not authorization or not authorization.lower().startswith("bearer "):
            raise HTTPException(401, "authentification requise")
        try:
            claims = RT.tokens.decode(authorization.split(" ", 1)[1])
        except Exception:
            raise HTTPException(401, "session expirée ou jeton invalide")
        u = s.get(AppUser, claims["sub"])
        if u is None:
            raise HTTPException(401, "utilisateur inconnu")
        return u

    def user_out(u: AppUser) -> dict:
        return {"user_id": u.user_id, "email": u.email, "full_name": u.full_name, "created_at": u.created_at}

    def check_docs(u: AppUser, ids: list[str]) -> list[str]:
        allowed = set(RT.allowed_docs(u.user_id))
        bad = [d for d in ids if d not in allowed]
        if bad:
            raise HTTPException(403, f"documents inaccessibles : {bad}")
        return ids

    # ------------------------------------------------------------------ statut & authentification
    @app.get("/api/status")
    def status():
        return {"phase": RT.phase, "message": RT.message, "error": RT.error, "elapsed_s": round(time.time() - RT.t0, 1),
                "ready_in_s": round(RT.ready_at - RT.t0, 1) if RT.ready_at else None, "database": RT.db_info,
                "index_actions": RT.platform.status.index_actions if RT.platform else []}

    @app.post("/api/auth/register")
    def register(body: RegisterIn, s=Depends(db)):
        email = body.email.strip().lower()
        if not EMAIL_RE.match(email):
            raise HTTPException(422, "adresse e-mail invalide")
        probs = password_problems(body.password)
        if probs:
            raise HTTPException(422, "mot de passe trop faible : " + ", ".join(probs))
        if s.query(AppUser).filter_by(email=email).first():
            raise HTTPException(409, "un compte existe déjà avec cette adresse")
        u = AppUser(email=email, full_name=body.full_name.strip(), password_hash=hash_password(body.password), last_login=time.time())
        s.add(u)
        s.commit()
        return {"token": RT.tokens.issue(u.user_id, u.email), "user": user_out(u)}

    @app.post("/api/auth/login")
    def login(body: LoginIn, s=Depends(db)):
        u = s.query(AppUser).filter_by(email=body.email.strip().lower()).first()
        if u is None or not verify_password(body.password, u.password_hash):
            raise HTTPException(401, "e-mail ou mot de passe incorrect")
        u.last_login = time.time()
        s.commit()
        return {"token": RT.tokens.issue(u.user_id, u.email), "user": user_out(u)}

    @app.get("/api/auth/me")
    def me(u: AppUser = Depends(user)):
        return user_out(u)

    # ------------------------------------------------------------------ tableau de bord
    @app.get("/api/dashboard")
    def dashboard(u: AppUser = Depends(user), s=Depends(db)):
        p = RT.P()
        docs = RT.allowed_docs(u.user_id)
        cards = [SV.doc_card(p.store, d) for d in docs]
        kg = p.kg.stats() if p.kg else {}
        by_domain: dict[str, int] = {}
        for c in cards:
            by_domain[c["domain"]] = by_domain.get(c["domain"], 0) + 1
        convs = s.query(AppConversation).filter_by(user_id=u.user_id).order_by(AppConversation.updated_at.desc()).limit(5).all()
        quiz = s.query(AppQuizResult).filter_by(user_id=u.user_id).order_by(AppQuizResult.created_at.desc()).limit(10).all()
        mine = [c for c in cards if RT.owner_of(c["document_id"]) == u.user_id]
        summ = SV.kaggle_reports(RT.root)["summary"]
        return {"user": user_out(u),
                "counts": {"documents": len(cards), "chunks": sum(c["chunks"] for c in cards),
                           "pages": sum(c["pages"] or 0 for c in cards), "slides": sum(c["slides"] or 0 for c in cards),
                           "ocr_chunks": sum(c["ocr_chunks"] for c in cards), "concepts": kg.get("nodes_by_label", {}).get("Concept", 0),
                           "entities": kg.get("nodes_by_label", {}).get("Entity", 0), "graph_nodes": kg.get("nodes"),
                           "graph_edges": kg.get("edges"), "my_uploads": len(mine)},
                "by_domain": by_domain, "recent_uploads": mine[-5:],
                "conversations": [{"id": c.conversation_id, "title": c.title, "updated_at": c.updated_at} for c in convs],
                "quiz_history": [{"score": q.score, "total": q.total, "kind": q.kind, "at": q.created_at, "documents": q.document_ids} for q in quiz],
                "kaggle": {"run_id": summ.get("run_id"), "mrr": next((a["MRR"] for a in summ.get("retrieval_evaluation_split", {}).get("aggregate", [])
                                                                      if "rerank" in a.get("method", "")), None),
                           "answered_rate": summ.get("generation", {}).get("answered_rate"),
                           "faithfulness": summ.get("generation", {}).get("faithfulness_mean_supported_ratio"),
                           "citation_doc_precision": summ.get("generation", {}).get("citation_document_precision"),
                           "ooc_refusal": summ.get("generation", {}).get("ooc_refusal_rate_end_to_end")},
                "models": {"embedder": p.status.embedder.get("loaded"), "embedder_device": p.status.embedder.get("device"),
                           "reranker": p.status.reranker.get("loaded"), "reranker_device": p.status.reranker.get("device"),
                           "llm": p.status.llm.get("loaded"), "llm_is_fallback": p.status.llm.get("is_fallback"),
                           "embedder_is_fallback": p.status.embedder.get("is_fallback"), "reranker_is_fallback": p.status.reranker.get("is_fallback"),
                           "engine": p.orchestrator.engine},
                "suggestions": SUGGESTIONS}

    # ------------------------------------------------------------------ documents
    @app.get("/api/documents")
    def documents(u: AppUser = Depends(user)):
        p = RT.P()
        out = []
        for d in RT.allowed_docs(u.user_id):
            c = SV.doc_card(p.store, d)
            c["mine"] = RT.owner_of(d) == u.user_id
            out.append(c)
        return out

    @app.get("/api/documents/{doc_id}")
    def document(doc_id: str, u: AppUser = Depends(user)):
        from intelligence_studio.generators import summarize

        from .kaggle_import import kaggle_document_details
        p = RT.P()
        check_docs(u, [doc_id])
        card = SV.doc_card(p.store, doc_id)
        card["mine"] = RT.owner_of(doc_id) == u.user_id
        chunks = [{"chunk_id": c["chunk_id"], "location": p.store.location(c), "section": c.get("section_title"),
                   "content_type": c.get("content_type"), "methods": c.get("extraction_methods"), "language": c.get("detected_language"),
                   "tokens": c.get("token_count"), "text": c["chunk_text"][:1500]} for c in p.store.by_document(doc_id)]
        related = p.kg.related_documents(doc_id, set(RT.allowed_docs(u.user_id)), top=6) if p.kg else []
        for r in related:
            r["title"] = p.store.documents[r["document_id"]].get("title")
        summ = summarize(p.store, [doc_id], "document", 6)
        return {**card, "units": SV.unit_index(p.store, doc_id), "chunk_list": chunks, "related": related, "summary": summ,
                "kaggle": kaggle_document_details(RT.root, doc_id)}

    @app.post("/api/documents/{doc_id}/explain")
    def explain(doc_id: str, body: ExplainIn, u: AppUser = Depends(user)):
        p = RT.P()
        check_docs(u, [doc_id])
        t0 = time.time()
        with RT.gpu:
            try:
                res = SV.explain_unit(p, doc_id, body.kind, body.number, body.language)
            except KeyError as exc:
                raise HTTPException(404, str(exc))
        res["sources"] = [{**s_, "text": s_["text"][:700]} for s_ in res["sources"]]
        return {**res, "seconds": round(time.time() - t0, 2)}

    @app.get("/api/documents/{doc_id}/file")
    def document_file(doc_id: str, u: AppUser = Depends(user), s=Depends(db)):
        d = s.get(AppDocument, doc_id)
        if d is None or d.owner_id != u.user_id or not d.storage_path or not Path(d.storage_path).exists():
            raise HTTPException(404, "fichier original disponible uniquement pour vos imports")
        return FileResponse(d.storage_path, filename=d.original_name)

    @app.delete("/api/documents/{doc_id}")
    def delete_document(doc_id: str, u: AppUser = Depends(user), s=Depends(db)):
        p = RT.P()
        d = s.get(AppDocument, doc_id)
        if d is None or d.owner_id != u.user_id:
            raise HTTPException(403, "seuls vos documents importés peuvent être supprimés")
        with RT.gpu:
            res = p.delete_document(doc_id)
        try:
            from knowledge_graph.neo4j_adapter import Neo4jAdapter
            ad = Neo4jAdapter.from_env()
            if ad is not None:
                with ad:
                    ad.delete_document(doc_id)
                res["neo4j"] = "supprimé"
        except Exception as exc:
            res["neo4j"] = f"échec : {exc}"
        s.delete(d)
        s.commit()
        return res

    # ------------------------------------------------------------------ import (pipeline complet)
    @app.post("/api/upload")
    def upload(file: UploadFile = File(...), ocr: str = Form("light"), u: AppUser = Depends(user), s=Depends(db)):
        RT.P()
        name = Path(file.filename or "document").name
        suffix = Path(name).suffix.lower()
        if suffix not in (".pdf", ".docx", ".pptx"):
            raise HTTPException(415, "formats acceptés : PDF, DOCX, PPTX")
        dest = RT.settings.artifacts_dir / "storage" / u.user_id / str(int(time.time() * 1000)) / name   # nom d'origine conservé
        dest.parent.mkdir(parents=True, exist_ok=True)
        with open(dest, "wb") as f:
            shutil.copyfileobj(file.file, f)
        job = AppJob(user_id=u.user_id, kind="ingestion", status="queued", file_name=name,
                     stages=[{"key": k, "label": lbl, "status": "pending", "detail": "", "seconds": None} for k, lbl in STAGES])
        s.add(job)
        s.commit()
        jid = job.job_id
        RT.jobs[jid] = {"job_id": jid, "file_name": name, "status": "queued", "stages": job.stages, "result": None, "error": None,
                        "created_at": time.time(), "size_kb": round(dest.stat().st_size / 1024, 1), "ocr": ocr}
        threading.Thread(target=_run_ingestion, args=(jid, dest, u.user_id, name, ocr), daemon=True).start()
        return RT.jobs[jid]

    def _run_ingestion(jid: str, path: Path, uid: str, name: str, ocr: str) -> None:
        J = RT.jobs[jid]
        starts: dict[str, float] = {}

        def progress(stage: str, st: str, detail: str = "") -> None:
            for x in J["stages"]:
                if x["key"] == stage:
                    if st == "running" and stage not in starts:
                        starts[stage] = time.time()
                    x["status"], x["detail"] = st, detail
                    if st != "running":
                        x["seconds"] = round(time.time() - starts.get(stage, time.time()), 2)
        J["status"] = "waiting_gpu"
        with RT.gpu:
            J["status"] = "running"
            try:
                res = RT.platform.add_document(path, ocr=("none" if ocr == "none" else "light"), progress=progress)
                if res["status"] == "added":
                    with RT.Session() as s:
                        s.add(AppDocument(document_id=res["document_id"], owner_id=uid, original_name=name, source="upload",
                                          storage_path=str(path)))
                        s.commit()
                    if RT.neo4j_state.get("status") in ("PASS", "WARN"):
                        write_json(RT.settings.artifacts_dir / "neo4j_sync.json",
                                   {"fingerprint": RT.platform.kg.fingerprint(), "at": time.time(), "incremental": True})
                    RT._neo4j_cache = None
                res["card"] = SV.doc_card(RT.platform.store, res["document_id"])
                for r in res.get("related_documents") or []:
                    r["title"] = RT.platform.store.documents[r["document_id"]].get("title")
                J["result"], J["status"] = res, ("done" if res["status"] == "added" else "duplicate")
                for x in J["stages"]:
                    if x["status"] == "pending":
                        x["status"] = "skip" if res["status"] != "added" else x["status"]
            except Exception as exc:
                log.error("import en échec : %s\n%s", exc, traceback.format_exc())
                J["status"], J["error"] = "failed", f"{type(exc).__name__}: {exc}"
                for x in J["stages"]:
                    if x["status"] == "running":
                        x["status"] = "failed"
        with RT.Session() as s:
            job = s.get(AppJob, jid)
            if job:
                job.status, job.stages, job.updated_at = J["status"], J["stages"], time.time()
                job.result = {k: v for k, v in (J["result"] or {}).items() if k in ("document_id", "status", "chunks", "seconds", "timings", "ocr")} \
                    | ({"error": J["error"]} if J["error"] else {})
                s.commit()

    @app.get("/api/jobs/{jid}")
    def job(jid: str, u: AppUser = Depends(user), s=Depends(db)):
        if jid in RT.jobs:
            return RT.jobs[jid]
        j = s.get(AppJob, jid)
        if j is None or j.user_id != u.user_id:
            raise HTTPException(404, "tâche introuvable")
        return {"job_id": j.job_id, "file_name": j.file_name, "status": j.status, "stages": j.stages, "result": j.result}

    @app.get("/api/jobs")
    def jobs(u: AppUser = Depends(user), s=Depends(db)):
        rows = s.query(AppJob).filter_by(user_id=u.user_id).order_by(AppJob.created_at.desc()).limit(20).all()
        return [{"job_id": j.job_id, "file_name": j.file_name, "status": RT.jobs.get(j.job_id, {}).get("status", j.status),
                 "created_at": j.created_at, "result": j.result} for j in rows]

    # ------------------------------------------------------------------ chat (agents en direct, SSE)
    @app.post("/api/chat/stream")
    def chat_stream(body: ChatIn, u: AppUser = Depends(user), s=Depends(db)):
        p = RT.P()
        allowed = RT.allowed_docs(u.user_id)
        sel = check_docs(u, body.document_ids) if body.document_ids else allowed
        if not sel:
            raise HTTPException(422, "aucune source sélectionnée")
        if set(sel) == set(allowed):
            mode, docs = ("GLOBAL", None) if set(allowed) == set(p.store.active_documents()) else ("SELECTED_DOCUMENTS", allowed)
        elif len(sel) == 1:
            mode, docs = "DOCUMENT", sel
        else:
            mode, docs = "SELECTED_DOCUMENTS", sel
        conv_id = body.conversation_id
        if conv_id:
            conv = s.get(AppConversation, conv_id)
            if conv is None or conv.user_id != u.user_id:
                raise HTTPException(404, "conversation introuvable")
        else:
            conv_id = p.memory.new_session(u.user_id, None)
            s.add(AppConversation(conversation_id=conv_id, user_id=u.user_id, title=body.question[:80]))
            s.commit()
        q: queue.Queue = queue.Queue()

        def worker():
            try:
                q.put({"event": "queued", "conversation_id": conv_id, "mode": mode, "n_documents": len(docs) if docs else len(allowed)})
                with RT.gpu:
                    q.put({"event": "started"})
                    p.orchestrator.on_event = q.put
                    try:
                        res = p.ask(body.question, mode, docs, None, conv_id, body.format)
                    finally:
                        p.orchestrator.on_event = None
                res["citations"] = [SV.enrich_citation(p.store, c) for c in res["citations"]]
                res["evidence"] = [{**e, "location": p.store.location(p.store.chunks.get(e.get("chunk_id"), {})) if e.get("chunk_id") in p.store.chunks else None}
                                   for e in res.get("evidence", [])]
                res["mode"], res["conversation_id"] = mode, conv_id
                res["backend"] = {"llm": p.status.llm.get("loaded"), "embedder": p.status.embedder.get("loaded"),
                                  "reranker": p.status.reranker.get("loaded"), "engine": p.orchestrator.engine}
                with RT.Session() as s2:
                    s2.add(AppMessage(conversation_id=conv_id, role="user", content=body.question, payload={"document_ids": body.document_ids}))
                    s2.add(AppMessage(conversation_id=conv_id, role="assistant", content=(res.get("answer") or {}).get("text", ""),
                                      payload=_slim(res)))
                    c = s2.get(AppConversation, conv_id)
                    if c:
                        c.updated_at = time.time()
                    s2.commit()
                q.put({"event": "final", "result": res})
            except Exception as exc:
                log.error("chat en échec : %s\n%s", exc, traceback.format_exc())
                q.put({"event": "error", "error": f"{type(exc).__name__}: {exc}"})
            finally:
                q.put(None)

        threading.Thread(target=worker, daemon=True).start()

        def gen():
            while True:
                try:
                    ev = q.get(timeout=15)
                except queue.Empty:
                    yield ": keep-alive\n\n"
                    continue
                if ev is None:
                    break
                yield f"data: {json.dumps(ev, ensure_ascii=False, default=str)}\n\n"
        return StreamingResponse(gen(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @app.get("/api/conversations")
    def conversations(u: AppUser = Depends(user), s=Depends(db)):
        rows = s.query(AppConversation).filter_by(user_id=u.user_id).order_by(AppConversation.updated_at.desc()).limit(50).all()
        return [{"id": c.conversation_id, "title": c.title, "updated_at": c.updated_at} for c in rows]

    @app.get("/api/conversations/{cid}")
    def conversation(cid: str, u: AppUser = Depends(user), s=Depends(db)):
        c = s.get(AppConversation, cid)
        if c is None or c.user_id != u.user_id:
            raise HTTPException(404, "conversation introuvable")
        msgs = s.query(AppMessage).filter_by(conversation_id=cid).order_by(AppMessage.created_at).all()
        return {"id": cid, "title": c.title, "messages": [{"role": m.role, "content": m.content, "payload": m.payload, "at": m.created_at} for m in msgs]}

    @app.delete("/api/conversations/{cid}")
    def delete_conversation(cid: str, u: AppUser = Depends(user), s=Depends(db)):
        c = s.get(AppConversation, cid)
        if c is None or c.user_id != u.user_id:
            raise HTTPException(404, "conversation introuvable")
        s.query(AppMessage).filter_by(conversation_id=cid).delete()
        s.delete(c)
        s.commit()
        return {"deleted": cid}

    # ------------------------------------------------------------------ graphe
    @app.get("/api/graph/overview")
    def graph_overview(min_shared: int = 3, u: AppUser = Depends(user)):
        p = RT.P()
        allowed = RT.allowed_docs(u.user_id)
        nodes = []
        for d in allowed:
            c = SV.doc_card(p.store, d)
            nodes.append({"id": d, "title": c["title"], "domain": c["domain"], "file_type": c["file_type"], "chunks": c["chunks"],
                          "source": c["source"], "mine": RT.owner_of(d) == u.user_id})
        rels = p.kg.document_relations(set(allowed), min_shared=min_shared) if p.kg else []
        return {"nodes": nodes, "edges": rels, "stats": {k: v for k, v in (p.kg.stats() if p.kg else {}).items()
                                                          if k in ("nodes", "edges", "nodes_by_label", "edges_by_type", "similar_to_model")}}

    @app.get("/api/graph/document/{doc_id}")
    def graph_document(doc_id: str, max_concepts: int = 35, u: AppUser = Depends(user)):
        p = RT.P()
        check_docs(u, [doc_id])
        sub = p.kg.subgraph_for_documents({doc_id}, max_concepts)
        nodes = [{"id": n, "label": a.get("label"), "name": a.get("name") or a.get("title") or n, "df": a.get("df"),
                  "documents": len(a.get("documents") or [])} for n, a in sub.nodes(data=True)]
        edges = [{"source": x, "target": y, "type": k, "npmi": a.get("npmi")} for x, y, k, a in sub.edges(keys=True, data=True)]
        return {"nodes": nodes, "edges": edges}

    @app.get("/api/graph/concepts")
    def graph_concepts(q: str, u: AppUser = Depends(user)):
        p = RT.P()
        allowed = set(RT.allowed_docs(u.user_id))
        out = []
        for k in p.kg.find_concepts(q, allowed)[:8]:
            a = p.kg.g.nodes[k]
            docs = p.kg.documents_for_concept(k, allowed)
            out.append({"id": k, "name": a.get("name"), "kind": a.get("label"), "aliases": a.get("aliases"),
                        "documents": [{"document_id": d, "title": p.store.documents[d].get("title")} for d in docs[:12]],
                        "neighbors": p.kg.concept_neighbors(k, allowed_docs=allowed, limit=10)})
        return out

    # ------------------------------------------------------------------ Neo4j
    @app.get("/api/neo4j/status")
    def neo4j_status(force: bool = False, u: AppUser = Depends(user)):
        return RT.neo4j_status(force)

    @app.post("/api/neo4j/sync")
    def neo4j_sync(u: AppUser = Depends(user)):
        RT.P()
        if RT.neo4j_state.get("status") == "RUNNING":
            return RT.neo4j_state
        threading.Thread(target=RT.sync_neo4j_now, daemon=True).start()
        time.sleep(0.2)
        return RT.neo4j_state

    @app.post("/api/neo4j/query")
    def neo4j_query(body: CypherIn, u: AppUser = Depends(user)):
        """Requêtes Cypher PRÉDÉFINIES (pas de Cypher libre : sécurité), exécutées sur la vraie base Neo4j."""
        from knowledge_graph.neo4j_adapter import Neo4jAdapter
        allowed = RT.allowed_docs(u.user_id)
        q = NEO4J_QUERIES.get(body.name)
        if q is None:
            raise HTTPException(404, "requête inconnue")
        params = {k: v for k, v in (body.params or {}).items() if k in q["params"]}
        for k in q["params"]:
            if k.startswith("doc") and params.get(k) and params[k] not in allowed:
                raise HTTPException(403, "document inaccessible")
        params["allowed"] = [f"doc:{d}" for d in allowed]
        params["allowed_ids"] = allowed
        ad = Neo4jAdapter.from_env()
        if ad is None:
            raise HTTPException(409, "Neo4j non configuré (.env)")
        t0 = time.time()
        with ad:
            ok, msg = ad.is_available()
            if not ok:
                raise HTTPException(502, f"Neo4j injoignable : {msg}")
            rows = ad.run(q["cypher"], **params)
        return {"name": body.name, "cypher": q["cypher"], "rows": rows[:200], "ms": round((time.time() - t0) * 1000, 1)}

    @app.get("/api/neo4j/queries")
    def neo4j_queries(u: AppUser = Depends(user)):
        return [{"name": k, "title": v["title"], "params": v["params"], "cypher": v["cypher"]} for k, v in NEO4J_QUERIES.items()]

    # ------------------------------------------------------------------ studio
    @app.post("/api/studio/quiz")
    def studio_quiz(body: StudioIn, u: AppUser = Depends(user)):
        from intelligence_studio.generators import generate_quiz
        p = RT.P()
        check_docs(u, body.document_ids)
        t0 = time.time()
        if body.mode == "llm":
            with RT.gpu:
                res = SV.llm_quiz(p, body.document_ids, min(body.n, 10), body.language, seed=int(time.time()) % 1000)
            if not res["items"]:
                res = {**generate_quiz(p.store, p.kg, body.document_ids, body.n, difficulty=body.difficulty, language=body.language,
                                       seed=int(time.time()) % 1000), "fallback_from_llm": res.get("warning") or "aucune question LLM valide"}
        else:
            res = generate_quiz(p.store, p.kg, body.document_ids, body.n, difficulty=body.difficulty, language=body.language,
                                seed=int(time.time()) % 1000)
        for it in res.get("items", []):
            src = it.get("source") or {}
            if src.get("chunk_id") in p.store.chunks and not src.get("location"):
                src["location"] = p.store.location(p.store.chunks[src["chunk_id"]])
        return {**res, "mode": body.mode, "seconds": round(time.time() - t0, 2)}

    @app.post("/api/studio/flashcards")
    def studio_flashcards(body: StudioIn, u: AppUser = Depends(user)):
        from intelligence_studio.generators import generate_flashcards
        p = RT.P()
        check_docs(u, body.document_ids)
        return generate_flashcards(p.store, p.kg, body.document_ids, max(body.n, 12))

    @app.post("/api/studio/guide")
    def studio_guide(body: StudioIn, u: AppUser = Depends(user)):
        from intelligence_studio.exporters import study_guide_markdown
        from intelligence_studio.generators import generate_study_guide
        p = RT.P()
        check_docs(u, body.document_ids)
        g = generate_study_guide(p.store, p.kg, body.document_ids, body.language)
        title = "Fiche de révision — " + ", ".join(p.store.documents[d].get("title") or d for d in body.document_ids[:3])
        return {**g, "title": title, "markdown": study_guide_markdown(g, title)}

    @app.post("/api/studio/compare")
    def studio_compare(body: StudioIn, u: AppUser = Depends(user)):
        from intelligence_studio.generators import compare_documents
        p = RT.P()
        check_docs(u, body.document_ids)
        if len(body.document_ids) < 2:
            raise HTTPException(422, "sélectionner au moins deux documents")
        return compare_documents(p.store, p.kg, body.document_ids)

    @app.post("/api/studio/export")
    def studio_export(body: StudioIn, u: AppUser = Depends(user)):
        from intelligence_studio.exporters import markdown_to_docx, markdown_to_pdf, study_guide_markdown, write_markdown
        from intelligence_studio.generators import generate_study_guide
        p = RT.P()
        check_docs(u, body.document_ids)
        g = generate_study_guide(p.store, p.kg, body.document_ids, body.language)
        title = "Fiche de révision — " + ", ".join(p.store.documents[d].get("title") or d for d in body.document_ids[:3])
        md = study_guide_markdown(g, title)
        out = RT.settings.artifacts_dir / "exports" / u.user_id / f"fiche_{int(time.time())}.{body.format}"
        out.parent.mkdir(parents=True, exist_ok=True)
        {"md": write_markdown, "docx": markdown_to_docx, "pdf": markdown_to_pdf}.get(body.format, write_markdown)(md, out)
        return FileResponse(out, filename=f"fiche_de_revision.{body.format}")

    @app.post("/api/studio/result")
    def studio_result(body: ResultIn, u: AppUser = Depends(user), s=Depends(db)):
        s.add(AppQuizResult(user_id=u.user_id, kind=body.kind, score=body.score, total=body.total, document_ids=body.document_ids))
        s.commit()
        return {"saved": True}

    # ------------------------------------------------------------------ évaluation & système
    @app.get("/api/evaluation")
    def evaluation(u: AppUser = Depends(user)):
        rep = SV.kaggle_reports(RT.root)
        local = read_json(RT.settings.artifacts_dir / "reports" / "local_calibration.json", None)
        return {**rep, "local_calibration": local}

    @app.get("/api/system")
    def system(u: AppUser = Depends(user)):
        from core.resources import hardware_report
        from ingestion.light_ocr import load_engine
        p = RT.platform
        global _OCR_INFO
        if _OCR_INFO is None:
            eng, desc = load_engine("auto")
            _OCR_INFO = {"available": eng is not None, "engine": eng.name if eng else None, "detail": desc}
        return {"hardware": hardware_report(), "phase": RT.phase, "database": RT.db_info, "neo4j": RT.neo4j_status(),
                "components": {"embedder": p.status.embedder, "reranker": p.status.reranker, "llm": p.status.llm,
                               "ooc": {k: v for k, v in p.status.ooc.items() if k in ("calibrated", "threshold", "validation_balanced_accuracy")},
                               "orchestrator": p.orchestrator.engine} if p else None,
                "index_actions": p.status.index_actions if p else [], "light_ocr": _OCR_INFO,
                "config": {"llm": RT.settings.section("llm"), "embeddings": {k: v for k, v in RT.settings.section("embeddings").items() if k != "local_model_dir"},
                           "reranker": RT.settings.section("reranker"), "citations": RT.settings.section("citations")}}

    @app.exception_handler(HTTPException)
    def http_exc(request: Request, exc: HTTPException):
        return JSONResponse({"detail": exc.detail}, status_code=exc.status_code)

    front = root / "frontend"
    if front.exists():
        app.mount("/", StaticFiles(directory=front, html=True), name="frontend")
    return app


_OCR_INFO: dict | None = None

SUGGESTIONS = [
    {"q": "What is grid computing?", "hint": "tous les documents"},
    {"q": "Quelle est la différence entre DDP et FSDP ?", "hint": "comparaison"},
    {"q": "Quel est le lien entre NAT et PAT ?", "hint": "relation"},
    {"q": "Quelle est la métrique utilisée par RIP ?", "hint": "réseaux"},
    {"q": "Quand une tâche est-elle dite critique ?", "hint": "gestion de projet"},
    {"q": "What is scaled dot-product attention?", "hint": "transformers"},
    {"q": "Compare les avantages de CNN et RNN selon mes cours.", "hint": "hors corpus → refus attendu"},
]

NEO4J_QUERIES = {
    "counts": {"title": "Contenu de la base (labels et relations)", "params": [],
               "cypher": "CALL { MATCH (n) RETURN 'nœud' AS kind, labels(n)[0] AS name, count(*) AS n "
                         "UNION ALL MATCH ()-[e]->() RETURN 'relation' AS kind, type(e) AS name, count(*) AS n } "
                         "RETURN kind, name, n ORDER BY kind, n DESC"},
    "document_links": {"title": "Documents les plus liés (SHARES_CONCEPTS_WITH)", "params": [],
                       "cypher": "MATCH (a:Document)-[r:SHARES_CONCEPTS_WITH]->(b:Document) WHERE a.id IN $allowed AND b.id IN $allowed "
                                 "RETURN a.title AS document_a, b.title AS document_b, r.shared_concepts AS concepts_partages, "
                                 "r.similar_chunks AS passages_similaires, r.examples[0..6] AS exemples ORDER BY r.score DESC LIMIT 25"},
    "shared_concepts": {"title": "Concepts communs à deux documents", "params": ["doc_a", "doc_b"],
                        "cypher": "MATCH (c1:Chunk {document_id: $doc_a})-[:MENTIONS]->(k)<-[:MENTIONS]-(c2:Chunk {document_id: $doc_b}) "
                                  "RETURN k.name AS concept, labels(k)[0] AS type, count(*) AS poids ORDER BY poids DESC LIMIT 30"},
    "concept_documents": {"title": "Documents qui parlent d'un concept", "params": ["name"],
                          "cypher": "MATCH (k) WHERE (k:Concept OR k:Entity) AND (toLower(k.name) = toLower($name) OR "
                                    "toLower($name) IN [a IN coalesce(k.aliases, []) | toLower(a)]) "
                                    "MATCH (c:Chunk)-[:MENTIONS]->(k) WHERE c.document_id IN $allowed_ids "
                                    "MATCH (d:Document {document_id: c.document_id}) "
                                    "RETURN d.title AS document, count(DISTINCT c) AS passages, collect(DISTINCT coalesce(c.page, c.slide))[0..8] AS pages_ou_diapos "
                                    "ORDER BY passages DESC"},
    "similar_passages": {"title": "Passages sémantiquement proches entre documents (SIMILAR_TO, bge-m3)", "params": [],
                         "cypher": "MATCH (a:Chunk)-[r:SIMILAR_TO]->(b:Chunk) WHERE a.document_id IN $allowed_ids AND b.document_id IN $allowed_ids "
                                   "RETURN a.document_id AS doc_a, coalesce(a.page, a.slide) AS loc_a, b.document_id AS doc_b, "
                                   "coalesce(b.page, b.slide) AS loc_b, r.cosine AS cosinus, left(a.preview, 90) AS extrait "
                                   "ORDER BY r.cosine DESC LIMIT 25"},
    "document_structure": {"title": "Structure d'un document (pages/diapos → chunks)", "params": ["doc_a"],
                           "cypher": "MATCH (d:Document {document_id: $doc_a})-[:HAS_PAGE|HAS_SLIDE]->(u)-[:CONTAINS]->(c:Chunk) "
                                     "RETURN labels(u)[0] AS unite, u.number AS numero, count(c) AS chunks ORDER BY numero LIMIT 80"},
}


def _slim(res: dict) -> dict:
    v = res.get("verification") or {}
    return {"answer": res.get("answer"), "citations": res.get("citations"), "trace": res.get("trace"), "ooc": res.get("ooc"),
            "plan": {k: (res.get("plan") or {}).get(k) for k in ("intent", "language", "sub_questions", "comparison_targets")},
            "verification": {"verdict": v.get("verdict"), "supported_ratio": v.get("supported_ratio"),
                             "claims": [{k: c.get(k) for k in ("claim", "cited", "status", "method", "support")} for c in (v.get("claims") or [])][:20],
                             "citation_errors": v.get("citation_errors")},
            "seconds": res.get("seconds"), "mode": res.get("mode"), "backend": res.get("backend"), "errors": res.get("errors")}


def main() -> None:
    import argparse
    import webbrowser

    import uvicorn
    ap = argparse.ArgumentParser(description="Démo — Personal Knowledge & Reasoning Agent")
    ap.add_argument("--host", default=os.environ.get("PKA_HOST", "127.0.0.1"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("PKA_PORT", "8000")))
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    app = create_app()
    if not a.no_browser:
        threading.Timer(2.0, lambda: webbrowser.open(f"http://{a.host}:{a.port}")).start()
    uvicorn.run(app, host=a.host, port=a.port, log_level="info")


if __name__ == "__main__":
    main()
