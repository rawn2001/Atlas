"""M14 — API FastAPI de la plateforme.

Authentification de démonstration : en-tête `X-User-Id` (à remplacer par OIDC/JWT en production).
Permissions : un utilisateur n'accède qu'à SES notebooks et aux documents qu'ils contiennent ; toute question,
recherche ou génération est restreinte à ces documents (vérifié avant l'appel aux modules M4–M13).
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from pydantic import BaseModel, Field

from .db import Conversation, Document, Job, Message, Notebook, User, make_session_factory


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    mode: str = "GLOBAL"
    document_ids: list[str] | None = None
    notebook_id: str | None = None
    conversation_id: str | None = None
    format: str | None = None


class RetrieveRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    mode: str = "GLOBAL"
    document_ids: list[str] | None = None
    notebook_id: str | None = None
    k: int = Field(10, ge=1, le=50)
    method: str = "hybrid"


class StudioRequest(BaseModel):
    document_ids: list[str] = Field(min_length=1)
    n: int = Field(10, ge=1, le=50)
    difficulty: str = "medium"
    level: str = "document"
    language: str = "fr"


class NotebookCreate(BaseModel):
    name: str = Field(min_length=1, max_length=200)


def create_app(platform, database_url: str | None = None, storage_dir: Path | None = None, bootstrap_user: str | None = "demo") -> FastAPI:
    SessionLocal, engine = make_session_factory(database_url)
    storage = Path(storage_dir or tempfile.mkdtemp(prefix="pka_storage_"))
    storage.mkdir(parents=True, exist_ok=True)
    app = FastAPI(title="Personal Knowledge & Reasoning Agent API", version="2.0.0")
    app.state.platform, app.state.SessionLocal = platform, SessionLocal

    def db():
        s = SessionLocal()
        try:
            yield s
        finally:
            s.close()

    def current_user(x_user_id: str = Header(..., alias="X-User-Id"), s=Depends(db)) -> User:
        u = s.get(User, x_user_id)
        if u is None:
            u = User(user_id=x_user_id, display_name=x_user_id)
            s.add(u)
            s.commit()
        return u

    def user_doc_ids(s, user: User) -> set[str]:
        return {d.document_id for nb in s.query(Notebook).filter_by(owner_id=user.user_id) for d in nb.documents if not d.deleted}

    def check_access(s, user: User, mode: str, document_ids: list[str] | None, notebook_id: str | None) -> tuple[str, list[str] | None, str | None]:
        """Traduit la demande en périmètre autorisé. GLOBAL = tous les documents DE L'UTILISATEUR."""
        allowed = user_doc_ids(s, user)
        if not allowed:
            raise HTTPException(403, "aucun document accessible pour cet utilisateur")
        mode = mode.upper()
        if mode == "GLOBAL":
            return "SELECTED_DOCUMENTS", sorted(allowed), None
        if mode == "NOTEBOOK":
            nb = s.get(Notebook, notebook_id or "")
            if nb is None or nb.owner_id != user.user_id:
                raise HTTPException(403, "notebook inaccessible")
            docs = [d.document_id for d in nb.documents if not d.deleted]
            return "SELECTED_DOCUMENTS", docs, notebook_id
        forbidden = [d for d in (document_ids or []) if d not in allowed]
        if forbidden or not document_ids:
            raise HTTPException(403, f"documents inaccessibles : {forbidden or 'liste vide'}")
        return mode, document_ids, None

    # -------- amorçage : les documents du dataset sont rattachés aux notebooks d'un utilisateur de démonstration
    if bootstrap_user:
        s = SessionLocal()
        if s.get(User, bootstrap_user) is None:
            s.add(User(user_id=bootstrap_user, display_name="Démonstration"))
            for nid, nb in platform.store.notebooks.items():
                s.add(Notebook(notebook_id=f"{bootstrap_user}_{nid}", owner_id=bootstrap_user, name=nb["name"]))
                for d in nb["document_ids"]:
                    m = platform.store.documents[d]
                    if not s.get(Document, d):
                        s.add(Document(document_id=d, notebook_id=f"{bootstrap_user}_{nid}", file_name=m.get("file_name") or d,
                                       file_type=m.get("file_type") or "", sha256=m.get("sha256") or "", n_chunks=len(platform.store.by_document(d))))
            s.commit()
        s.close()

    @app.get("/health")
    def health():
        p = app.state.platform
        return {"status": "ok", "documents": len(p.store.active_documents()), "chunks": len(p.store.ordered_ids()),
                "embedder": p.status.embedder.get("loaded"), "embedder_is_fallback": p.status.embedder.get("is_fallback"),
                "reranker": p.status.reranker.get("loaded"), "llm": p.status.llm.get("loaded"), "engine": p.orchestrator.engine}

    @app.post("/notebooks")
    def create_notebook(body: NotebookCreate, user: User = Depends(current_user), s=Depends(db)):
        nb = Notebook(owner_id=user.user_id, name=body.name)
        s.add(nb)
        s.commit()
        return {"notebook_id": nb.notebook_id, "name": nb.name}

    @app.get("/notebooks")
    def list_notebooks(user: User = Depends(current_user), s=Depends(db)):
        return [{"notebook_id": nb.notebook_id, "name": nb.name, "documents": sum(not d.deleted for d in nb.documents)}
                for nb in s.query(Notebook).filter_by(owner_id=user.user_id)]

    @app.get("/notebooks/{notebook_id}/documents")
    def list_documents(notebook_id: str, user: User = Depends(current_user), s=Depends(db)):
        nb = s.get(Notebook, notebook_id)
        if nb is None or nb.owner_id != user.user_id:
            raise HTTPException(404, "notebook introuvable")
        return [{"document_id": d.document_id, "file_name": d.file_name, "file_type": d.file_type, "n_chunks": d.n_chunks}
                for d in nb.documents if not d.deleted]

    @app.post("/notebooks/{notebook_id}/documents")
    def upload_document(notebook_id: str, file: UploadFile = File(...), user: User = Depends(current_user), s=Depends(db)):
        nb = s.get(Notebook, notebook_id)
        if nb is None or nb.owner_id != user.user_id:
            raise HTTPException(404, "notebook introuvable")
        suffix = Path(file.filename or "").suffix.lower()
        if suffix not in (".pdf", ".docx", ".pptx"):
            raise HTTPException(415, "formats acceptés : PDF, DOCX, PPTX")
        dest = storage / user.user_id / (file.filename or f"upload{suffix}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        with open(dest, "wb") as f:
            shutil.copyfileobj(file.file, f)
        job = Job(kind="ingestion", status="running", payload={"file": str(dest), "notebook_id": notebook_id})
        s.add(job)
        s.commit()
        try:
            res = app.state.platform.add_document(dest, notebook_id=notebook_id)
        except Exception as exc:
            job.status, job.result = "failed", {"error": f"{type(exc).__name__}: {exc}"}
            s.commit()
            raise HTTPException(422, f"ingestion impossible : {exc}")
        job.status, job.result = "done", {k: v for k, v in res.items() if k != "chunks"} | {"chunks": res["chunks"]}
        if not s.get(Document, res["document_id"]):
            s.add(Document(document_id=res["document_id"], notebook_id=notebook_id, file_name=file.filename or "", file_type=suffix[1:],
                           sha256=app.state.platform.store.documents[res["document_id"]]["sha256"], storage_path=str(dest), n_chunks=res["chunks"]))
        s.commit()
        return {"job_id": job.job_id, **job.result}

    @app.delete("/documents/{document_id}")
    def delete_document(document_id: str, user: User = Depends(current_user), s=Depends(db)):
        d = s.get(Document, document_id)
        if d is None or d.deleted or d.notebook.owner_id != user.user_id:
            raise HTTPException(404, "document introuvable")
        res = app.state.platform.delete_document(document_id)
        d.deleted = True
        s.commit()
        return res

    @app.post("/route")
    def route(body: ChatRequest, user: User = Depends(current_user), s=Depends(db)):
        mode, docs, nb = check_access(s, user, body.mode, body.document_ids, body.notebook_id)
        return app.state.platform.router.plan(body.question, mode, docs, None).to_dict()

    @app.post("/retrieve")
    def retrieve(body: RetrieveRequest, user: User = Depends(current_user), s=Depends(db)):
        mode, docs, _ = check_access(s, user, body.mode, body.document_ids, body.notebook_id)
        p = app.state.platform
        scope = p.router.resolve_scope(mode, docs, None)
        hits = p.retriever.search(body.query, scope, body.k, body.method)
        return [{**h.to_dict(), "document_id": p.store.chunks[h.chunk_id]["document_id"],
                 "location": p.store.location(p.store.chunks[h.chunk_id]), "text": p.store.chunks[h.chunk_id]["chunk_text"][:500]} for h in hits]

    @app.post("/chat")
    def chat(body: ChatRequest, user: User = Depends(current_user), s=Depends(db)):
        mode, docs, nb = check_access(s, user, body.mode, body.document_ids, body.notebook_id)
        p = app.state.platform
        conv_id = body.conversation_id
        if conv_id:
            conv = s.get(Conversation, conv_id)
            if conv is None or conv.user_id != user.user_id:
                raise HTTPException(404, "conversation introuvable")
        else:
            conv_id = p.memory.new_session(user.user_id, nb)
            s.add(Conversation(conversation_id=conv_id, user_id=user.user_id, notebook_id=nb))
            s.commit()
        res = p.ask(body.question, mode, docs, None, conv_id, body.format)
        s.add(Message(conversation_id=conv_id, role="user", content=body.question))
        s.add(Message(conversation_id=conv_id, role="assistant", content=(res["answer"] or {}).get("text", ""),
                      citations={"items": res["citations"]}))
        s.commit()
        return {"conversation_id": conv_id, **res}

    @app.get("/graph/concepts")
    def graph_concepts(q: str, user: User = Depends(current_user), s=Depends(db)):
        p = app.state.platform
        allowed = user_doc_ids(s, user)
        out = []
        for k in p.kg.find_concepts(q, allowed)[:10]:
            a = p.kg.g.nodes[k]
            out.append({"id": k, "name": a.get("name"), "aliases": a.get("aliases"), "documents": p.kg.documents_for_concept(k, allowed),
                        "neighbors": p.kg.concept_neighbors(k, allowed_docs=allowed, limit=8)})
        return out

    @app.get("/graph/documents/{document_id}/related")
    def graph_related(document_id: str, user: User = Depends(current_user), s=Depends(db)):
        allowed = user_doc_ids(s, user)
        if document_id not in allowed:
            raise HTTPException(403, "document inaccessible")
        return app.state.platform.kg.documents_sharing_concepts(document_id, allowed)

    def _studio_docs(s, user, ids):
        allowed = user_doc_ids(s, user)
        bad = [d for d in ids if d not in allowed]
        if bad:
            raise HTTPException(403, f"documents inaccessibles : {bad}")
        return ids

    @app.post("/studio/summary")
    def studio_summary(body: StudioRequest, user: User = Depends(current_user), s=Depends(db)):
        from intelligence_studio.generators import summarize
        return summarize(app.state.platform.store, _studio_docs(s, user, body.document_ids), body.level, min(body.n, 12))

    @app.post("/studio/quiz")
    def studio_quiz(body: StudioRequest, user: User = Depends(current_user), s=Depends(db)):
        from intelligence_studio.generators import generate_quiz
        p = app.state.platform
        return generate_quiz(p.store, p.kg, _studio_docs(s, user, body.document_ids), body.n, difficulty=body.difficulty, language=body.language)

    @app.post("/studio/flashcards")
    def studio_flashcards(body: StudioRequest, user: User = Depends(current_user), s=Depends(db)):
        from intelligence_studio.generators import generate_flashcards
        p = app.state.platform
        return generate_flashcards(p.store, p.kg, _studio_docs(s, user, body.document_ids), body.n)

    return app
