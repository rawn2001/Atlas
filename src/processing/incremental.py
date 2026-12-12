"""Mode NEW DOCUMENT : exécute les VRAIS pipelines M1 (paquet `ingestion`) et M2 (cellules extraites verbatim)
sur un document importé, dans un espace de travail isolé, puis renumérote ses identifiants pour l'intégrer au corpus.

Les documents existants ne sont jamais modifiés ; l'import est idempotent (SHA-256).
"""

from __future__ import annotations

import contextlib
import io
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any

from core.config import Settings
from core.io import get_logger, read_json, read_jsonl, sha256_file

from .chunk_store import ChunkStore, domain_from_path

log = get_logger("incremental")
M2_CELLS_DIR = Path(__file__).parent / "module2_cells"
SUPPORTED = {".pdf", ".docx", ".pptx"}


def run_module2(work_root: Path, m1_paths: Any, cells: range = range(3, 18), quiet: bool = True) -> dict:
    """Exécute les cellules M2 (3 → 17) dans un espace de noms isolé, avec WORKING = work_root.

    Retourne l'espace de noms (FINAL_CHUNKS, RESULTS, …). Les sorties sont écrites dans work_root/module2_output.
    """
    ns: dict[str, Any] = {"__name__": "__m2_runner__", "PATHS": m1_paths}
    buf = io.StringIO()
    for n in cells:
        src = (M2_CELLS_DIR / f"m2_cell_{n:02d}.py").read_text(encoding="utf-8")
        if n == 3:
            src = re.sub(r'WORKING = Path\(".*?"\)', lambda m: f'WORKING = Path(r"{work_root}")', src)
            src = src.replace("from IPython.display import display, Markdown",
                              "from IPython.display import Markdown\ndef display(*a, **k): pass")
        try:
            with (contextlib.redirect_stdout(buf) if quiet else contextlib.nullcontext()):
                exec(compile(src, f"<M2-cellule-{n}>", "exec"), ns)
        except Exception as exc:
            tail = "\n".join(buf.getvalue().splitlines()[-15:])
            raise RuntimeError(f"Échec du Module 2 (cellule {n}) : {type(exc).__name__}: {exc}\n{tail}") from exc
    return ns


def _remap(obj: Any, old: str, new: str) -> Any:
    """Remplace le préfixe d'identifiant `old` par `new` dans toutes les chaînes d'identifiants (récursif)."""
    pat = re.compile(rf"\b{re.escape(old)}(?=_|\b)")
    if isinstance(obj, str):
        return pat.sub(new, obj) if obj.startswith(old) else obj
    if isinstance(obj, list):
        return [_remap(x, old, new) for x in obj]
    if isinstance(obj, dict):
        return {k: (_remap(v, old, new) if k not in ("chunk_text", "normalized_text", "text_for_embedding", "context_header") else v)
                for k, v in obj.items()}
    return obj


class NewDocumentIngestor:
    """`ocr` : "none" (texte natif seul), "light" (RapidOCR/Tesseract sur PC, voir ingestion.light_ocr) ou
    "deepseek" (DeepSeek-OCR, GPU ≥ 7 Go : Kaggle). `progress(stage, status, detail)` reçoit l'avancement réel."""

    def __init__(self, settings: Settings, run_ocr: bool = False, ocr: str | None = None, progress=None) -> None:
        self.settings = settings
        self.ocr = ocr or ("deepseek" if run_ocr else "none")
        self.run_ocr = self.ocr == "deepseek"
        self.progress = progress or (lambda *a, **k: None)
        self.work_dir = settings.artifacts_dir / "uploads_work"

    def ingest(self, file_path: Path, store: ChunkStore, notebook_id: str | None = None) -> dict:
        """Retourne {"document_id", "status": "added"|"already_present", "chunks": [...], "timings": {...}}."""
        P = self.progress
        file_path = Path(file_path)
        P("validation", "running", file_path.name)
        if file_path.suffix.lower() not in SUPPORTED:
            raise ValueError(f"Format non supporté : {file_path.suffix} (attendu : PDF, DOCX, PPTX)")
        if not file_path.exists():
            raise FileNotFoundError(file_path)
        sha = sha256_file(file_path)
        existing = store.find_by_sha(sha)
        if existing:
            P("validation", "done", f"déjà présent : {existing} (SHA-256 identique)")
            return {"document_id": existing, "status": "already_present", "chunks": store.by_document(existing), "timings": {}}

        src_dir = Path(__file__).resolve().parents[1]
        if str(src_dir) not in sys.path:
            sys.path.insert(0, str(src_dir))
        from ingestion.config import PipelineConfig, ProjectPaths
        from ingestion.ingestion_pipeline import IngestionPipeline

        work = self.work_dir / sha[:16]
        if work.exists():
            shutil.rmtree(work)
        (work / "input").mkdir(parents=True)
        shutil.copy2(file_path, work / "input" / file_path.name)
        paths = ProjectPaths(work / "Personal_Knowledge_Agent")
        paths.create_all()
        timings: dict = {}
        pipe = IngestionPipeline(work / "input", paths, PipelineConfig())
        t0 = time.perf_counter()
        registry = pipe.validate(pipe.discover_and_classify())
        bad = [e for e in registry if e.get("status") != "supported" or e.get("validation_status") == "corrupted"]
        if bad:
            raise ValueError(f"fichier refusé par M1 : {bad[0].get('reason') or bad[0].get('validation_error') or bad[0].get('status')}")
        P("validation", "done", f"format {registry[0].get('detected_format')} valide · SHA-256 {sha[:12]}…")
        P("extraction", "running", "extraction native (texte, tableaux, images)")
        natives = pipe.extract_native(registry)
        nat = next(iter(natives.values()), {}) if natives else {}
        P("extraction", "done", f"{len(nat.get('units', []) or [])} unités (pages/diapos/paragraphes), {len(nat.get('images', []) or [])} images, "
                                f"{len(nat.get('tables', []) or [])} tableaux")
        P("ocr", "running", "routage OCR (pages/images sans texte natif suffisant)")
        plan = pipe.route_ocr(natives)
        n_tasks = plan.get("n_tasks", 0) if isinstance(plan, dict) else 0
        ocr_info: dict = {"engine": None, "tasks": n_tasks}
        if self.ocr == "light" and n_tasks:
            from ingestion.light_ocr import run_light_ocr
            ocr_info = run_light_ocr(paths.ocr_tasks_file, paths.kb_dir, self.settings.get("ocr", "light_engine", "auto"),
                                     progress=lambda i, n: P("ocr", "running", f"OCR léger : image {i}/{n}"))
            P("ocr", "done" if not ocr_info.get("skipped") else "warn",
              f"{ocr_info['engine']} : {ocr_info['success']} réussies, {ocr_info['empty']} vides, {ocr_info['error']} erreurs, "
              f"{ocr_info['skipped']} non traitées ({ocr_info['seconds']} s)")
        elif self.ocr == "deepseek" and n_tasks:
            raise RuntimeError("DeepSeek-OCR n'est pas lancé depuis l'application : utiliser le notebook Kaggle (GPU ≥ 7 Go)")
        else:
            P("ocr", "done" if not n_tasks else "warn",
              "aucune page/image à OCRiser : texte natif suffisant" if not n_tasks else f"{n_tasks} tâche(s) OCR ignorée(s) (OCR désactivé)")
        kb = pipe.build_knowledge_base(registry)
        pipe.write_reports(registry, kb)
        timings["module1_s"] = round(time.perf_counter() - t0, 2)
        docs = read_json(paths.kb_documents / "documents.json", [])
        if len(docs) != 1:
            raise RuntimeError(f"Module 1 : {len(docs)} document(s) produit(s) au lieu de 1")
        P("chunking", "running", "Module 2 : nettoyage, segmentation sémantique, chunks (tokenizer bge-m3)")
        t0 = time.perf_counter()
        run_module2(work, paths)
        timings["module2_s"] = round(time.perf_counter() - t0, 2)
        chunks = read_jsonl(work / "module2_output" / "chunks" / "final_chunks.jsonl")
        if not chunks:
            raise RuntimeError("Module 2 : aucun chunk produit (document vide ou illisible ?)")
        if self.ocr == "light" and isinstance(ocr_info.get("engine"), str) and ocr_info.get("success"):
            eng = ocr_info["engine"]          # les cellules M2 étiquettent l'OCR « DeepSeek-OCR » : on rétablit le vrai moteur
            for c in chunks:
                if c.get("ocr_model") == "DeepSeek-OCR":
                    c["ocr_model"] = eng
                for f in ("chunk_text", "text_for_embedding", "normalized_text"):
                    if isinstance(c.get(f), str):
                        c[f] = c[f].replace("OCR (DeepSeek-OCR)", f"OCR ({eng})")
        old_id, new_id = docs[0]["document_id"], store.next_document_id()
        chunks = [_remap(c, old_id, new_id) for c in chunks]
        for c in chunks:          # identifiants cités DANS le texte (« [Texte extrait par OCR …, image doc_001_img_001] »)
            for f in ("chunk_text", "text_for_embedding", "normalized_text"):
                if isinstance(c.get(f), str):
                    c[f] = c[f].replace(f"image {old_id}_", f"image {new_id}_")
        P("chunking", "done", f"{len(chunks)} chunks ({timings['module2_s']} s)")
        d = docs[0]
        meta = {"document_id": new_id, "file_name": d.get("file_name"), "file_type": d.get("file_extension"),
                "title": Path(d.get("file_name") or new_id).stem, "original_relative_path": f"uploads/{file_path.name}",
                "domain": domain_from_path(f"uploads/{file_path.name}"), "sha256": sha, "total_pages": d.get("total_pages"),
                "total_slides": d.get("total_slides"), "total_paragraphs": d.get("total_paragraphs"), "source": "upload",
                "ocr_executed": bool(ocr_info.get("success")), "ocr_engine": ocr_info.get("engine"),
                "native_characters": d.get("native_characters"), "ocr_characters": d.get("ocr_characters"),
                "total_tables": d.get("total_tables"), "total_images": d.get("total_images"),
                "work_dir": str(work), "deleted": False}
        store.add_document(meta, chunks, notebook_id)
        log.info("Nouveau document %s (%s) : %d chunks", new_id, file_path.name, len(chunks))
        return {"document_id": new_id, "status": "added", "chunks": chunks, "timings": timings, "ocr": ocr_info}
