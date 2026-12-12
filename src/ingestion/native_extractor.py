"""Aiguillage de l'extraction native par format, avec cache par document et isolation des erreurs."""

from __future__ import annotations

import time
from pathlib import Path

from .config import PipelineConfig, ProjectPaths
from .image_extractor import DocumentImageStore
from .utils import get_logger, now_iso, read_json, write_json

log = get_logger("native")


def _loader(fmt: str):
    if fmt == "pdf":
        from .pdf_loader import extract_pdf
        return extract_pdf
    if fmt == "docx":
        from .docx_loader import extract_docx
        return extract_docx
    if fmt == "pptx":
        from .pptx_loader import extract_pptx
        return extract_pptx
    raise ValueError(f"Aucun extracteur pour le format {fmt}")


def cache_path(paths: ProjectPaths, document_id: str) -> Path:
    return paths.native_cache_dir / f"{document_id}.json"


def extract_native_document(entry: dict, paths: ProjectPaths, config: PipelineConfig,
                            force: bool = False) -> dict:
    """Extrait un document classé ; le résultat est mis en cache (JSON) pour permettre la reprise.

    En cas d'exception, un résultat « failed » est produit et le pipeline continue.
    """
    doc_id, fmt = entry["document_id"], entry["detected_format"]
    cp = cache_path(paths, doc_id)
    if cp.exists() and not force:
        cached = read_json(cp)
        if cached and cached.get("classified_path") == entry["classified_path"]:
            return cached
    source_file = entry["classified_file_name"]
    store = DocumentImageStore(doc_id, source_file, paths.kb_images, paths.kb_dir)
    t0 = time.perf_counter()
    try:
        result = _loader(fmt)(Path(entry["classified_path"]), doc_id, source_file, store, config)
        result["extraction_status"] = "partial" if result.get("errors") else "success"
    except Exception as exc:
        log.error("Extraction native échouée pour %s : %s", source_file, exc)
        result = {"document_id": doc_id, "source_file": source_file, "file_type": fmt,
                  "units": [], "tables": [], "images": store.to_list(), "blocks": None,
                  "page_count": None, "slide_count": None, "paragraph_count": None,
                  "errors": [f"{type(exc).__name__}: {exc}"], "extraction_status": "failed"}
    result.update(classified_path=entry["classified_path"], extraction_date=now_iso(),
                  native_extraction_seconds=round(time.perf_counter() - t0, 2),
                  skipped_images=store.skipped)
    write_json(cp, result)
    return result


def extract_native_batch(entries: list[dict], paths: ProjectPaths, config: PipelineConfig,
                         fmt: str | None = None, force: bool = False) -> dict[str, dict]:
    """Extrait tous les documents supportés et valides (optionnellement d'un seul format)."""
    out: dict[str, dict] = {}
    for e in entries:
        if e.get("status") != "supported" or e.get("validation_status") != "valid":
            continue
        if fmt and e["detected_format"] != fmt:
            continue
        res = extract_native_document(e, paths, config, force=force)
        out[e["document_id"]] = res
        log.info("%s %-55s unités=%-3d images=%-3d tableaux=%-3d statut=%s", e["document_id"],
                 res["source_file"][:55], len(res.get("units", [])), len(res.get("images", [])),
                 len(res.get("tables", [])), res["extraction_status"])
    return out


def load_all_native(paths: ProjectPaths) -> dict[str, dict]:
    """Recharge tous les résultats natifs en cache."""
    return {p.stem: read_json(p) for p in sorted(paths.native_cache_dir.glob("doc_*.json"))}
