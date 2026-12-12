"""Validation structurelle des documents classés (ouverture réelle avec chaque bibliothèque)."""

from __future__ import annotations

import zipfile
from pathlib import Path

from .utils import get_logger, import_pymupdf

log = get_logger("validator")


def _validate_pdf(path: Path) -> dict:
    fitz = import_pymupdf()

    out = {"page_count": None}
    with fitz.open(path) as doc:
        if doc.needs_pass:
            return {**out, "validation_status": "encrypted", "error_message": "PDF protégé par mot de passe"}
        out["page_count"] = doc.page_count
        if doc.page_count == 0:
            return {**out, "validation_status": "empty", "error_message": "PDF sans page"}
        has_content = False
        for page in doc:
            if page.get_text("text").strip() or page.get_images() or page.get_drawings():
                has_content = True
                break
        if not has_content:
            return {**out, "validation_status": "empty", "error_message": "Aucun texte, image ou dessin"}
    return {**out, "validation_status": "valid", "error_message": None}


def _zip_check(path: Path) -> str | None:
    """Vérifie l'intégrité CRC de l'archive Office Open XML."""
    with zipfile.ZipFile(path) as zf:
        bad = zf.testzip()
    return None if bad is None else f"Entrée ZIP corrompue : {bad}"


def _validate_docx(path: Path) -> dict:
    import docx

    err = _zip_check(path)
    if err:
        return {"validation_status": "corrupted", "error_message": err, "paragraph_count": None}
    d = docx.Document(str(path))
    n_par = sum(1 for p in d.paragraphs if p.text.strip())
    n_img = sum(1 for r in d.part.rels.values() if "image" in r.reltype)
    status = "valid" if (n_par or d.tables or n_img) else "empty"
    return {"validation_status": status, "paragraph_count": n_par,
            "error_message": None if status == "valid" else "Document Word sans contenu"}


def _validate_pptx(path: Path) -> dict:
    from pptx import Presentation

    err = _zip_check(path)
    if err:
        return {"validation_status": "corrupted", "error_message": err, "slide_count": None}
    prs = Presentation(str(path))
    n = len(prs.slides)
    if n == 0:
        return {"validation_status": "empty", "error_message": "Présentation sans diapositive", "slide_count": 0}
    return {"validation_status": "valid", "error_message": None, "slide_count": n}


VALIDATORS = {"pdf": _validate_pdf, "docx": _validate_docx, "pptx": _validate_pptx}


def validate_document(path: Path, fmt: str) -> dict:
    """Retourne {validation_status: valid|empty|corrupted|encrypted|unsupported, error_message, …}.

    Toute exception est capturée : un document défectueux n'interrompt jamais le pipeline.
    """
    func = VALIDATORS.get(fmt)
    if func is None:
        return {"validation_status": "unsupported", "error_message": f"Format {fmt} non supporté"}
    try:
        return func(Path(path))
    except Exception as exc:  # fichier illisible par la bibliothèque
        log.warning("Validation échouée pour %s : %s", Path(path).name, exc)
        return {"validation_status": "corrupted", "error_message": f"{type(exc).__name__}: {exc}"}
