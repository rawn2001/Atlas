"""Extraction native des PDF avec PyMuPDF (texte, images, indicateurs OCR) et pdfplumber (tableaux)."""

from __future__ import annotations

import re
from pathlib import Path

from .config import PipelineConfig
from .image_extractor import DocumentImageStore
from .table_extractor import extract_pdf_tables
from .utils import get_logger, import_pymupdf

log = get_logger("pdf")


def _image_coverage(page, infos: list[dict]) -> float:
    """Part de la surface de page couverte par des images (plafonnée à 1, chevauchements inclus)."""
    fitz = import_pymupdf()
    page_area = abs(page.rect.width * page.rect.height) or 1.0
    covered = 0.0
    for info in infos:
        r = fitz.Rect(info["bbox"]) & page.rect
        if not r.is_empty:
            covered += abs(r.width * r.height)
    return round(min(1.0, covered / page_area), 3)


def extract_pdf(path: Path, document_id: str, source_file: str, store: DocumentImageStore,
                config: PipelineConfig) -> dict:
    """Extrait page par page : texte natif, images intégrées, mesures servant au routage OCR.

    Une page contenant à la fois du texte et des images n'est PAS considérée comme scannée :
    la décision OCR est prise plus tard par `ocr_router` à partir de ces mesures.
    """
    fitz = import_pymupdf()
    units, errors = [], []
    inline_images_skipped = 0
    with fitz.open(path) as doc:
        props = {k: v for k, v in (doc.metadata or {}).items() if v}
        for page in doc:
            pno = page.number + 1
            try:
                # sort=True : ordre de lecture (haut→bas, gauche→droite). PyMuPDF complète alors
                # les lignes par des espaces : on retire seulement ces espaces de fin de ligne.
                text = "\n".join(ln.rstrip() for ln in page.get_text("text", sort=True).splitlines())
                infos = page.get_image_info(xrefs=True)
                image_ids: list[str] = []
                seen_xrefs: set[int] = set()
                for info in infos:
                    xref = info.get("xref", 0)
                    if xref == 0:            # image « inline » : non extractible isolément
                        inline_images_skipped += 1
                        continue
                    if xref in seen_xrefs:
                        continue
                    seen_xrefs.add(xref)
                    try:
                        img = doc.extract_image(xref)
                    except Exception as exc:
                        errors.append(f"p.{pno} xref {xref}: {exc}")
                        continue
                    if not img or not img.get("image"):
                        continue
                    iid = store.add(img["image"], img.get("ext", "png"),
                                    {"page_number": pno, "bbox": [round(v, 1) for v in info["bbox"]],
                                     "xref": xref})
                    if iid and iid not in image_ids:
                        image_ids.append(iid)
                units.append({
                    "unit_id": f"{document_id}_p{pno:03d}", "unit_type": "page",
                    "page_number": pno, "slide_number": None, "title": None,
                    "text_raw": text, "n_chars": len(re.sub(r"\s+", " ", text).strip()),
                    "image_ids": image_ids, "n_image_placements": len(infos),
                    "image_coverage": _image_coverage(page, infos),
                    "n_drawings": len(page.get_drawings()),
                    "page_width": round(page.rect.width, 1), "page_height": round(page.rect.height, 1),
                    "ocr_required": None, "ocr_reason": None,
                })
            except Exception as exc:
                errors.append(f"page {pno}: {type(exc).__name__}: {exc}")
                units.append({"unit_id": f"{document_id}_p{pno:03d}", "unit_type": "page",
                              "page_number": pno, "slide_number": None, "title": None,
                              "text_raw": "", "n_chars": 0, "image_ids": [], "error": str(exc)})
        page_count = doc.page_count

    try:
        tables, rejected = extract_pdf_tables(path, document_id, source_file, config.min_table_rows,
                                              config.min_table_cols, config.min_table_fill_ratio)
    except Exception as exc:
        tables, rejected = [], 0
        errors.append(f"tables: {type(exc).__name__}: {exc}")
    for t in tables:  # lien page → tableaux
        units[t["page_number"] - 1].setdefault("table_ids", []).append(t["table_id"])

    return {
        "document_id": document_id, "source_file": source_file, "file_type": "pdf",
        "doc_properties": props, "page_count": page_count, "slide_count": None,
        "paragraph_count": None, "units": units, "blocks": None,
        "tables": tables, "rejected_table_candidates": rejected,
        "images": store.to_list(), "inline_images_skipped": inline_images_skipped,
        "errors": errors,
    }
