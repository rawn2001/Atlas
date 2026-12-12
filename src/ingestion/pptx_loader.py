"""Extraction native des présentations PowerPoint avec python-pptx.

Les formes sont parcourues récursivement (groupes inclus) et ordonnées par position
(haut → bas, gauche → droite) pour approcher l'ordre de lecture de la diapositive.
"""

from __future__ import annotations

from pathlib import Path

from .config import PipelineConfig
from .image_extractor import DocumentImageStore
from .table_extractor import extract_pptx_table
from .utils import get_logger

log = get_logger("pptx")


def _iter_shapes(shapes):
    from pptx.enum.shapes import MSO_SHAPE_TYPE

    for sh in shapes:
        if sh.shape_type == MSO_SHAPE_TYPE.GROUP:
            yield from _iter_shapes(sh.shapes)
        else:
            yield sh


def _pos(sh) -> tuple[int, int]:
    return (sh.top if sh.top is not None else 0, sh.left if sh.left is not None else 0)


def _shape_image(sh):
    """Retourne (blob, ext) si la forme porte une image (image, espace réservé image…)."""
    try:
        img = sh.image  # lève une exception si la forme n'a pas d'image
        return img.blob, img.ext
    except Exception:
        return None


def extract_pptx(path: Path, document_id: str, source_file: str, store: DocumentImageStore,
                 config: PipelineConfig) -> dict:
    from pptx import Presentation

    prs = Presentation(str(path))
    cp = prs.core_properties
    props = {k: str(v) for k, v in {"title": cp.title, "author": cp.author, "created": cp.created,
                                    "modified": cp.modified}.items() if v}
    units, tables, errors = [], [], []
    n_charts = 0
    for s_idx, slide in enumerate(prs.slides, start=1):
        try:
            title_shape = slide.shapes.title
            title = title_shape.text_frame.text.strip() if title_shape is not None and title_shape.has_text_frame else None
            title_id = title_shape.shape_id if title_shape is not None else None
            lines, image_ids, table_ids = [], [], []
            for sh in sorted(_iter_shapes(slide.shapes), key=_pos):
                if sh.has_text_frame and sh.shape_id != title_id:
                    for para in sh.text_frame.paragraphs:
                        t = "".join(r.text for r in para.runs) or para.text
                        if t.strip():
                            lines.append("  " * (para.level or 0) + t.strip())
                if getattr(sh, "has_table", False) and sh.has_table:
                    t_id = f"{document_id}_tbl_{len(tables) + 1:03d}"
                    tables.append(extract_pptx_table(sh.table, t_id, document_id, source_file, s_idx, sh.name))
                    table_ids.append(t_id)
                if getattr(sh, "has_chart", False) and sh.has_chart:
                    n_charts += 1
                img = _shape_image(sh)
                if img:
                    iid = store.add(img[0], img[1], {"slide_number": s_idx, "shape_name": sh.name})
                    if iid and iid not in image_ids:
                        image_ids.append(iid)
            notes = None
            if slide.has_notes_slide and slide.notes_slide.notes_text_frame is not None:
                notes = slide.notes_slide.notes_text_frame.text.strip() or None
            text = "\n".join(([title] if title else []) + lines)
            units.append({
                "unit_id": f"{document_id}_s{s_idx:03d}", "unit_type": "slide",
                "page_number": None, "slide_number": s_idx, "title": title,
                "text_raw": text, "notes_raw": notes, "n_chars": len(text.strip()),
                "image_ids": image_ids, "table_ids": table_ids,
                "ocr_required": None, "ocr_reason": None,
            })
        except Exception as exc:
            errors.append(f"diapositive {s_idx}: {type(exc).__name__}: {exc}")
            units.append({"unit_id": f"{document_id}_s{s_idx:03d}", "unit_type": "slide",
                          "page_number": None, "slide_number": s_idx, "title": None,
                          "text_raw": "", "n_chars": 0, "image_ids": [], "table_ids": [],
                          "error": str(exc)})
    return {
        "document_id": document_id, "source_file": source_file, "file_type": "pptx",
        "doc_properties": props, "page_count": None, "slide_count": len(prs.slides),
        "paragraph_count": None, "units": units, "blocks": None, "tables": tables,
        "rejected_table_candidates": 0, "images": store.to_list(), "n_charts": n_charts,
        "errors": errors,
        "limitations": ["Texte des SmartArt et données des graphiques non extraits nativement"],
    }
