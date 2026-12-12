"""Extraction native des documents Word avec python-docx.

Le corps du document est parcouru dans l'ordre XML d'origine (paragraphes et tableaux
entrelacés). Les titres délimitent des « sections », qui servent d'unités de texte
(un DOCX n'a pas de pagination fiable : page_number reste null).
"""

from __future__ import annotations

import re
from pathlib import Path

from .config import PipelineConfig
from .image_extractor import DocumentImageStore
from .table_extractor import extract_docx_table
from .utils import get_logger

log = get_logger("docx")

_HEADING_RE = re.compile(r"^(heading|titre|überschrift|título)\s*(\d)", re.I)


def heading_level(paragraph) -> int | None:
    """Niveau de titre : style « Heading N »/« Titre N », style « Title » (0) ou outlineLvl."""
    name = (paragraph.style.name if paragraph.style is not None else "") or ""
    m = _HEADING_RE.match(name.strip())
    if m:
        return int(m.group(2))
    if name.strip().lower() in ("title", "titre"):
        return 0
    lvl = paragraph._p.xpath("./w:pPr/w:outlineLvl/@w:val")
    if lvl:
        try:
            v = int(lvl[0])
            return v + 1 if v < 9 else None
        except ValueError:
            return None
    return None


def _iter_body(doc):
    """Itère paragraphes et tableaux dans l'ordre réel du document."""
    from docx.oxml.ns import qn
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    for child in doc.element.body.iterchildren():
        if child.tag == qn("w:p"):
            yield Paragraph(child, doc)
        elif child.tag == qn("w:tbl"):
            yield Table(child, doc)


def _paragraph_images(paragraph, doc) -> list[tuple[bytes, str]]:
    """Images DrawingML (a:blip) et VML (v:imagedata) ancrées dans le paragraphe."""
    out = []
    rids = (paragraph._p.xpath(".//a:blip/@r:embed")
            + paragraph._p.xpath(".//*[local-name()='imagedata']/@*[local-name()='id']"))
    for rid in dict.fromkeys(rids):  # dédoublonne (mc:AlternateContent répète parfois l'image)
        part = doc.part.related_parts.get(rid)
        if part is None or not hasattr(part, "blob"):
            continue
        ext = Path(str(part.partname)).suffix.lstrip(".") or "png"
        out.append((part.blob, ext))
    return out


def _textbox_texts(paragraph) -> list[str]:
    """Texte des zones de texte (non inclus dans paragraph.text), sans doublon Choice/Fallback."""
    texts = []
    for tb in paragraph._p.xpath(".//*[local-name()='txbxContent']"):
        paras = tb.xpath("./*[local-name()='p']")
        t = "\n".join("".join(n.text or "" for n in p.xpath(".//*[local-name()='t']")) for p in paras).strip()
        if t and t not in texts:
            texts.append(t)
    return texts


def extract_docx(path: Path, document_id: str, source_file: str, store: DocumentImageStore,
                 config: PipelineConfig) -> dict:
    import docx
    from docx.table import Table

    d = docx.Document(str(path))
    cp = d.core_properties
    props = {k: str(v) for k, v in {"title": cp.title, "author": cp.author, "created": cp.created,
                                    "modified": cp.modified, "language": cp.language}.items() if v}
    blocks, tables, errors = [], [], []
    heading_path: list[str] = []
    paragraph_index = 0
    for b_idx, item in enumerate(_iter_body(d)):
        try:
            if isinstance(item, Table):
                t_id = f"{document_id}_tbl_{len(tables) + 1:03d}"
                tables.append(extract_docx_table(item, t_id, document_id, source_file, b_idx,
                                                 " > ".join(heading_path) or None))
                blocks.append({"block_index": b_idx, "block_type": "table", "table_id": t_id,
                               "section_path": " > ".join(heading_path) or None})
                continue
            paragraph_index += 1
            text = item.text
            level = heading_level(item) if text.strip() else None
            if level is not None:
                heading_path = heading_path[: max(level - 1, 0)] + [text.strip()] if level > 0 else [text.strip()]
            image_ids = []
            for blob, ext in _paragraph_images(item, d):
                iid = store.add(blob, ext, {"paragraph_index": paragraph_index, "block_index": b_idx,
                                            "section_path": " > ".join(heading_path) or None})
                if iid:
                    image_ids.append(iid)
            style = item.style.name if item.style is not None else None
            is_list = bool(item._p.xpath("./w:pPr/w:numPr")) or (style or "").lower().startswith("list")
            if text.strip() or image_ids:
                blocks.append({
                    "block_index": b_idx, "paragraph_index": paragraph_index,
                    "block_type": "heading" if level is not None else ("list_item" if is_list else "paragraph"),
                    "heading_level": level, "style": style, "text": text,
                    "section_path": " > ".join(heading_path) or None, "image_ids": image_ids,
                })
            for tb_text in _textbox_texts(item):
                blocks.append({"block_index": b_idx, "paragraph_index": paragraph_index,
                               "block_type": "textbox", "text": tb_text,
                               "section_path": " > ".join(heading_path) or None, "image_ids": []})
        except Exception as exc:
            errors.append(f"bloc {b_idx}: {type(exc).__name__}: {exc}")

    # Sections : un nouveau titre ouvre une nouvelle unité de texte
    units: list[dict] = []
    current = None
    for blk in blocks:
        if current is None or blk["block_type"] == "heading":
            current = {"unit_id": f"{document_id}_s{len(units) + 1:03d}", "unit_type": "section",
                       "section_index": len(units) + 1, "page_number": None, "slide_number": None,
                       "title": blk["text"].strip() if blk["block_type"] == "heading" else None,
                       "section_path": blk.get("section_path"), "lines": [], "image_ids": [],
                       "table_ids": [], "paragraph_index_start": blk.get("paragraph_index"),
                       "paragraph_index_end": blk.get("paragraph_index")}
            units.append(current)
        if blk["block_type"] == "table":
            current["table_ids"].append(blk["table_id"])
            continue
        if blk.get("text", "").strip():
            prefix = "- " if blk["block_type"] == "list_item" else ""
            current["lines"].append(prefix + blk["text"].strip())
        current["image_ids"].extend(blk.get("image_ids", []))
        if blk.get("paragraph_index"):
            current["paragraph_index_end"] = blk["paragraph_index"]
    for u in units:
        u["text_raw"] = "\n".join(u.pop("lines"))
        u["n_chars"] = len(u["text_raw"].strip())

    return {
        "document_id": document_id, "source_file": source_file, "file_type": "docx",
        "doc_properties": props, "page_count": None, "slide_count": None,
        "paragraph_count": sum(1 for b in blocks if b["block_type"] in ("paragraph", "heading", "list_item")),
        "units": units, "blocks": blocks, "tables": tables, "rejected_table_candidates": 0,
        "images": store.to_list(), "errors": errors,
        "limitations": ["En-têtes/pieds de page non extraits", "Pagination Word non disponible (page_number = null)"],
    }
