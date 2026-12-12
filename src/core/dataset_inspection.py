"""Inspection du dataset BRUT (avant le Module 1) : inventaire, types, tailles, pages, diapositives, paragraphes,
tableaux, images, écriture arabe, langue mesurée sur un échantillon de texte. Lecture seule de /kaggle/input."""

from __future__ import annotations

import re
import zipfile
from pathlib import Path

import pandas as pd

_AR = re.compile(r"[؀-ۿ]")
_FORMULA = re.compile(r"(\b[a-zA-Z]\s*[=←]\s*[\w(]|[∑√∫≤≥≠±×÷]|n\(n-1\))")


def _lang(text: str) -> str | None:
    try:
        from langdetect import DetectorFactory, detect
        DetectorFactory.seed = 0
        return detect(text[:5000]) if len(text.strip()) > 50 else None
    except Exception:
        return None


def inspect_file(path: Path) -> dict:
    ext = path.suffix.lower().lstrip(".")
    row = {"file": path.name, "folder": path.parent.name, "type": ext, "size_kb": round(path.stat().st_size / 1024, 1),
           "pages": None, "slides": None, "docx_paragraphs": None, "tables": 0, "images": 0, "text_chars": 0,
           "arabic_chars": 0, "formula_like": 0, "language_sample": None, "problem": None}
    text = ""
    try:
        if ext == "pdf":
            import pymupdf
            with pymupdf.open(path) as d:
                row["pages"] = d.page_count
                for pg in d:
                    text += pg.get_text() + "\n"
                    row["images"] += len(pg.get_images(full=True))
                    try:
                        row["tables"] += len(pg.find_tables().tables)
                    except Exception:
                        pass
        elif ext == "docx":
            import docx
            d = docx.Document(path)
            row["docx_paragraphs"] = len(d.paragraphs)
            row["tables"] = len(d.tables)
            text = "\n".join(p.text for p in d.paragraphs)
            with zipfile.ZipFile(path) as z:
                row["images"] = sum(n.startswith("word/media/") for n in z.namelist())
        elif ext == "pptx":
            from pptx import Presentation
            pr = Presentation(path)
            row["slides"] = len(pr.slides)
            for sl in pr.slides:
                for sh in sl.shapes:
                    if sh.has_text_frame:
                        text += sh.text_frame.text + "\n"
                    row["tables"] += int(getattr(sh, "has_table", False) and sh.has_table)
                    row["images"] += int(sh.shape_type == 13)
    except Exception as exc:
        row["problem"] = f"{type(exc).__name__}: {str(exc)[:120]}"
    row["text_chars"] = len(text)
    row["arabic_chars"] = len(_AR.findall(text))
    row["formula_like"] = len(_FORMULA.findall(text))
    row["language_sample"] = _lang(text)
    units = row["pages"] or row["slides"]
    if units and row["text_chars"] / units < 150:
        row["problem"] = (row["problem"] or "") + f"peu de texte natif ({row['text_chars'] // units} car./unité) → images/OCR"
    return row


def inspect_dataset(root: Path) -> pd.DataFrame:
    files = sorted(p for p in Path(root).rglob("*") if p.is_file() and p.suffix.lower() in (".pdf", ".docx", ".pptx")
                   and not p.name.startswith(("~$", "~WRL")))
    return pd.DataFrame([inspect_file(p) for p in files])
