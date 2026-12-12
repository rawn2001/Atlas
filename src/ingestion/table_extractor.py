"""Extraction des tableaux natifs (PDF, DOCX, PPTX) et analyse des tableaux issus de l'OCR.

Règle commune : aucune cellule n'est inventée. Une cellule fusionnée (prolongement d'une
fusion) est représentée par `null`, et une cellule absente reste absente.
"""

from __future__ import annotations

import re
from html.parser import HTMLParser
from pathlib import Path

from .utils import get_logger

log = get_logger("tables")


def _cell(value) -> str | None:
    """Nettoyage minimal d'une cellule : retours à la ligne internes → espace, espaces réduits."""
    if value is None:
        return None
    return re.sub(r"[ \t\r\f\v]+", " ", str(value).replace("\n", " ")).strip()


def table_quality(rows: list[list]) -> dict:
    n_rows = len(rows)
    n_cols = max((len(r) for r in rows), default=0)
    cells = [c for r in rows for c in r]
    filled = sum(1 for c in cells if c not in (None, ""))
    return {"n_rows": n_rows, "n_cols": n_cols,
            "fill_ratio": round(filled / len(cells), 3) if cells else 0.0}


def make_table_record(table_id: str, document_id: str, source_file: str, rows: list[list],
                      extraction_method: str, page_number: int | None = None,
                      slide_number: int | None = None, **extra) -> dict:
    """Format unique d'un tableau dans la base de connaissances."""
    q = table_quality(rows)
    return {
        "table_id": table_id, "document_id": document_id, "source_file": source_file,
        "extraction_method": extraction_method, "page_number": page_number,
        "slide_number": slide_number, "n_rows": q["n_rows"], "n_cols": q["n_cols"],
        "fill_ratio": q["fill_ratio"],
        # « columns » = première ligne, supposée être l'en-tête (hypothèse explicitée)
        "columns": rows[0] if rows else [], "header_assumption": "first_row",
        "rows": rows, "structure_validation_required": extraction_method != "native",
        **extra,
    }


def is_real_table(rows: list[list], min_rows: int, min_cols: int, min_fill: float) -> bool:
    """Écarte les faux tableaux (cadres de mise en page 1×2, lignes isolées…)."""
    q = table_quality(rows)
    return q["n_rows"] >= min_rows and q["n_cols"] >= min_cols and q["fill_ratio"] >= min_fill


# ----------------------------------------------------------------------------- PDF
def extract_pdf_tables(pdf_path: Path, document_id: str, source_file: str,
                       min_rows: int = 2, min_cols: int = 2, min_fill: float = 0.5) -> tuple[list[dict], int]:
    """Tableaux natifs PDF via pdfplumber (détection par lignes de tracé).

    Retourne (tableaux retenus, nombre de candidats rejetés par le filtre de qualité).
    """
    import pdfplumber

    tables, rejected, k = [], 0, 0
    with pdfplumber.open(str(pdf_path)) as pdf:
        for p_idx, page in enumerate(pdf.pages, start=1):
            try:
                found = page.find_tables()
            except Exception as exc:
                log.warning("%s p.%d : détection de tableaux impossible (%s)", source_file, p_idx, exc)
                continue
            for t_idx, tb in enumerate(found, start=1):
                rows = [[_cell(c) for c in row] for row in tb.extract()]
                if not is_real_table(rows, min_rows, min_cols, min_fill):
                    rejected += 1
                    continue
                k += 1
                tables.append(make_table_record(
                    f"{document_id}_tbl_{k:03d}", document_id, source_file, rows, "native",
                    page_number=p_idx, bbox=[round(v, 2) for v in tb.bbox],
                    table_index_in_unit=t_idx, extractor="pdfplumber"))
            page.flush_cache()
    return tables, rejected


# ----------------------------------------------------------------------------- DOCX
def extract_docx_table(table, table_id: str, document_id: str, source_file: str,
                       block_index: int, section_title: str | None) -> dict:
    """Tableau Word : python-docx répète le texte d'une cellule fusionnée sur toute sa
    portée ; on ne le garde qu'à la première occurrence (les suivantes valent null)."""
    rows: list[list] = []
    seen: dict[int, object] = {}  # id → élément conservé vivant (sinon id() peut être réutilisé)
    for row in table.rows:
        out = []
        for cell in row.cells:
            key = id(cell._tc)
            if key in seen and seen[key] is cell._tc:
                out.append(None)
            else:
                seen[key] = cell._tc
                out.append(_cell(cell.text))
        rows.append(out)
    return make_table_record(table_id, document_id, source_file, rows, "native",
                             block_index=block_index, section_title=section_title,
                             extractor="python-docx", merged_cells="continuation_cells_null")


# ----------------------------------------------------------------------------- PPTX
def extract_pptx_table(table, table_id: str, document_id: str, source_file: str,
                       slide_number: int, shape_name: str) -> dict:
    rows = []
    for row in table.rows:
        rows.append([None if cell.is_spanned else _cell(cell.text) for cell in row.cells])
    return make_table_record(table_id, document_id, source_file, rows, "native",
                             slide_number=slide_number, shape_name=shape_name,
                             extractor="python-pptx", merged_cells="continuation_cells_null")


# ----------------------------------------------------------------------------- OCR
class _HTMLTableParser(HTMLParser):
    """Analyse les <table> HTML produits par DeepSeek-OCR (sortie markdown)."""

    def __init__(self) -> None:
        super().__init__()
        self.tables: list[list[list[str | None]]] = []
        self._rows: list | None = None
        self._row: list | None = None
        self._cell: list[str] | None = None
        self._colspan = 1

    def handle_starttag(self, tag, attrs):
        if tag == "table":
            self._rows = []
        elif tag == "tr" and self._rows is not None:
            self._row = []
        elif tag in ("td", "th") and self._row is not None:
            self._cell = []
            try:
                self._colspan = max(1, int(dict(attrs).get("colspan", 1)))
            except ValueError:
                self._colspan = 1

    def handle_data(self, data):
        if self._cell is not None:
            self._cell.append(data)

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self._row is not None and self._cell is not None:
            self._row.append(_cell("".join(self._cell)))
            self._row.extend([None] * (self._colspan - 1))  # portée de fusion, pas de texte inventé
            self._cell = None
        elif tag == "tr" and self._rows is not None and self._row is not None:
            self._rows.append(self._row)
            self._row = None
        elif tag == "table" and self._rows is not None:
            self.tables.append(self._rows)
            self._rows = None


def parse_ocr_tables(text: str) -> list[list[list[str | None]]]:
    """Extrait les tableaux HTML et markdown (« | a | b | ») d'une sortie OCR."""
    tables: list = []
    if "<table" in text.lower():
        p = _HTMLTableParser()
        p.feed(text)
        tables.extend(t for t in p.tables if t)
    block: list[str] = []
    for line in text.splitlines() + [""]:
        if line.strip().startswith("|") and line.strip().endswith("|"):
            block.append(line.strip())
            continue
        if len(block) >= 2:
            rows = []
            for b in block:
                cells = [c.strip() for c in b.strip("|").split("|")]
                if all(re.fullmatch(r":?-{2,}:?", c) for c in cells if c):
                    continue  # ligne séparatrice markdown
                rows.append([_cell(c) for c in cells])
            if rows:
                tables.append(rows)
        block = []
    return tables
