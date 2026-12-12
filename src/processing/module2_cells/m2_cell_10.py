# Extrait VERBATIM de la cellule 101 du notebook (M2 — Cellule 10). Ne pas modifier ici : modifier le notebook puis ré-extraire.
# =====================================================================
# M2 — Cellule 10 : Traitement des tableaux
# =====================================================================
TABLE_CHUNK_MAX = 400        # tokens maximum par morceau de tableau (en-tête compris)

def cell_txt(v) -> str:
    return "" if v is None else str(v).replace("|", "/").strip()

def table_markdown(header: list[str], rows: list[list[str]]) -> str:
    h = [c or f"col_{i + 1}" for i, c in enumerate(header)]
    lines = ["| " + " | ".join(h) + " |", "| " + " | ".join("---" for _ in h) + " |"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)

PROCESSED_TABLES = {}
for tid, t in TABLES_M1.items():
    raw_rows = t.get("rows") or []
    n_cols = max((len(r) for r in raw_rows), default=0)
    ragged = sum(1 for r in raw_rows if len(r) != n_cols)
    grid = [[cell_txt(c) for c in r] + [""] * (n_cols - len(r)) for r in raw_rows]   # complété pour l'affichage seulement
    header, body = (grid[0], grid[1:]) if grid else ([], [])
    warn = []
    if ragged: warn.append(f"{ragged} ligne(s) de longueur irrégulière (complétées par des cellules vides)")
    if header and sum(1 for c in header if not c) / len(header) > 0.5: warn.append("en-tête majoritairement vide")
    if header and all(re.fullmatch(r"[\d\s.,%-]*", c or "") for c in header): warn.append("en-tête numérique : en-tête douteux")
    empty_cols = [j for j in range(n_cols) if all(not row[j] for row in grid)]
    if empty_cols: warn.append(f"colonnes entièrement vides : {empty_cols}")
    if len({tuple(r) for r in body}) < len(body): warn.append("lignes dupliquées")
    if (t.get("fill_ratio") or 0) < 0.5: warn.append("tableau peu rempli")
    if t.get("extraction_method") == "ocr": warn.append("structure issue de l'OCR : à valider")
    hdr_names = [c or f"col_{i + 1}" for i, c in enumerate(header)]
    linear = ["; ".join(f"{h}: {v}" for h, v in zip(hdr_names, r) if v) for r in body]
    md = table_markdown(header, body) if grid else ""
    rec = next((r for r in RECORDS if tid in r["table_ids"]), None)
    PROCESSED_TABLES[tid] = {
        "table_id": tid, "document_id": t["document_id"], "source_file": t["source_file"],
        "file_type": DOCS.get(t["document_id"], {}).get("file_extension"),
        "document_title": doc_title(t["document_id"]), "extraction_method": t.get("extraction_method"),
        "page_number": t.get("page_number"), "slide_number": t.get("slide_number"),
        "section_title": t.get("section_title") or (rec or {}).get("structural_title"),
        "ocr_id": t.get("ocr_id"), "image_id": t.get("image_id"),
        "linked_segment_id": rec["segment_id"] if rec else None,
        "rows_original": raw_rows, "header": header, "data_rows": body, "n_rows": len(grid), "n_cols": n_cols,
        "header_assumption": t.get("header_assumption", "first_row"),
        "markdown": md, "row_linearizations": linear,
        "also_in_page_text": t.get("extractor") == "pdfplumber",   # PyMuPDF a aussi extrait ces cellules dans le texte de la page
        "quality_warnings": warn, "quality_status": "warning" if warn else "ok",
        "token_count_markdown": TOK.count(md),
        **detect_language(" ".join(linear) or md),
    }

def table_row_groups(pt: dict, max_tokens: int = TABLE_CHUNK_MAX) -> list[dict]:
    """Découpe un tableau par groupes de lignes ; l'en-tête est répété dans chaque morceau."""
    header_md = table_markdown(pt["header"], [])
    base = TOK.count(header_md)
    groups, cur, cur_tok, start = [], [], base, 0
    for i, row in enumerate(pt["data_rows"]):
        rt = TOK.count("| " + " | ".join(row) + " |")
        if cur and cur_tok + rt > max_tokens:
            groups.append({"rows": cur, "row_start": start + 1, "row_end": start + len(cur)})
            cur, cur_tok, start = [], base, i
        cur.append(row); cur_tok += rt
    if cur or not groups:
        groups.append({"rows": cur, "row_start": start + 1, "row_end": start + len(cur)})
    for g in groups:
        g["markdown"] = table_markdown(pt["header"], g["rows"])
        g["header_repeated"] = bool(pt["header"])
    return groups

pt_df = pd.DataFrame(PROCESSED_TABLES.values())
print(f"{len(pt_df)} tableaux traités")
if len(pt_df):   # [v2] un document sans tableau (mode NEW DOCUMENT) ne doit pas faire échouer la cellule
    display(pt_df.groupby(["extraction_method", "quality_status"]).size().unstack(fill_value=0))
    display(pd.Series(Counter(w.split(":")[0].split("(")[0].strip() for ws in pt_df.quality_warnings for w in ws)).to_frame("tableaux"))
    ex = max(PROCESSED_TABLES.values(), key=lambda p: (p["quality_status"] == "ok", p["n_rows"]))
    print(f"\nExemple {ex['table_id']} ({ex['source_file']}, {ex['n_rows']}×{ex['n_cols']}, {ex['token_count_markdown']} tokens) :")
    print(ex["markdown"][:700]); print("Linéarisation :", ex["row_linearizations"][:2])
    groups = table_row_groups(ex, 120)
    print(f"Découpage démonstratif à 120 tokens : {len(groups)} morceau(x), lignes {[(g['row_start'], g['row_end']) for g in groups]}")
else:
    print("Aucun tableau dans ce corpus : rien à afficher.")
