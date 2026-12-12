# Extrait VERBATIM de la cellule 99 du notebook (M2 — Cellule 9). Ne pas modifier ici : modifier le notebook puis ré-extraire.
# =====================================================================
# M2 — Cellule 9 : Analyse structurelle
# =====================================================================
NUMBERED = re.compile(r"^\s*(\(?\d{1,3}[.)]|\(?[a-zA-Z][.)]|[ivxIVX]{1,4}[.)]|\d{1,2}(\.\d{1,2})+\.?)\s+\S")
MD_HEADING = re.compile(r"^(#{1,6})\s+(.*)$")
TABLE_REF = re.compile(r"^\[\[TABLE:([^\]]+)\]\]$")

def looks_like_heading(line: str) -> bool:
    """Heuristique prudente (PDF) : ligne courte, sans ponctuation finale, pas une puce."""
    s = line.strip()
    return (3 <= len(s) <= 80 and len(s.split()) <= 12 and not s.startswith("•") and s[-1] not in ".,;:!?"
            and any(ch.isalpha() for ch in s))

def classify_line(line: str) -> dict:
    s = line.strip()
    m = TABLE_REF.match(s)
    if m: return {"type": "table_ref", "table_id": m.group(1), "text": s}
    if s.startswith("• "): return {"type": "list_item", "text": s}
    if NUMBERED.match(s): return {"type": "numbered_item", "text": s}
    return {"type": "paragraph", "text": s}

def lines_to_elements(text: str, first_line_heading: str | None, source: str, join_lines: bool = True) -> list[dict]:
    """Éléments à partir des lignes.
    join_lines=True (PDF, OCR) : lignes consécutives d'un paragraphe fusionnées (retours à la ligne de mise en page),
    et ligne suivant directement une puce = suite de cette puce. join_lines=False (PPTX) : une ligne = un paragraphe."""
    els, buf = [], []
    def flush():
        if buf:
            els.append({"type": "paragraph", "text": " ".join(buf), "source": source}); buf.clear()
    lines, prev_list_line = text.split("\n"), False
    for i, line in enumerate(lines):
        s = line.strip()
        if not s:
            flush(); prev_list_line = False; continue
        if i == 0 and first_line_heading == "heuristic" and looks_like_heading(s):
            els.append({"type": "heading", "level": None, "text": s, "source": "heuristique_premiere_ligne"}); continue
        m = MD_HEADING.match(s)
        if m and source == "deepseek_ocr_markdown":
            flush(); els.append({"type": "heading", "level": len(m.group(1)), "text": m.group(2).strip(), "source": source})
            prev_list_line = False; continue
        e = classify_line(s)
        if e["type"] == "paragraph" and join_lines and prev_list_line and els and els[-1]["type"] in ("list_item", "numbered_item"):
            els[-1]["text"] += " " + s; continue                          # suite d'une puce coupée par la mise en page
        if e["type"] == "paragraph":
            if join_lines:
                buf.append(s)
            else:
                els.append({"type": "paragraph", "text": s, "source": source})
            prev_list_line = False
        else:
            flush(); els.append({**e, "source": source}); prev_list_line = True
    flush()
    return els

def docx_elements(rec: dict) -> list[dict]:
    """Éléments réels d'une section DOCX, à partir des blocs du Module 1 (styles Word)."""
    st = STRUCTURES_M1.get(rec["document_id"], {})
    a, b = None, None
    unit = next((u for u in st.get("units", []) if u.get("unit_id") == rec["unit_id"]), None)
    if unit:
        a, b = unit.get("paragraph_index_start"), unit.get("paragraph_index_end")
    if a is None:
        return lines_to_elements(rec["cleaned_text"], None, "texte_docx")
    els = []
    for blk in st.get("blocks") or []:
        pi = blk.get("paragraph_index")
        if blk["block_type"] == "table":
            if blk.get("table_id") in rec["table_ids"]:
                els.append({"type": "table_ref", "table_id": blk["table_id"], "text": f"[[TABLE:{blk['table_id']}]]", "source": "docx_bloc_tableau"})
            continue
        if pi is None or not (a <= pi <= b):
            continue
        txt, _, _ = general_clean(blk.get("text") or "", {**rec, "page_number": None, "slide_number": None})
        if alnum_count(txt) == 0:
            continue
        kind = {"heading": "heading", "list_item": "list_item", "textbox": "paragraph"}.get(blk["block_type"], "paragraph")
        if kind == "list_item" and not txt.startswith("• "):
            txt = "• " + txt
        els.append({"type": kind, "level": blk.get("heading_level"), "text": txt.replace("\n", " "),
                    "source": f"docx_{blk['block_type']}"})
    # tableaux de la section non rencontrés dans l'ordre des blocs (sécurité)
    for tid in rec["table_ids"]:
        if not any(e.get("table_id") == tid for e in els):
            els.append({"type": "table_ref", "table_id": tid, "text": f"[[TABLE:{tid}]]", "source": "docx_section_tables"})
    return els

def structure_of(rec: dict) -> list[dict]:
    ft, sub = rec["file_type"], rec["element_subtype"]
    if rec["extraction_method"] == "ocr":
        return lines_to_elements(rec["cleaned_text"], None, "deepseek_ocr_markdown")
    if sub == "speaker_notes":
        return [{"type": "speaker_notes", "text": " ".join(rec["cleaned_text"].split("\n")), "source": "pptx_notes"}]
    if ft == "docx":
        return docx_elements(rec)
    if ft == "pptx":
        title = (rec.get("slide_title") or "").strip()
        body = rec["cleaned_text"]
        els = []
        if title and body.startswith(title):
            els.append({"type": "heading", "level": 1, "text": title, "source": "pptx_titre_diapositive"})
            body = body[len(title):].lstrip("\n")
        els += lines_to_elements(body, None if els else "heuristic", "pptx_zones_de_texte", join_lines=False)
        els += [{"type": "table_ref", "table_id": t, "text": f"[[TABLE:{t}]]", "source": "pptx_tableau"} for t in rec["table_ids"]]
        return els
    return lines_to_elements(rec["cleaned_text"], "heuristic", "pdf_texte")

for r in RECORDS:
    r["structure_elements"] = structure_of(r) if not r["exclusion_reason"] else []
    heads = [e for e in r["structure_elements"] if e["type"] == "heading"]
    if r["file_type"] == "docx":
        r["structural_title"], r["structural_title_source"] = r.get("section_title"), "docx_style_titre" if r.get("section_title") else None
    elif r["file_type"] == "pptx":
        r["structural_title"] = r.get("slide_title") or (heads[0]["text"] if heads else None)   # sinon 1re ligne (heuristique)
        r["structural_title_source"] = "pptx_titre_diapositive" if r.get("slide_title") else (heads[0]["source"] if heads else None)
    else:
        r["structural_title"] = heads[0]["text"] if heads else None
        r["structural_title_source"] = heads[0]["source"] if heads else None

el = pd.DataFrame([{"file_type": r["file_type"], "type": e["type"], "source": e["source"]} for r in RECORDS for e in r["structure_elements"]])
display(pd.crosstab([el.file_type, el.source], el.type))
print("Titres : 'docx_*' et 'pptx_*' proviennent des documents ; 'heuristique_premiere_ligne' (PDF) est une déduction "
      "signalée comme telle ; 'deepseek_ocr_markdown' vient de la sortie du modèle.")
for ft in ["docx", "pptx", "pdf"]:
    r = next((r for r in RECORDS if r["file_type"] == ft and len(r["structure_elements"]) >= 4), None)
    if r:
        print(f"\n--- {r['segment_id']} ({ft}) — titre : {r['structural_title']!r} [{r['structural_title_source']}]")
        for e in r["structure_elements"][:7]:
            print(f"   {e['type']:<14} {str(e.get('level') or ''):<2} {e['text'][:90]}")