# Extrait VERBATIM de la cellule 108 du notebook (M2 — Cellule 13). Ne pas modifier ici : modifier le notebook puis ré-extraire.
# =====================================================================
# M2 — Cellule 13 : Structure-aware chunking (+ évaluation des paramètres)
# =====================================================================
def render_element(e: dict) -> str:
    if e["type"] == "table_ref":
        p = PROCESSED_TABLES.get(e["table_id"])
        dims = f"{p['n_rows']} lignes × {p['n_cols']} colonnes" if p else "dimensions inconnues"
        return f"[Tableau {e['table_id']} ({dims}) : voir le chunk tableau associé]"
    if e["type"] == "speaker_notes":
        return f"Notes de l'orateur : {e['text']}"
    return e["text"]

def build_units(doc_id: str) -> list[dict]:
    """Unités structurelles : page (PDF), diapositive (PPTX), section (DOCX).
    Le texte OCR et les notes sont rattachés à la page / diapositive / section où ils apparaissent."""
    recs = [r for r in ELIGIBLE if r["document_id"] == doc_id]
    hosts, units = {}, []
    def key(r):
        return r["page_number"] or r["slide_number"] or r["section_index"]
    for r in recs:
        if r["extraction_method"] == "native" and r["element_subtype"] != "speaker_notes":
            u = {"key": key(r), "title": r["structural_title"], "title_source": r["structural_title_source"],
                 "blocks": [{"text": render_element(e), "seg": r["segment_id"], "type": e["type"]} for e in r["structure_elements"]],
                 "segs": [r["segment_id"]], "table_ids": [e["table_id"] for e in r["structure_elements"] if e["type"] == "table_ref"]}
            units.append(u); hosts.setdefault(key(r), u)
    for r in recs:
        if r["extraction_method"] == "native" and r["element_subtype"] != "speaker_notes":
            continue
        u = hosts.get(key(r))
        if u is None:                                                       # aucun hôte natif : unité autonome
            u = {"key": key(r), "title": r["structural_title"], "title_source": r["structural_title_source"],
                 "blocks": [], "segs": [], "table_ids": []}
            units.append(u); hosts[key(r)] = u
        if r["extraction_method"] == "ocr":
            u["blocks"].append({"text": f"[Texte extrait par OCR (DeepSeek-OCR), image {r['image_id']}]", "seg": r["segment_id"], "type": "ocr_marker"})
        u["blocks"] += [{"text": render_element(e), "seg": r["segment_id"], "type": e["type"]} for e in r["structure_elements"]]
        u["segs"].append(r["segment_id"])
        u["table_ids"] += [e["table_id"] for e in r["structure_elements"] if e["type"] == "table_ref"]
    units.sort(key=lambda u: (u["key"] or 0))
    return units

def sentence_pieces(text: str, size: int) -> list[str]:
    """Découpe un bloc trop long en phrases (puis en mots en dernier recours), chaque morceau ≤ size tokens."""
    idx = TokenIndex(text)
    return [text[a:b].strip() for a, b in atomic_pieces(text, idx, 0, len(text), size, level=2) if text[a:b].strip()]

def pack_unit(u: dict, size: int, overlap: int) -> list[dict]:
    blocks = []
    for b in u["blocks"]:
        if TOK.count(b["text"]) > size:
            blocks += [{**b, "text": p, "split": True} for p in sentence_pieces(b["text"], size)]
        else:
            blocks.append({**b, "split": False})
    out, cur, ov = [], [], 0
    for b in blocks:
        cand = "\n".join(x["text"] for x in cur + [b])
        if cur and TOK.count(cand) > size:
            out.append({"blocks": cur, "overlap": ov})
            tail, t_tok = [], 0                                            # chevauchement aligné sur les blocs
            for x in reversed(cur):
                n = TOK.count(x["text"])
                if t_tok + n > overlap or len(tail) + 1 >= len(cur):
                    break
                tail.insert(0, x); t_tok += n
            while tail and TOK.count("\n".join(x["text"] for x in tail + [b])) > size:
                t_tok -= TOK.count(tail.pop(0)["text"])
            cur, ov = tail, max(0, t_tok)
        cur.append(b)
    if cur:
        out.append({"blocks": cur, "overlap": ov})
    return out

def structure_aware_chunks(size=CHUNK_SIZE, overlap=CHUNK_OVERLAP, min_size=MIN_CHUNK_SIZE) -> list[dict]:
    chunks = []
    for doc_id in DOC_IDS:
        units = build_units(doc_id)
        drafts = []
        for u in units:
            parts = pack_unit(u, size, overlap)
            for k, p in enumerate(parts):
                drafts.append({"unit": u, "blocks": p["blocks"], "overlap": p["overlap"], "whole_unit": len(parts) == 1,
                               "part": k + 1, "n_parts": len(parts)})
        # Fusion de petites unités consécutives (entières) : si l'une des deux est < min_size et que l'ensemble
        # tient dans la taille cible, elles forment un seul chunk (pages / diapositives listées dans les métadonnées)
        merged = []
        for dft in drafts:
            if merged:
                prev = merged[-1]
                prev_txt = "\n".join(b["text"] for b in prev["blocks"])
                cur_txt = "\n".join(b["text"] for b in dft["blocks"])
                if (prev["whole_unit"] and dft["whole_unit"]
                        and (TOK.count(prev_txt) < min_size or TOK.count(cur_txt) < min_size)
                        and TOK.count(prev_txt + "\n\n" + cur_txt) <= size):
                    prev["blocks"] = prev["blocks"] + [{"text": "", "seg": None, "type": "sep"}] + dft["blocks"]
                    prev["merged_units"].append(dft["unit"]); continue
            merged.append({**dft, "merged_units": [dft["unit"]]})
        emitted_tables = set()
        for m in merged:
            text = re.sub(r"\n{3,}", "\n\n", "\n".join(b["text"] for b in m["blocks"])).strip()
            segs = [b["seg"] for b in m["blocks"] if b["seg"]]
            if not text:
                continue
            u0 = m["merged_units"][0]
            chunks.append(chunk_record(doc_id, text, "structure_aware", segs, {
                "section_title": u0["title"], "section_title_source": u0["title_source"],
                "merged_unit_count": len(m["merged_units"]), "unit_part": f"{m['part']}/{m['n_parts']}",
                "overlap_information": {"overlap_tokens_with_previous": m["overlap"],
                                        "method": "blocs entiers répétés, uniquement à l'intérieur d'une même unité"},
                "starts_at_boundary": True,
                "ends_at_boundary": not (m["blocks"][-1].get("split") and m["blocks"][-1]["text"].rstrip()[-1:] not in SENT_END),
                "cuts_mid_word": False}))
            # Chunks de tableaux : après l'unité qui les contient, en-tête répété dans chaque morceau
            tids = [t for u in m["merged_units"] for t in u["table_ids"]]
            if DOCS.get(doc_id, {}).get("file_extension") == "pdf":
                pages = {u["key"] for u in m["merged_units"]}
                tids += [t for t, p in PROCESSED_TABLES.items() if p["document_id"] == doc_id and p["page_number"] in pages]
            for tid in dict.fromkeys(tids):
                if tid in emitted_tables or tid not in PROCESSED_TABLES:
                    continue
                emitted_tables.add(tid)
                chunks += table_chunks(tid, segs)
        for tid, p in PROCESSED_TABLES.items():                            # tableaux non rattachés à une unité retenue
            if p["document_id"] == doc_id and tid not in emitted_tables:
                chunks += table_chunks(tid, [p["linked_segment_id"]] if p["linked_segment_id"] else [])
    return finalize(chunks, "str")

def table_chunks(tid: str, segs: list[str]) -> list[dict]:
    p = PROCESSED_TABLES[tid]
    groups = table_row_groups(p, min(TABLE_CHUNK_MAX, CHUNK_SIZE))
    out = []
    for g in groups:
        seg_ids = [p["linked_segment_id"]] if p["linked_segment_id"] else [s for s in segs if s]
        c = chunk_record(p["document_id"], g["markdown"], "structure_aware", seg_ids, {
            "content_type": "table", "table_id": tid, "section_title": p["section_title"],
            "section_title_source": "tableau", "table_row_range": [g["row_start"], g["row_end"]],
            "table_rows_total": len(p["data_rows"]), "header_repeated": g["header_repeated"],
            "table_extraction_method": p["extraction_method"], "table_quality_warnings": p["quality_warnings"],
            "table_also_in_page_text": p["also_in_page_text"],
            "overlap_information": {"overlap_tokens_with_previous": 0, "method": "en-tête du tableau répété"},
            "starts_at_boundary": True, "ends_at_boundary": True, "cuts_mid_word": False})
        if p["page_number"] and not c["page_number"]:
            c["page_number"], c["page_numbers"] = p["page_number"], [p["page_number"]]
        if p["slide_number"] and not c["slide_number"]:
            c["slide_number"], c["slide_numbers"] = p["slide_number"], [p["slide_number"]]
        if p["extraction_method"] == "ocr":
            c["image_id"], c["extraction_method"], c["extraction_methods"] = p["image_id"], "ocr", ["ocr"]
            c["ocr_model"], c["ocr_ids"] = "DeepSeek-OCR", [p["ocr_id"]] if p["ocr_id"] else []
        else:
            c["extraction_method"], c["extraction_methods"], c["ocr_model"] = "native", ["native"], None
        out.append(c)
    return out

# --- Évaluation des paramètres sur les données réelles ----------------------------------------------
grid = []
for size in [300, 400, 500]:
    t0 = time.perf_counter()
    ch = structure_aware_chunks(size=size, overlap=min(CHUNK_OVERLAP, size // 5))
    toks = np.array([c["token_count"] for c in ch])
    emb = np.array([TOK.count(c["text_for_embedding"]) for c in ch])
    grid.append({"CHUNK_SIZE": size, "chunks": len(ch), "tokens_moy": round(toks.mean(), 1), "tokens_méd": float(np.median(toks)),
                 "tokens_max": int(toks.max()), "% < MIN (100)": round(100 * (toks < MIN_CHUNK_SIZE).mean(), 1),
                 f"% texte+contexte > {EMBED_MAX_TOKENS}": round(100 * (emb > EMBED_MAX_TOKENS).mean(), 1),
                 "% unités découpées": round(100 * np.mean([c["unit_part"] != "1/1" for c in ch if c["content_type"] != "table"]), 1),
                 "temps_s": round(time.perf_counter() - t0, 1)})
GRID_DF = pd.DataFrame(grid)
display(GRID_DF)
GRID_DF.to_csv(M2_OUT / "evaluation" / "structure_aware_parameter_grid.csv", index=False)

# Règle : aucune entrée d'embedding > 512 tokens ; puis le moins de petits chunks ; puis la plus grande taille (plus de contexte)
ok = GRID_DF[GRID_DF[f"% texte+contexte > {EMBED_MAX_TOKENS}"] == 0]
best = (ok if len(ok) else GRID_DF).sort_values(["% < MIN (100)", "CHUNK_SIZE"], ascending=[True, False]).iloc[0]
SA_CHUNK_SIZE = int(best.CHUNK_SIZE)
SA_OVERLAP = min(CHUNK_OVERLAP, SA_CHUNK_SIZE // 5)
MAX_CHUNK_SIZE = min(MAX_CHUNK_SIZE, EMBED_MAX_TOKENS)
print(f"Paramètres retenus pour structure-aware : CHUNK_SIZE={SA_CHUNK_SIZE}, CHUNK_OVERLAP={SA_OVERLAP}, "
      f"MIN_CHUNK_SIZE={MIN_CHUNK_SIZE}, MAX_CHUNK_SIZE={MAX_CHUNK_SIZE} (abaissé à la limite d'embedding)")

t0 = time.perf_counter()
CHUNKS_STRUCTURE = structure_aware_chunks(size=SA_CHUNK_SIZE, overlap=SA_OVERLAP)
TIME_STRUCTURE = time.perf_counter() - t0
print(f"Structure-aware : {len(CHUNKS_STRUCTURE)} chunks en {TIME_STRUCTURE:.1f} s "
      f"({sum(c['content_type'] == 'table' for c in CHUNKS_STRUCTURE)} chunks de tableaux)")
for ct in ["text", "mixed", "ocr_text", "table"]:
    c = next((c for c in CHUNKS_STRUCTURE if c["content_type"] == ct), None)
    if c:
        print(f"\n--- {c['chunk_id']} [{ct}] {c['context_header']} ({c['token_count']} tokens)\n{c['chunk_text'][:400]}")