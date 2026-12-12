# Extrait VERBATIM de la cellule 110 du notebook (M2 — Cellule 14). Ne pas modifier ici : modifier le notebook puis ré-extraire.
# =====================================================================
# M2 — Cellule 14 : Comparaison des trois stratégies (mêmes données)
# =====================================================================
# Pour être équitable, les trois stratégies sont comparées à la même taille cible (celle retenue en cellule 13).
t0 = time.perf_counter(); CHUNKS_FIXED = fixed_size_chunks(SA_CHUNK_SIZE, SA_OVERLAP); TIME_FIXED = time.perf_counter() - t0
t0 = time.perf_counter(); CHUNKS_RECURSIVE = recursive_chunks(SA_CHUNK_SIZE, SA_OVERLAP); TIME_RECURSIVE = time.perf_counter() - t0

TABLE_LINES = {}                                                     # ligne markdown → (table, en-tête ?)
for tid, p in PROCESSED_TABLES.items():
    if tid in INLINE_TABLES:
        md = p["markdown"].split("\n")
        if md:
            TABLE_LINES.setdefault(md[0], (tid, True))
            for line in md[2:]:
                TABLE_LINES.setdefault(line, (tid, False))

def table_metrics(chunks):
    with_rows, with_header, spread = 0, 0, defaultdict(set)
    for c in chunks:
        lines = c["chunk_text"].split("\n")
        tabs_rows = {TABLE_LINES[l][0] for l in lines if l in TABLE_LINES and not TABLE_LINES[l][1]}
        tabs_head = {TABLE_LINES[l][0] for l in lines if l in TABLE_LINES and TABLE_LINES[l][1]}
        for t in tabs_rows:
            with_rows += 1; with_header += t in tabs_head; spread[t].add(c["chunk_id"])
    return (round(100 * with_header / with_rows, 1) if with_rows else None), sum(1 for v in spread.values() if len(v) > 1)

def unit_integrity(chunks) -> float:
    """% des segments (pages, diapositives, sections, textes OCR) tenant dans la taille cible
    qui se retrouvent ENTIERS dans un seul chunk."""
    ok = tot = 0
    for doc_id in DOC_IDS:
        _, spans = STREAMS[doc_id]
        dch = [c for c in chunks if c["document_id"] == doc_id]
        for sp in spans:
            if TOK.count(REC_BY_ID[sp["segment_id"]]["cleaned_text"]) > SA_CHUNK_SIZE:
                continue
            tot += 1
            if dch and "char_span_in_document_stream" in dch[0]:
                ok += any(c["char_span_in_document_stream"][0] <= sp["start"] and c["char_span_in_document_stream"][1] >= sp["end"] for c in dch)
            else:
                ok += any(sp["segment_id"] in c["original_segment_ids"] and c.get("unit_part", "1/1") == "1/1" for c in dch)
    return round(100 * ok / tot, 1) if tot else None

def strategy_metrics(name, chunks, seconds):
    toks = np.array([c["token_count"] for c in chunks]) if chunks else np.array([0])
    keys = [norm_key(c["chunk_text"]) for c in chunks]
    dup = len(keys) - len(set(keys))
    loc_ok = [bool(c["original_segment_ids"]) and bool(c["document_id"]) and
              (c["file_type"] not in ("pdf", "pptx") or bool(c["page_number"] or c["slide_number"])) for c in chunks]
    hdr, split_tables = table_metrics(chunks)
    return {"stratégie": name, "chunks": len(chunks), "tokens_moyenne": round(toks.mean(), 1), "tokens_min": int(toks.min()),
            "tokens_max": int(toks.max()), "chunks_vides": sum(1 for c in chunks if not c["chunk_text"].strip()),
            "doublons": dup, "temps_s": round(seconds, 2),
            "références_sources_%": round(100 * np.mean(loc_ok), 1),
            "unités_intactes_%": unit_integrity(chunks),
            "début_sur_frontière_%": round(100 * np.mean([c["starts_at_boundary"] for c in chunks]), 1),
            "fin_sur_frontière_%": round(100 * np.mean([c["ends_at_boundary"] for c in chunks]), 1),
            "coupes_en_milieu_de_mot_%": round(100 * np.mean([c["cuts_mid_word"] for c in chunks]), 1),
            "lignes_de_tableau_avec_en-tête_%": hdr, "tableaux_coupés": split_tables,
            f"%_>_{EMBED_MAX_TOKENS}_tokens_(avec_contexte)": round(100 * np.mean([TOK.count(c["text_for_embedding"]) > EMBED_MAX_TOKENS for c in chunks]), 1),
            "%_<_MIN": round(100 * np.mean(toks < MIN_CHUNK_SIZE), 1)}

COMPARISON = pd.DataFrame([strategy_metrics("fixed_size", CHUNKS_FIXED, TIME_FIXED),
                           strategy_metrics("recursive", CHUNKS_RECURSIVE, TIME_RECURSIVE),
                           strategy_metrics("structure_aware", CHUNKS_STRUCTURE, TIME_STRUCTURE)])
display(COMPARISON.set_index("stratégie").T)
COMPARISON.to_csv(M2_OUT / "evaluation" / "chunking_comparison.csv", index=False, encoding="utf-8-sig")

# Exemples réels : le même passage d'un document selon chaque stratégie
for ft in ["docx", "pptx"]:
    doc = next((d for d in DOC_IDS if DOCS[d].get("file_extension") == ft), None)
    if not doc:
        continue
    display(Markdown(f"#### Exemples — {DOCS[doc]['file_name']}"))
    for name, ch in [("fixed_size", CHUNKS_FIXED), ("recursive", CHUNKS_RECURSIVE), ("structure_aware", CHUNKS_STRUCTURE)]:
        c = next((c for c in ch if c["document_id"] == doc and c["chunk_index"] == 1), next((c for c in ch if c["document_id"] == doc), None))
        if c is None:
            continue
        display(Markdown(f"**{name}** — `{c['chunk_id']}` | {c['token_count']} tokens | titre : {c['section_title']} | "
                         f"page/diapo : {c['page_number'] or c['slide_number']}\n```\n{c['chunk_text'][:450]}\n```"))

m = COMPARISON.set_index("stratégie")
display(Markdown(f"""
#### Analyse (chiffres ci-dessus)
- **Taille fixe** : tailles régulières, mais {m.loc['fixed_size', 'unités_intactes_%']} % seulement d'unités intactes, et seulement {m.loc['fixed_size', 'fin_sur_frontière_%']} % des chunks se terminent sur une frontière de phrase ou de ligne, et {m.loc['fixed_size', 'coupes_en_milieu_de_mot_%']} % coupent un mot. Seulement {m.loc['fixed_size', 'lignes_de_tableau_avec_en-tête_%']} % des morceaux de tableaux gardent leur en-tête. Le contexte (titre de section) n'est pas pris en compte.
- **Récursive** : respecte les paragraphes et les phrases ({m.loc['recursive', 'fin_sur_frontière_%']} % de fins sur frontière, {m.loc['recursive', 'coupes_en_milieu_de_mot_%']} % de mots coupés). Mais elle ignore les unités du document : seulement {m.loc['recursive', 'unités_intactes_%']} % des pages, diapositives et sections qui tiennent dans un chunk y restent entières. Un chunk peut donc mélanger la fin d'une diapositive et le début de la suivante, et les tableaux longs sont coupés sans en-tête répété ({m.loc['recursive', 'tableaux_coupés']} tableau(x) coupé(s)).
- **Structure-aware** : {m.loc['structure_aware', 'unités_intactes_%']} % d'unités intactes. Chaque chunk correspond à une page, une diapositive ou une section, ou à plusieurs petites unités consécutives fusionnées. Le titre est conservé ; le texte OCR est rattaché à la diapositive ou à la page où il apparaît. Les tableaux ont leurs propres chunks, avec l'en-tête répété ({m.loc['structure_aware', 'lignes_de_tableau_avec_en-tête_%']} %). Limites : tailles plus variables, et {m.loc['structure_aware', '%_<_MIN']} % de chunks sous {MIN_CHUNK_SIZE} tokens (diapositives isolées très courtes).
"""))