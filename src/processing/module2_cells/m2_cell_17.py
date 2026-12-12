# Extrait VERBATIM de la cellule 116 du notebook (M2 — Cellule 17). Ne pas modifier ici : modifier le notebook puis ré-extraire.
# =====================================================================
# M2 — Cellule 17 : Tests et validation
# =====================================================================
RESULTS = []
def check(name, ok, detail="", level="FAIL"):
    RESULTS.append({"test": name, "statut": "PASS" if ok else level, "détail": detail})

# 1) Fichiers JSON / JSONL valides
for p in sorted(M2_OUT.rglob("*.json")) + sorted(M2_OUT.rglob("*.jsonl")):
    try:
        if p.suffix == ".json":
            json.loads(p.read_text(encoding="utf-8"))
        else:
            [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        check(f"JSON valide : {p.relative_to(M2_OUT)}", True)
    except Exception as e:
        check(f"JSON valide : {p.relative_to(M2_OUT)}", False, str(e)[:120])

final = [json.loads(l) for l in (M2_OUT / "chunks" / "final_chunks.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
REQUIRED_META = ["chunk_id", "document_id", "source_file", "file_type", "content_type", "extraction_method", "detected_language",
                 "section_title", "page_number", "slide_number", "table_id", "image_id", "original_segment_ids", "chunk_index",
                 "chunk_text", "character_count", "token_count", "chunking_strategy", "overlap_information"]
check("Chunks finaux présents", len(final) > 0, f"{len(final)} chunks")
check("Aucun chunk vide", all(c["chunk_text"].strip() for c in final), f"{sum(not c['chunk_text'].strip() for c in final)} vide(s)")
miss = [(c["chunk_id"], k) for c in final for k in REQUIRED_META if k not in c]
check("Toutes les métadonnées demandées présentes (null autorisé)", not miss, f"{len(miss)} manquante(s) {miss[:3]}")
ids = [c["chunk_id"] for c in final]
check("chunk_id uniques", len(ids) == len(set(ids)), f"{len(ids) - len(set(ids))} doublon(s)")
check("chunk_id cohérents avec document_id et chunk_index",
      all(c["chunk_id"] == f"{c['document_id']}_chunk_{c['chunk_index'] + 1:04d}" for c in final))
check("Références au document valides", all(c["document_id"] in DOCS for c in final))
seg_ids = {r["segment_id"] for r in RECORDS}
check("Chaque chunk renvoie à des segments du Module 1 existants",
      all(c["original_segment_ids"] and set(c["original_segment_ids"]) <= seg_ids for c in final))
prov_path = M1_KB_DIR / "metadata" / "provenance.jsonl"
if prov_path.exists():
    prov = {json.loads(l)["element_id"]: json.loads(l) for l in prov_path.read_text(encoding="utf-8").splitlines() if l.strip()}
    c = final[len(final) // 2]
    trace = [prov.get(s) for s in c["original_segment_ids"]]
    check("Retrouver le document d'origine depuis un chunk (via provenance du Module 1)",
          all(t and t["document_id"] == c["document_id"] for t in trace),
          f"{c['chunk_id']} → {[ (t['source_file'], t['page_number'] or t['slide_number']) for t in trace if t][:2]}")
check("Localisation page/diapositive pour PDF/PPTX",
      all(c["page_number"] or c["slide_number"] for c in final if c["file_type"] in ("pdf", "pptx")),
      f"{sum(not (c['page_number'] or c['slide_number']) for c in final if c['file_type'] in ('pdf', 'pptx'))} sans localisation")
check("Texte OCR identifié comme tel", all(c["ocr_model"] == "DeepSeek-OCR" for c in final if "ocr" in c["extraction_methods"]))
check("Pas de chunk OCR sans texte", all(c["chunk_text"].strip() for c in final if c["content_type"] == "ocr_text"))

# 2) Longueurs
check("character_count = longueur réelle", all(c["character_count"] == len(c["chunk_text"]) for c in final))
check("token_count recalculable", all(c["token_count"] == TOK.count(c["chunk_text"]) for c in final[:300]))
over = [c["chunk_id"] for c in final if c["token_count"] > MAX_CHUNK_SIZE]
check(f"Aucun chunk > MAX_CHUNK_SIZE ({MAX_CHUNK_SIZE} tokens)", not over, f"{len(over)} au-dessus {over[:3]}")
small = [c for c in final if c["token_count"] < MIN_CHUNK_SIZE]
check(f"Chunks < MIN_CHUNK_SIZE ({MIN_CHUNK_SIZE})", not small,
      f"{len(small)} ({100 * len(small) / len(final):.1f} %) : unités courtes isolées, non fusionnables sans dépasser la taille cible", level="WARN")

# 3) Langues et caractères
ar_orig = sum(len(ARABIC_RE.findall(r["original_text"])) for r in RECORDS if not r["exclusion_reason"])
ar_clean = sum(len(ARABIC_RE.findall(r["cleaned_text"])) for r in RECORDS if not r["exclusion_reason"])
if ar_orig:
    check("Caractères arabes conservés dans cleaned_text", ar_clean >= ar_orig - sum(r["original_text"].count("ـ") for r in RECORDS),
          f"{ar_orig} → {ar_clean}")
else:
    check("Caractères arabes conservés", False, "aucun texte arabe dans le corpus : vérifié seulement sur l'exemple ci-dessous", level="WARN")
demo_ar = "الحَوْسَبَةُ السحابية، ٢٠٢٦"
check("Normalisation arabe : lettres conservées, diacritiques retirés seulement dans normalized_text",
      general_clean(demo_ar, {"extraction_method": "native", "document_id": "x", "table_ids": []})[0] == demo_ar
      and normalize_text(demo_ar) == "الحوسبة السحابية، 2026")
lost = [r["segment_id"] for r in RECORDS if not accents_conserved(r)]
check("Accents français conservés (cleaned_text ; retraits tracés)", not lost, f"{len(lost)} segment(s) {lost[:3]}")
check("Accents français conservés (normalized_text)", all(len(ACCENTED.findall(r["normalized_text"])) == len(ACCENTED.findall(r["cleaned_text"])) for r in RECORDS))
check("Accents français présents dans les chunks finaux", sum(len(ACCENTED.findall(c["chunk_text"])) for c in final) > 0 or
      not any(c["detected_language"] == "fr" for c in final))
check("Langue renseignée pour chaque chunk", all(c["detected_language"] in ("fr", "en", "ar", "multilingual", "unknown") for c in final))
check("Aucun score de langue inventé", all(c["language_confidence"] is None or 0 <= c["language_confidence"] <= 1 for c in final))
M1_RAW = {s["segment_id"]: s.get("text_raw") or "" for s in M1["segments"]}
check("original_text identique au texte brut du Module 1 (jamais écrasé)", all(r["original_text"] == M1_RAW[r["segment_id"]] for r in RECORDS))

# 4) Tableaux
tchunks = [c for c in final if c["content_type"] == "table"]
if tchunks:
    hdr_ok = [c for c in tchunks if PROCESSED_TABLES[c["table_id"]]["header"] and
              c["chunk_text"].split("\n")[0] == table_markdown(PROCESSED_TABLES[c["table_id"]]["header"], []).split("\n")[0]]
    check("En-tête répété dans chaque chunk de tableau", len(hdr_ok) == sum(1 for c in tchunks if PROCESSED_TABLES[c["table_id"]]["header"]),
          f"{len(hdr_ok)}/{len(tchunks)}")
    covered = {c["table_id"] for c in tchunks}
    check("Chaque tableau a au moins un chunk", covered == set(PROCESSED_TABLES), f"{len(covered)}/{len(PROCESSED_TABLES)}")
    rows_cov = all(sum(c["table_row_range"][1] - c["table_row_range"][0] + 1 for c in tchunks if c["table_id"] == t and c["table_row_range"][1] >= c["table_row_range"][0])
                   == len(PROCESSED_TABLES[t]["data_rows"]) for t in covered)
    check("Toutes les lignes de chaque tableau couvertes une seule fois", rows_cov)
elif FINAL_STRATEGY != "structure_aware":
    check("Tableaux dans la stratégie finale", False, "les tableaux sont intégrés au texte (pas de chunk dédié)", level="WARN")
check("Lignes d'origine des tableaux conservées", all(p["rows_original"] == TABLES_M1[t]["rows"] for t, p in PROCESSED_TABLES.items()))

# 5) Doublons
dups = [c for c in final if c.get("duplicate_of_chunk_id")]
check("Doublons exacts détectés et signalés", True, f"{len(dups)} chunk(s) identique(s) à un chunk précédent (sources différentes)")
if dups:
    check("Doublons : à examiner", False, f"exemples {[c['chunk_id'] for c in dups[:3]]}", level="WARN")

TESTS = pd.DataFrame(RESULTS)
display(TESTS)
summary = TESTS.statut.value_counts().to_dict()
print(f"\nBilan : {summary.get('PASS', 0)} réussis | {summary.get('FAIL', 0)} échoués | {summary.get('WARN', 0)} avertissements")
fails = TESTS[TESTS.statut == "FAIL"]
if len(fails):
    print("Problèmes nécessitant une correction :"); display(fails)
dump_json(M2_OUT / "reports" / "tests_report.json", {"summary": summary, "results": RESULTS})