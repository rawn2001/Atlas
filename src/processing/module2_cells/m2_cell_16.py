# Extrait VERBATIM de la cellule 114 du notebook (M2 — Cellule 16). Ne pas modifier ici : modifier le notebook puis ré-extraire.
# =====================================================================
# M2 — Cellule 16 : Sauvegarde des chunks, des métadonnées et des rapports
# =====================================================================
def dump_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1, default=str)
    tmp.replace(path)

def dump_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
    tmp.replace(path)

CLEAN_FIELDS = ["segment_id", "document_id", "source_file", "file_type", "document_title", "extraction_method", "element_subtype",
                "page_number", "slide_number", "section_index", "section_title", "section_path", "slide_title", "unit_id",
                "image_id", "image_ids", "table_ids", "ocr_id", "original_text", "cleaned_text", "normalized_text",
                "cleaning_operations", "removed_lines", "detected_language", "language_confidence", "language_method",
                "languages_present", "structural_title", "structural_title_source", "structure_elements",
                "m1_duplicate_of_native", "duplicate_of", "exclusion_reason"]
dump_json(M2_OUT / "cleaned_text" / "cleaned_segments.json", [{k: r.get(k) for k in CLEAN_FIELDS} for r in RECORDS])
dump_json(M2_OUT / "processed_tables" / "processed_tables.json", list(PROCESSED_TABLES.values()))
dump_jsonl(M2_OUT / "chunks" / "fixed_size_chunks.jsonl", CHUNKS_FIXED)
dump_jsonl(M2_OUT / "chunks" / "recursive_chunks.jsonl", CHUNKS_RECURSIVE)
dump_jsonl(M2_OUT / "chunks" / "structure_aware_chunks.jsonl", CHUNKS_STRUCTURE)
dump_jsonl(M2_OUT / "chunks" / "final_chunks.jsonl", FINAL_CHUNKS)

FIELD_DOC = {
    "chunk_id": "identifiant stable doc_NNN_chunk_NNNN", "strategy_chunk_id": "identifiant dans la stratégie d'origine",
    "document_id / source_file / file_type / document_title": "document d'origine (Module 1)",
    "content_type": "text | mixed (natif + OCR) | ocr_text | speaker_notes | table",
    "extraction_method / extraction_methods / ocr_model": "native | ocr | mixed ; DeepSeek-OCR si OCR",
    "detected_language / language_confidence / language_method / languages_present": "fr | en | ar | multilingual | unknown ; score fourni par la bibliothèque, sinon null",
    "section_title / section_title_source / section_path": "titre réel (styles DOCX, titre de diapositive, markdown OCR) ou heuristique PDF signalée",
    "page_number(s) / slide_number(s)": "localisation ; listes si plusieurs unités ont été fusionnées",
    "table_id / table_row_range / header_repeated": "chunks de tableaux",
    "image_id / related_image_ids / ocr_ids": "image source du texte OCR ; images liées",
    "original_segment_ids": "segments du Module 1 → provenance complète via provenance.jsonl",
    "chunk_index / chunk_text / normalized_text": "position dans le document ; texte nettoyé ; forme normalisée (BM25)",
    "context_header / text_for_embedding": "contexte (document > section > page) ; texte conseillé pour les embeddings",
    "character_count / token_count / tokenizer": "tailles ; token_count sans tokens spéciaux",
    "chunking_strategy / overlap_information": "stratégie ; chevauchement et chunks voisins",
    "duplicate_of_chunk_id": "chunk identique plus haut (signalé, non supprimé)",
}
per_doc = pd.DataFrame(FINAL_CHUNKS).groupby("document_id").agg(chunks=("chunk_id", "count"), tokens=("token_count", "sum"),
                                                               langues=("detected_language", lambda s: dict(Counter(s))))
dump_json(M2_OUT / "metadata" / "chunks_metadata.json", {
    "final_strategy": FINAL_STRATEGY, "parameters": FINAL_PARAMS, "n_final_chunks": len(FINAL_CHUNKS),
    "fields": FIELD_DOC, "by_content_type": dict(Counter(c["content_type"] for c in FINAL_CHUNKS)),
    "by_language": dict(Counter(c["detected_language"] for c in FINAL_CHUNKS)),
    "by_document": per_doc.reset_index().to_dict(orient="records"),
    "source_module1_kb": str(M1_KB_DIR), "language_detection_method": LANG_METHOD,
})
MODULE2_REPORT = {
    "generated_at": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"),
    "inputs": {"documents": len(DOCS), "segments": len(RECORDS), "tables": len(PROCESSED_TABLES), "images": len(IMAGES_M1)},
    "cleaning": {"segments_retained": len(ELIGIBLE), "exclusions": dict(Counter(r["exclusion_reason"] for r in RECORDS if r["exclusion_reason"])),
                 "operations": dict(Counter(op for r in RECORDS for op in r["cleaning_operations"])),
                 "boilerplate_lines_by_document": {d: sorted(v) for d, v in BOILERPLATE.items() if v}},
    "language_detection": {"method": LANG_METHOD, "comparison": summary_cmp,
                           "segments_by_language": dict(Counter(r["detected_language"] for r in RECORDS if not r["exclusion_reason"]))},
    "structure": dict(Counter(e["type"] for r in RECORDS for e in r["structure_elements"])),
    "tables": {"processed": len(PROCESSED_TABLES), "with_warnings": sum(p["quality_status"] == "warning" for p in PROCESSED_TABLES.values())},
    "parameter_grid": GRID_DF.to_dict(orient="records"),
    "comparison": COMPARISON.to_dict(orient="records"), "scores": SCORES.reset_index().to_dict(orient="records"),
    "final_strategy": FINAL_STRATEGY, "final_parameters": FINAL_PARAMS, "final_chunks": len(FINAL_CHUNKS),
}
dump_json(M2_OUT / "reports" / "module2_report.json", MODULE2_REPORT)

README_M2 = f"""# Module 2 — Text Processing, Cleaning, Structural Analysis and Intelligent Chunking

Entrée : base de connaissances du Module 1 (`{M1_KB_DIR}`), lue sans modification.

## Fichiers
| Fichier | Contenu |
|---|---|
| `cleaned_text/cleaned_segments.json` | un enregistrement par segment : `original_text`, `cleaned_text`, `normalized_text`, opérations de nettoyage, langue, éléments de structure, motif d'exclusion éventuel |
| `processed_tables/processed_tables.json` | tableaux : lignes d'origine, en-tête, markdown, linéarisation ligne par ligne, avertissements de qualité |
| `chunks/fixed_size_chunks.jsonl` · `recursive_chunks.jsonl` · `structure_aware_chunks.jsonl` | les trois stratégies (même schéma) |
| `chunks/final_chunks.jsonl` | **chunks retenus ({FINAL_STRATEGY})** → entrée du Module 3 |
| `metadata/chunks_metadata.json` | description des champs, paramètres, répartition par document, type et langue |
| `reports/inspection_report.json` · `module2_report.json` | inspection du Module 1 ; synthèse complète du Module 2 |
| `evaluation/chunking_comparison.csv` · `structure_aware_parameter_grid.csv` · `language_detection_comparison.csv` | évaluations |
| `reports/tests_report.json` | résultats des tests de validation |

## Paramètres retenus
{json.dumps(FINAL_PARAMS, ensure_ascii=False)}

## Pour le Module 3
Calculer les embeddings sur `text_for_embedding` (contexte + texte) et conserver `chunk_id`. La provenance détaillée de chaque chunk se retrouve via `original_segment_ids` → `segments.jsonl` / `provenance.jsonl` du Module 1. Si le modèle d'embedding retenu n'utilise pas le tokenizer `{TOK.name}`, recompter les tokens.
"""
(M2_OUT / "README.md").write_text(README_M2, encoding="utf-8")

files = [{"fichier": str(p.relative_to(M2_OUT)), "Ko": round(p.stat().st_size / 1024, 1)} for p in sorted(M2_OUT.rglob("*")) if p.is_file()]
display(pd.DataFrame(files))