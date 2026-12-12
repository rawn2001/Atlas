# Extrait VERBATIM de la cellule 91 du notebook (M2 — Cellule 5). Ne pas modifier ici : modifier le notebook puis ré-extraire.
# =====================================================================
# M2 — Cellule 5 : Vérification et préparation des données
# =====================================================================
REQUIRED = ["segment_id", "document_id", "source_file", "file_type", "extraction_method", "text_raw"]
checks = []
missing = [(s.get("segment_id"), k) for s in M1["segments"] for k in REQUIRED if k not in s]
checks.append(("Champs obligatoires présents", not missing, f"{len(missing)} manquant(s)"))
ids = [s["segment_id"] for s in M1["segments"]]
checks.append(("segment_id uniques", len(ids) == len(set(ids)), f"{len(ids) - len(set(ids))} doublon(s)"))
orph = [s["segment_id"] for s in M1["segments"] if s["document_id"] not in DOCS]
checks.append(("document_id connus", not orph, f"{len(orph)} orphelin(s)"))
bad_loc = [s["segment_id"] for s in M1["segments"] if (s["file_type"] == "pdf" and not s.get("page_number"))
           or (s["file_type"] == "pptx" and not s.get("slide_number"))]
checks.append(("Page (PDF) / diapositive (PPTX) renseignée", not bad_loc, f"{len(bad_loc)} sans localisation"))
bad_m = [s["segment_id"] for s in M1["segments"] if s.get("extraction_method") not in ("native", "ocr")]
checks.append(("extraction_method ∈ {native, ocr}", not bad_m, f"{len(bad_m)} invalide(s)"))
bad_t = [t for t, tb in TABLES_M1.items() if not isinstance(tb.get("rows"), list)]
checks.append(("Tableaux avec lignes exploitables", not bad_t, f"{len(bad_t)} invalide(s)"))
display(pd.DataFrame([(c, "✅" if ok else "❌", d) for c, ok, d in checks], columns=["vérification", "résultat", "détail"]))
if missing or orph:
    raise ValueError("Données du Module 1 incomplètes : corriger avant de continuer (voir tableau ci-dessus).")

def doc_title(doc_id: str) -> str:
    d = DOCS.get(doc_id, {})
    t = (d.get("document_properties") or {}).get("title")
    return t.strip() if isinstance(t, str) and len(t.strip()) > 3 else Path(d.get("file_name") or doc_id).stem

# Une fiche de travail par segment : le texte original n'est JAMAIS écrasé
RECORDS = []
for s in M1["segments"]:
    RECORDS.append({
        "segment_id": s["segment_id"], "document_id": s["document_id"], "source_file": s["source_file"],
        "file_type": s["file_type"], "document_title": doc_title(s["document_id"]),
        "extraction_method": s["extraction_method"], "element_subtype": s.get("element_subtype"),
        "page_number": s.get("page_number"), "slide_number": s.get("slide_number"),
        "section_index": s.get("section_index"), "section_title": s.get("section_title"),
        "section_path": s.get("section_path"), "slide_title": s.get("slide_title"),
        "unit_id": s.get("unit_id"), "image_id": s.get("image_id"), "image_ids": s.get("image_ids") or [],
        "table_ids": s.get("table_ids") or [], "ocr_id": s.get("ocr_id"),
        "m1_duplicate_of_native": bool(s.get("duplicate_of_native")), "m1_native_text_overlap": s.get("native_text_overlap"),
        "original_text": s.get("text_raw") or "", "m1_cleaned_text": s.get("text") or "",
        "exclusion_reason": None,
    })
for r in RECORDS:
    if r["m1_duplicate_of_native"]:
        r["exclusion_reason"] = "ocr_doublon_du_natif (signalé par le Module 1)"
prep = pd.DataFrame(RECORDS)
print(f"{len(RECORDS)} segments préparés")
display(prep.groupby(["file_type", "extraction_method"]).size().unstack(fill_value=0))