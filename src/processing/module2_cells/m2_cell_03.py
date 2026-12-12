# Extrait VERBATIM de la cellule 87 du notebook (M2 — Cellule 3). Ne pas modifier ici : modifier le notebook puis ré-extraire.
# =====================================================================
# M2 — Cellule 3 : Inspection des résultats du Module 1
# =====================================================================
import json, os, re, sys, time, math, hashlib, unicodedata, html, bisect, statistics
from pathlib import Path
from collections import Counter, defaultdict
import pandas as pd
import numpy as np
from IPython.display import display, Markdown

WORKING = Path("/kaggle/working")
M2_OUT = WORKING / "module2_output"
for sub in ["cleaned_text", "processed_tables", "chunks", "metadata", "reports", "evaluation"]:
    (M2_OUT / sub).mkdir(parents=True, exist_ok=True)

def locate_m1_kb() -> tuple[Path, str]:
    """Trouve la base du Module 1 : variable PATHS de la session, sinon recherche du manifeste sur disque."""
    if "PATHS" in globals() and hasattr(globals()["PATHS"], "kb_dir"):
        kb_dir = Path(globals()["PATHS"].kb_dir)
        if (kb_dir / "metadata" / "kb_manifest.json").exists():
            return kb_dir, "variable PATHS du Module 1 (session en cours)"
    found = [f for f in sorted(WORKING.rglob("kb_manifest.json")) if "module2_output" not in f.parts]
    if not found:
        raise FileNotFoundError("Aucun kb_manifest.json sous /kaggle/working : exécuter d'abord le Module 1 "
                                "ou ajouter sa sortie comme dataset d'entrée.")
    return found[0].parent.parent, "recherche de kb_manifest.json sur disque"

M1_KB_DIR, how = locate_m1_kb()
MANIFEST = json.loads((M1_KB_DIR / "metadata" / "kb_manifest.json").read_text(encoding="utf-8"))
print(f"Base du Module 1 : {M1_KB_DIR}  (trouvée via : {how})")
print(f"Schéma {MANIFEST.get('schema_version')} — créée le {MANIFEST.get('created_at')}")

# 1) Fichiers réellement présents (les images et le cache sont résumés)
inv = []
for f in sorted(M1_KB_DIR.rglob("*")):
    if not f.is_file():
        continue
    rel = f.relative_to(M1_KB_DIR)
    group = rel.parts[0] if len(rel.parts) > 1 else "."
    if group in ("images", "_cache") and f.suffix not in (".json",) or "inputs" in rel.parts or "experiment" in rel.parts:
        group = f"{group} (binaires/cache)"
    inv.append({"dossier": group, "fichier": str(rel), "extension": f.suffix, "Ko": f.stat().st_size / 1024})
inv_df = pd.DataFrame(inv)
display(inv_df.groupby("dossier").agg(fichiers=("fichier", "count"), taille_Mo=("Ko", lambda s: round(s.sum() / 1024, 1))))
display(inv_df[inv_df.extension.isin([".json", ".jsonl", ".txt", ".csv"]) & ~inv_df.dossier.str.contains("binaires")]
        [["fichier", "Ko"]].round(1).reset_index(drop=True))

# 2) Fichiers déclarés par le manifeste : présents ?
declared = []
for key, rel in MANIFEST.get("files", {}).items():
    matches = list(M1_KB_DIR.glob(rel.replace("XXX", "*")))
    declared.append({"clé": key, "chemin": rel, "présent": bool(matches), "nb": len(matches)})
display(pd.DataFrame(declared))

def read_jsonl_safe(path: Path) -> list[dict]:
    rows, bad = [], 0
    if not path.exists():
        return rows
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    bad += 1
    if bad:
        print(f"⚠️ {bad} ligne(s) JSONL illisible(s) ignorée(s) dans {path.name}")
    return rows

_seg = read_jsonl_safe(M1_KB_DIR / "text" / "segments.jsonl")
_tab = read_jsonl_safe(M1_KB_DIR / "tables" / "tables.jsonl")
_img = json.loads((M1_KB_DIR / "images" / "images_index.json").read_text(encoding="utf-8")) if (M1_KB_DIR / "images" / "images_index.json").exists() else []
_docs = json.loads((M1_KB_DIR / "documents" / "documents.json").read_text(encoding="utf-8"))
_ocr = read_jsonl_safe(M1_KB_DIR / "ocr" / "ocr_results.jsonl")

# 3) Champs réellement présents et taux de valeurs nulles
seg_df = pd.DataFrame(_seg)
null_rates = (seg_df.isna().mean() * 100).round(1).rename("% null").to_frame()
null_rates["exemple"] = [str(seg_df[c].dropna().iloc[0])[:60] if seg_df[c].notna().any() else None for c in seg_df.columns]
display(Markdown("**Champs des segments du Module 1 (taux de valeurs nulles)**")); display(null_rates)

# 4) Exemples réels
def show_json(title, obj, maxlen=900):
    display(Markdown(f"**{title}**\n```json\n{json.dumps(obj, ensure_ascii=False, indent=1)[:maxlen]}\n```"))
for ft in ["pdf", "pptx", "docx"]:
    ex = next((s for s in _seg if s.get("file_type") == ft and s.get("extraction_method") == "native" and len(s.get("text") or "") > 150), None)
    if ex: show_json(f"Segment natif {ft.upper()}", {**ex, "text_raw": ex["text_raw"][:250], "text": ex["text"][:250]})
ex = next((s for s in _seg if s.get("extraction_method") == "ocr"), None)
if ex: show_json("Segment OCR", {**ex, "text_raw": ex["text_raw"][:250], "text": ex["text"][:250]})
if _tab: show_json("Tableau", {**_tab[0], "rows": _tab[0]["rows"][:3], "columns": _tab[0]["columns"]})

# 5) Statistiques et problèmes détectés
ARABIC_RE = re.compile(r"[؀-ۿݐ-ݿࢠ-ࣿﭐ-﷿ﹰ-﻿]")
LATIN_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ]")
def script_profile(t: str) -> str:
    a, l = len(ARABIC_RE.findall(t or "")), len(LATIN_RE.findall(t or ""))
    if a + l == 0: return "aucune lettre"
    if a / (a + l) > 0.8: return "arabe"
    if l / (a + l) > 0.8: return "latin (fr/en)"
    return "mixte arabe/latin"

texts = [s.get("text") or "" for s in _seg]
problems = {
    "segments vides (texte nul ou blanc)": sum(1 for t in texts if not t.strip()),
    "segments très courts (< 20 caractères)": sum(1 for t in texts if 0 < len(t.strip()) < 20),
    "segments OCR signalés doublons du natif (Module 1)": sum(1 for s in _seg if s.get("duplicate_of_native")),
    "segments contenant un tableau HTML (sortie OCR)": sum(1 for s in _seg if "<table" in (s.get("text_raw") or "").lower()),
    "pages PDF se terminant par leur numéro de page": sum(1 for s in _seg if s.get("file_type") == "pdf" and s.get("page_number")
                                                          and (s.get("text") or "").strip().splitlines()[-1:] == [str(s["page_number"])]),
    "segments PDF sans numéro de page": sum(1 for s in _seg if s.get("file_type") == "pdf" and not s.get("page_number")),
    "segments PPTX sans numéro de diapositive": sum(1 for s in _seg if s.get("file_type") == "pptx" and not s.get("slide_number")),
    "tableaux à structure à valider (OCR)": sum(1 for t in _tab if t.get("structure_validation_required")),
    "tableaux peu remplis (fill_ratio < 0,5)": sum(1 for t in _tab if (t.get("fill_ratio") or 0) < 0.5),
    "images OCRisées sans texte reconnu": sum(1 for o in _ocr if o.get("inference_status") in ("success", "empty_output") and not (o.get("recognized_text") or "").strip()),
    "identifiants de segments dupliqués": len(_seg) - len({s["segment_id"] for s in _seg}),
}
doc_formats = Counter(d.get("file_extension") for d in _docs)
INSPECTION_REPORT = {
    "m1_kb_dir": str(M1_KB_DIR), "located_via": how,
    "documents": len(_docs), "documents_by_format": dict(doc_formats),
    "text_segments": len(_seg),
    "segments_by_method": dict(Counter(s.get("extraction_method") for s in _seg)),
    "segments_by_subtype": dict(Counter(s.get("element_subtype") for s in _seg)),
    "tables": len(_tab), "tables_by_method": dict(Counter(t.get("extraction_method") for t in _tab)),
    "images_referenced": len(_img), "images_by_kind": dict(Counter(i.get("image_kind") for i in _img)),
    "images_ocr_status": dict(Counter(i.get("OCR_status") for i in _img)),
    "ocr_results": len(_ocr),
    "scripts_detected_in_segments": dict(Counter(script_profile(t) for t in texts if t.strip())),
    "languages_note": "Profil d'écriture uniquement (latin/arabe) ; la détection fr/en/ar par segment est faite en cellule 8.",
    "documents_note": f"{len(_docs)} documents dans la base (le cahier des charges en annonce 26).",
    "problems_detected": problems,
}
with open(M2_OUT / "reports" / "inspection_report.json", "w", encoding="utf-8") as f:
    json.dump(INSPECTION_REPORT, f, ensure_ascii=False, indent=2)

display(Markdown("### Rapport d'inspection"))
display(pd.DataFrame([("Documents", len(_docs)), ("Formats", dict(doc_formats)), ("Segments textuels", len(_seg)),
                      ("… par méthode", INSPECTION_REPORT["segments_by_method"]), ("Tableaux", len(_tab)),
                      ("… par méthode", INSPECTION_REPORT["tables_by_method"]), ("Images référencées", len(_img)),
                      ("Résultats OCR", len(_ocr)), ("Écritures présentes", INSPECTION_REPORT["scripts_detected_in_segments"])],
                     columns=["élément", "valeur"]))
display(pd.Series(problems, name="nombre").to_frame())
print(f"Rapport écrit : {M2_OUT / 'reports' / 'inspection_report.json'}")