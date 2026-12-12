# Extrait VERBATIM de la cellule 97 du notebook (M2 — Cellule 8). Ne pas modifier ici : modifier le notebook puis ré-extraire.
# =====================================================================
# M2 — Cellule 8 : Détection linguistique (comparaison puis méthode retenue)
# =====================================================================
from langdetect import DetectorFactory, detect_langs
from langdetect.lang_detect_exception import LangDetectException
DetectorFactory.seed = 0                                          # langdetect est aléatoire sans graine

LINGUA = None
if LIBS_OK.get("lingua"):
    from lingua import Language, LanguageDetectorBuilder
    LINGUA = LanguageDetectorBuilder.from_languages(Language.FRENCH, Language.ENGLISH, Language.ARABIC).build()

MIN_LETTERS = 20
def letters(t): return sum(ch.isalpha() for ch in t)

def ld_detect(t):
    try:
        best = max(detect_langs(t), key=lambda x: x.prob)
        return best.lang, round(best.prob, 4)
    except LangDetectException:
        return None, None

def lingua_detect(t):
    vals = LINGUA.compute_language_confidence_values(t)
    return (vals[0].language.iso_code_639_1.name.lower(), round(vals[0].value, 4)) if vals else (None, None)

# --- Comparaison sur les segments réels (sans vérité terrain : accord + vitesse, aucune « précision » inventée)
sample = [r for r in RECORDS if not r["exclusion_reason"] and letters(r["cleaned_text"]) >= MIN_LETTERS]
cmp_rows, t_ld, t_li = [], 0.0, 0.0
for r in sample:
    t0 = time.perf_counter(); a = ld_detect(r["cleaned_text"]); t_ld += time.perf_counter() - t0
    if LINGUA:
        t0 = time.perf_counter(); b = lingua_detect(r["cleaned_text"]); t_li += time.perf_counter() - t0
    else:
        b = (None, None)
    cmp_rows.append({"segment_id": r["segment_id"], "chars": len(r["cleaned_text"]), "langdetect": a[0], "p_langdetect": a[1],
                     "lingua": b[0], "p_lingua": b[1]})
LANG_CMP = pd.DataFrame(cmp_rows)
LANG_CMP["langdetect_hors_cible"] = ~LANG_CMP.langdetect.isin(["fr", "en", "ar"])
summary_cmp = {"segments comparés": len(LANG_CMP),
               "langdetect : temps total (s)": round(t_ld, 2), "Lingua : temps total (s)": round(t_li, 2) if LINGUA else None,
               "langdetect : réponses hors fr/en/ar": int(LANG_CMP.langdetect_hors_cible.sum()),
               "accord langdetect = Lingua (%)": round(100 * (LANG_CMP.langdetect == LANG_CMP.lingua).mean(), 1) if LINGUA else None}
display(pd.Series(summary_cmp).to_frame("valeur"))
display(pd.crosstab(LANG_CMP.langdetect, LANG_CMP.lingua) if LINGUA else LANG_CMP.langdetect.value_counts())
dis = LANG_CMP[LANG_CMP.langdetect != LANG_CMP.lingua].head(6)
for _, d in dis.iterrows():
    txt = next(r["cleaned_text"] for r in sample if r["segment_id"] == d.segment_id)
    print(f"[désaccord] {d.segment_id} langdetect={d.langdetect} lingua={d.lingua} : {txt[:110]!r}")
LANG_CMP.to_csv(M2_OUT / "evaluation" / "language_detection_comparison.csv", index=False, encoding="utf-8-sig")

# --- Méthode retenue
LANG_METHOD = "lingua" if LINGUA else "langdetect"
print(f"\nMéthode retenue : {LANG_METHOD}. Lingua est restreint aux 3 langues cibles, déterministe et conçu pour les textes "
      "courts (titres de diapositives) ; langdetect sert de repli. L'arabe est d'abord repéré par l'écriture (Unicode).")

def detect_language(text: str) -> dict:
    """Langue d'un texte : fr | en | ar | multilingual | unknown. Score = valeur réellement renvoyée par la bibliothèque."""
    t = text or ""
    a, l = len(ARABIC_RE.findall(t)), len(LATIN_RE.findall(t))
    if a + l < MIN_LETTERS:
        return {"detected_language": "unknown", "language_confidence": None, "language_method": "trop_court", "languages_present": []}
    if a / (a + l) >= 0.2 and l / (a + l) >= 0.2:
        return {"detected_language": "multilingual", "language_confidence": None, "language_method": "écriture_unicode",
                "languages_present": ["ar", "latin"]}
    if a / (a + l) > 0.8:
        lang, p = (lingua_detect(t) if LINGUA else ld_detect(t))
        return {"detected_language": "ar", "language_confidence": p if lang == "ar" else None,
                "language_method": "écriture_unicode", "languages_present": ["ar"]}
    det = lingua_detect if LINGUA else ld_detect
    lang, p = det(t)
    # Mélange fr/en : vote par ligne suffisamment longue, pondéré par le nombre de lettres
    votes = Counter()
    for line in t.splitlines():
        if letters(line) >= MIN_LETTERS:
            lg, _ = det(line)
            if lg in ("fr", "en"):
                votes[lg] += letters(line)
    tot = sum(votes.values())
    if tot and len(votes) == 2 and min(votes.values()) / tot >= 0.3:
        return {"detected_language": "multilingual", "language_confidence": None, "language_method": f"{LANG_METHOD}_par_ligne",
                "languages_present": sorted(votes)}
    if lang not in ("fr", "en", "ar"):
        return {"detected_language": "unknown", "language_confidence": p, "language_method": LANG_METHOD, "languages_present": []}
    return {"detected_language": lang, "language_confidence": p, "language_method": LANG_METHOD, "languages_present": [lang]}

t0 = time.perf_counter()
for r in RECORDS:
    r.update(detect_language(r["cleaned_text"]) if not r["exclusion_reason"] else
             {"detected_language": None, "language_confidence": None, "language_method": None, "languages_present": []})
print(f"Détection sur {len(RECORDS)} segments en {time.perf_counter() - t0:.1f} s")
lang_df = pd.DataFrame(RECORDS)
display(pd.crosstab(lang_df.document_id, lang_df.detected_language.fillna("exclu")))