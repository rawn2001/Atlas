# Extrait VERBATIM de la cellule 95 du notebook (M2 — Cellule 7). Ne pas modifier ici : modifier le notebook puis ré-extraire.
# =====================================================================
# M2 — Cellule 7 : Normalisation arabe, française et anglaise
# =====================================================================
import warnings
with warnings.catch_warnings():
    warnings.simplefilter("ignore")                               # PyArabic émet des SyntaxWarning sous Python 3.12+
    try:
        import pyarabic.araby as araby
    except ImportError:
        araby = None

AR_CFG = {"strip_tashkeel": True, "strip_tatweel": True, "normalize_alef": True, "normalize_hamza": False,
          "alef_maqsura_to_yeh": False, "teh_marbuta_to_heh": False, "arabic_digits_to_ascii": True}
AR_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
TASHKEEL = re.compile("[ؐ-ًؚ-ٰٟۖ-ۭ]")
PUNCT_MAP = {"‘": "'", "’": "'", "‚": "'", "‛": "'", "“": '"', "”": '"', "„": '"',
             "«": '"', "»": '"', "–": "-", "—": "-", "−": "-", "…": "...", "·": "·"}

def normalize_arabic(t: str) -> str:
    if not ARABIC_RE.search(t):
        return t
    if AR_CFG["strip_tashkeel"]:
        t = araby.strip_tashkeel(t) if araby else TASHKEEL.sub("", t)
    if AR_CFG["strip_tatweel"]:
        t = araby.strip_tatweel(t) if araby else t.replace("ـ", "")
    if AR_CFG["normalize_alef"]:
        t = re.sub("[آأإٱ]", "ا", t)     # آ أ إ ٱ → ا
    if AR_CFG["normalize_hamza"] and araby:
        t = araby.normalize_hamza(t)
    if AR_CFG["alef_maqsura_to_yeh"]:
        t = t.replace("ى", "ي")
    if AR_CFG["teh_marbuta_to_heh"]:
        t = t.replace("ة", "ه")
    if AR_CFG["arabic_digits_to_ascii"]:
        t = t.translate(AR_DIGITS)
    t = re.sub(r"\s+([،؛؟])", r"\1", t)                          # pas d'espace avant la ponctuation arabe
    return t

def normalize_text(cleaned: str) -> str:
    """Forme destinée à l'appariement lexical (BM25 du Module 4). Les accents et la casse sont conservés."""
    t = normalize_arabic(cleaned)
    for k, v in PUNCT_MAP.items():
        t = t.replace(k, v)
    t = re.sub(r"[ ]{2,}", " ", t)
    return t.strip()

for r in RECORDS:
    r["normalized_text"] = normalize_text(r["cleaned_text"])

n_ar = sum(1 for r in RECORDS if ARABIC_RE.search(r["cleaned_text"]))
print(f"PyArabic : {'disponible' if araby else 'absent (repli regex)'} | configuration : {AR_CFG}")
print(f"Segments contenant de l'arabe : {n_ar}")
for r in [r for r in RECORDS if ARABIC_RE.search(r["cleaned_text"])][:3]:
    print(f"  {r['segment_id']} ({r['extraction_method']}) : {r['cleaned_text'][:120]!r}\n    → {r['normalized_text'][:120]!r}")
if n_ar == 0:
    print("Le corpus ne contient pas d'arabe : la normalisation est montrée sur une phrase de DÉMONSTRATION (hors corpus) :")
demo = "إِنَّ الحَوْسَبَةَ السَّحَابِيَّةَ تُتِيحُ الوُصُولَ ـــ إلى الموارد ، في ٣ دقائق ؟"
print(f"  démo : {demo}\n    → {normalize_text(demo)}")

changed = [r for r in RECORDS if r["normalized_text"] != r["cleaned_text"] and not r["exclusion_reason"]]
print(f"\nSegments dont la forme normalisée diffère du texte nettoyé : {len(changed)}")
if changed:
    r = changed[0]
    diff = [(a, b) for a, b in zip(r["cleaned_text"], r["normalized_text"]) if a != b][:5]
    print(f"Exemple {r['segment_id']} : substitutions {diff}")
lost = [r["segment_id"] for r in RECORDS if not accents_conserved(r)
        or len(ACCENTED.findall(r["normalized_text"])) != len(ACCENTED.findall(r["cleaned_text"]))]
print(f"Segments ayant perdu des lettres accentuées sans trace : {len(lost)} (attendu : 0)")