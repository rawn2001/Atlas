# Extrait VERBATIM de la cellule 93 du notebook (M2 — Cellule 6). Ne pas modifier ici : modifier le notebook puis ré-extraire.

# =====================================================================
# M2 — Cellule 6 : Nettoyage général
# =====================================================================

LIGATURES = {
    "ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl",
    "ﬃ": "ffi", "ﬄ": "ffl", "ﬅ": "st", "ﬆ": "st"
}

SPACES = {
    " ": " ", " ": " ", " ": " ", " ": " ",
    " ": " ", "　": " ", "\t": " "
}

ZERO_WIDTH = re.compile("[​⁠﻿]")  # ZWJ/ZWNJ conservés (arabe/persan)
CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
PUA = re.compile("[-]")

BULLET_LINE = re.compile(
    r"^\s*(?:[•▪◦●○■□◆◇❑❒❖➢➤➔►▶✓✔✗–]+|-(?=\s)|\*(?=\s))\s*(?=\S)"
)

HYPHEN_BREAK = re.compile(r"(?<=[a-zà-öø-ÿ])-\n(?=[a-zà-öø-ÿ])")

MOJIBAKE_MARKERS = re.compile("Ã[\u0080-¿]|â€|Â[ -¿]")

HTML_TABLE = re.compile(r"<table\b.*?</table>", re.S | re.I)

HTML_TAG = re.compile(
    r"</?(?:br|p|div|span|sup|sub|b|i|u|strong|em)\b[^>]*>",
    re.I
)


# ---------------------------------------------------------------------
# 1. Réparation des problèmes d'encodage
# ---------------------------------------------------------------------

def fix_mojibake(t: str) -> tuple[str, bool]:
    """Répare un texte UTF-8 mal décodé en Latin-1/CP1252."""

    if not MOJIBAKE_MARKERS.search(t):
        return t, False

    try:
        fixed = t.encode("cp1252", errors="strict").decode(
            "utf-8", errors="strict"
        )
    except (UnicodeEncodeError, UnicodeDecodeError):
        return t, False

    return (
        (fixed, True)
        if len(MOJIBAKE_MARKERS.findall(fixed))
        < len(MOJIBAKE_MARKERS.findall(t))
        else (t, False)
    )


# ---------------------------------------------------------------------
# 2. Normalisation des clés textuelles
# ---------------------------------------------------------------------

def norm_key(line: str) -> str:
    return re.sub(r"\s+", " ", line).strip().casefold()


# ---------------------------------------------------------------------
# 3. Détection des lignes répétitives (boilerplate)
# ---------------------------------------------------------------------

def edge_keys(text: str) -> set[str]:
    ks = [
        norm_key(l)
        for l in (text or "").splitlines()
        if norm_key(l)
    ]

    return {
        k for k in ks[:2] + ks[-2:]
        if len(k) <= 60 and not k.isdigit()
    }


BOILERPLATE, BOILERPLATE_FIRST = {}, {}

for doc_id in DOCS:

    units = [
        r for r in RECORDS
        if r["document_id"] == doc_id
        and r["extraction_method"] == "native"
        and r["element_subtype"] in ("page_text", "slide_text")
    ]

    if len(units) < 6:
        continue

    cnt = Counter(
        k for r in units
        for k in edge_keys(r["original_text"])
    )

    BOILERPLATE[doc_id] = {
        k for k, n in cnt.items()
        if n >= max(3, 0.7 * len(units))
    }

    BOILERPLATE_FIRST[doc_id] = {
        k: next(
            r["segment_id"]
            for r in units
            if k in edge_keys(r["original_text"])
        )
        for k in BOILERPLATE[doc_id]
    }


# ---------------------------------------------------------------------
# 4. Nettoyage général des textes
# ---------------------------------------------------------------------

def general_clean(
    text: str,
    rec: dict
) -> tuple[str, list[str], list[str]]:

    """Retourne (texte nettoyé, opérations appliquées, lignes retirées)."""

    ops, removed = [], []

    t = unicodedata.normalize("NFC", text or "")

    # Réparation de l'encodage
    t, fixed = fix_mojibake(t)

    if fixed:
        ops.append("encodage_réparé")

    # Correction des retours à la ligne
    t = t.replace("\r\n", "\n").replace("\r", "\n")

    # Normalisation des ligatures et espaces
    for k, v in {**LIGATURES, **SPACES}.items():

        if k in t:
            t = t.replace(k, v)
            ops.append("ligatures_espaces")

    # Suppression des caractères invisibles et de contrôle
    t2 = CONTROL.sub(
        "",
        ZERO_WIDTH.sub("", t.replace("­", ""))
    )

    if t2 != t:
        ops.append("caractères_invisibles")
        t = t2

    # Remplacement des caractères privés (Wingdings/Symbol)
    if PUA.search(t):
        t = PUA.sub("•", t)
        ops.append("puces_wingdings")

    # Traitement spécifique OCR
    if rec["extraction_method"] == "ocr":

        t = html.unescape(t)

        n_tab = len(HTML_TABLE.findall(t))

        if n_tab:

            removed += [
                re.sub(r"<[^>]+>", " ", m)
                for m in HTML_TABLE.findall(t)
            ]

            ocr_tables = [
                tid for tid in rec["table_ids"]
                if "_tbl_ocr_" in tid
            ]

            it = iter(ocr_tables)

            t = HTML_TABLE.sub(
                lambda m: f"\n[[TABLE:{next(it, 'non_identifié')}]]\n",
                t
            )

            ops.append("tableaux_html_remplacés_par_référence")

        t2 = HTML_TAG.sub(" ", t)

        if t2 != t:
            ops.append("balises_html")
            t = t2

    # Reconstitution des mots coupés en fin de ligne
    t2 = HYPHEN_BREAK.sub("", t)

    if t2 != t:
        ops.append("césures_recollées")
        t = t2

    # Traitement ligne par ligne
    lines = t.split("\n")
    out, prev = [], None

    bp = (
        BOILERPLATE.get(rec["document_id"], set())
        if rec.get("element_subtype") in ("page_text", "slide_text")
        else set()
    )

    keep_first = BOILERPLATE_FIRST.get(rec["document_id"], {})

    nonempty = [
        i for i, l in enumerate(lines)
        if l.strip()
    ]

    edges = set(nonempty[:2] + nonempty[-2:])

    loc = rec.get("page_number") or rec.get("slide_number")

    for i, line in enumerate(lines):

        line = re.sub(r" {2,}", " ", line).strip()

        # Uniformisation des puces
        line = BULLET_LINE.sub("• ", line)

        k = norm_key(line)

        # Suppression des en-têtes/pieds de page répétés
        if (
            k
            and k in bp
            and i in edges
            and keep_first.get(k) != rec.get("segment_id")
        ):
            removed.append(line)
            continue

        # Suppression des répétitions OCR consécutives
        if (
            k
            and prev is not None
            and k == prev
            and rec["extraction_method"] == "ocr"
        ):
            removed.append(line)
            continue

        out.append(line)

        if k:
            prev = k

    # Suppression des lignes vides finales
    while out and not out[-1]:
        out.pop()

    # Suppression du numéro de page final
    if loc and out and out[-1].strip() == str(loc):
        removed.append(out.pop())

    if removed:
        ops.append("lignes_retirées")

    # Réduction des lignes vides excessives
    t = re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip()

    return t, sorted(set(ops)), removed


# ---------------------------------------------------------------------
# 5. Vérification de la conservation des accents
# ---------------------------------------------------------------------

ACCENTED = re.compile("[À-ÖØ-öø-ÿŒœ]")


def accents_conserved(rec: dict) -> bool:

    """Vérifie que les accents sont conservés ou tracés."""

    ref = unicodedata.normalize(
        "NFC",
        rec["original_text"]
    ).translate(str.maketrans(LIGATURES))

    kept = (
        len(ACCENTED.findall(rec["cleaned_text"]))
        + len(ACCENTED.findall(" ".join(rec["removed_lines"])))
    )

    return kept >= len(
        ACCENTED.findall(html.unescape(ref))
    )


# ---------------------------------------------------------------------
# 6. Comptage des caractères alphanumériques
# ---------------------------------------------------------------------

def alnum_count(t: str) -> int:
    return sum(ch.isalnum() for ch in t)


# ---------------------------------------------------------------------
# 7. Application du nettoyage à tous les segments
# ---------------------------------------------------------------------

for r in RECORDS:

    (
        r["cleaned_text"],
        r["cleaning_operations"],
        r["removed_lines"]
    ) = general_clean(r["original_text"], r)

    if r["exclusion_reason"] is None:

        if alnum_count(r["cleaned_text"]) < 2:
            r["exclusion_reason"] = "vide_après_nettoyage"

        elif (
            r["extraction_method"] == "ocr"
            and alnum_count(r["cleaned_text"]) < 10
        ):
            r["exclusion_reason"] = "ocr_trop_court (bruit probable)"


# ---------------------------------------------------------------------
# 8. Détection des doublons exacts
# ---------------------------------------------------------------------

first_seen = {}

for r in RECORDS:

    key = (
        hashlib.sha1(
            norm_key(r["cleaned_text"]).encode("utf-8")
        ).hexdigest()
        if r["cleaned_text"]
        else None
    )

    r["text_hash"] = key
    r["duplicate_of"] = None

    if not key or r["exclusion_reason"]:
        continue

    if key in first_seen:

        r["duplicate_of"] = first_seen[key]["segment_id"]

        if (
            first_seen[key]["document_id"]
            == r["document_id"]
        ):
            r["exclusion_reason"] = "doublon_exact_dans_le_document"

    else:
        first_seen[key] = r


# ---------------------------------------------------------------------
# 9. Résultats et statistiques
# ---------------------------------------------------------------------

cl = pd.DataFrame(RECORDS)

print("Opérations de nettoyage appliquées (nombre de segments) :")

display(
    pd.Series(
        Counter(
            op
            for ops in cl.cleaning_operations
            for op in ops
        )
    ).sort_values(ascending=False).to_frame("segments")
)

print(
    "Lignes boilerplate détectées par document :",
    {
        d: sorted(v)[:3]
        for d, v in BOILERPLATE.items()
        if v
    }
)

display(
    cl.exclusion_reason
    .fillna("retenu")
    .value_counts()
    .to_frame("segments")
)

print(
    "Doublons exacts entre documents (conservés, signalés) :",
    int(
        (
            cl.duplicate_of.notna()
            & cl.exclusion_reason.isna()
        ).sum()
    )
)


# ---------------------------------------------------------------------
# 10. Exemple avant / après nettoyage
# ---------------------------------------------------------------------

ex = max(
    (
        r for r in RECORDS
        if r["removed_lines"]
        and r["exclusion_reason"] is None
    ),
    key=lambda r: len(r["removed_lines"]),
    default=None
)

if ex:

    print(
        f"\nExemple {ex['segment_id']} — lignes retirées :",
        ex["removed_lines"][:5]
    )

    print(
        "--- original ---\n"
        + ex["original_text"][:400]
        + "\n--- nettoyé ---\n"
        + ex["cleaned_text"][:400]
    )


# ---------------------------------------------------------------------
# 11. Contrôle de conservation des accents
# ---------------------------------------------------------------------

accent_checks = [
    accents_conserved(r)
    for r in RECORDS
]

print("\nContrôle de conservation des accents :")
print(f"Segments conformes : {sum(accent_checks)}/{len(accent_checks)}")

print("\nM2 — Nettoyage général terminé.")
