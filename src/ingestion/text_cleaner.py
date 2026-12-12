"""Normalisation prudente du texte extrait (FR / EN / AR).

Le texte brut est toujours conservé à côté du texte nettoyé. Les opérations sont
volontairement conservatrices : on ne supprime que des artefacts clairement identifiables.
"""

from __future__ import annotations

import re
import unicodedata

# Ligatures typographiques fréquentes dans les PDF (et seulement elles : NFKC est évité car il
# transformerait aussi « m² » en « m2 » ou « ½ » en « 1⁄2 »)
LIGATURES = {"ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi", "ﬄ": "ffl",
             "ﬅ": "st", "ﬆ": "st"}
SPACES = {" ": " ", " ": " ", " ": " ", " ": " ", " ": " ", "　": " "}
# Puces issues des polices Symbol/Wingdings (zone d'usage privé) → puce standard
PUA_BULLET = re.compile(r"[-]")
ZERO_WIDTH = re.compile(r"[​⁠﻿]")    # ZWJ/ZWNJ conservés (utiles en arabe/persan)
CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
HYPHEN_BREAK = re.compile(r"(?<=[a-zà-öø-ÿ])-\n(?=[a-zà-öø-ÿ])")


def clean_text(text: str | None, keep_paragraphs: bool = True) -> str:
    """Nettoie un texte extrait.

    - normalisation Unicode NFC (accents composés ; l'arabe n'est pas altéré) ;
    - ligatures, espaces insécables, caractères de largeur nulle, caractères de contrôle ;
    - puces « privées » (Wingdings) → « • » ;
    - fins de ligne unifiées, mots coupés par un trait d'union en fin de ligne recollés
      (uniquement entre deux minuscules) ;
    - espaces multiples réduits ; au plus une ligne vide consécutive (frontières de paragraphes).
    Ponctuation, chiffres, symboles et lignes de tableaux markdown (« | ») sont préservés.
    """
    if not text:
        return ""
    t = unicodedata.normalize("NFC", text)
    t = t.replace("\r\n", "\n").replace("\r", "\n").replace("\u2028", "\n").replace("\u2029", "\n\n")
    for k, v in {**LIGATURES, **SPACES}.items():
        t = t.replace(k, v)
    t = t.replace("­", "")              # trait d'union conditionnel
    t = ZERO_WIDTH.sub("", t)
    t = CONTROL.sub("", t)
    t = PUA_BULLET.sub("•", t)
    t = HYPHEN_BREAK.sub("", t)
    t = t.replace("\t", " ")
    lines = [re.sub(r" {2,}", " ", ln).strip() for ln in t.split("\n")]
    t = "\n".join(lines)
    t = re.sub(r"\n{3,}", "\n\n", t) if keep_paragraphs else re.sub(r"\n{2,}", "\n", t)
    return t.strip()


_WORD = re.compile(r"\w+", re.UNICODE)


def word_ngrams(text: str, n: int = 3) -> set[tuple[str, ...]]:
    words = [w.casefold() for w in _WORD.findall(text or "")]
    if len(words) < n:
        return {tuple(words)} if words else set()
    return {tuple(words[i: i + n]) for i in range(len(words) - n + 1)}


def containment(candidate: str, reference: str, n: int = 3) -> float:
    """Part des n-grammes de `candidate` présents dans `reference` (0 → 1).

    Sert à détecter qu'un texte OCR répète un texte déjà extrait nativement.
    """
    c = word_ngrams(candidate, n)
    if not c:
        return 0.0
    r = word_ngrams(reference, n)
    return round(len(c & r) / len(c), 3)


def levenshtein(a: str, b: str) -> int:
    """Distance d'édition (rapidfuzz si disponible, sinon programmation dynamique)."""
    try:
        from rapidfuzz.distance import Levenshtein
        return int(Levenshtein.distance(a, b))
    except ImportError:
        if len(a) < len(b):
            a, b = b, a
        prev = list(range(len(b) + 1))
        for i, ca in enumerate(a, 1):
            cur = [i]
            for j, cb in enumerate(b, 1):
                cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
            prev = cur
        return prev[-1]


def cer(hypothesis: str, reference: str, normalize_ws: bool = True) -> float | None:
    """Character Error Rate = distance(hyp, ref) / len(ref). None si référence vide."""
    if normalize_ws:
        hypothesis = " ".join((hypothesis or "").split())
        reference = " ".join((reference or "").split())
    if not reference:
        return None
    return round(levenshtein(hypothesis, reference) / len(reference), 4)
