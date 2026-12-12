"""Outils texte FR/EN partagés : normalisation, tokenisation BM25, phrases, langue, comptage de tokens."""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

STOPWORDS_FR = set("""
a à au aux avec ce ces cet cette c dans de des du elle elles en est et eux il ils je la le les leur leurs lui ma mais me
même mes moi mon ne nos notre nous on ou où par pas pour qu que qui sa se ses son sur ta te tes toi ton tu un une vos votre
vous y été être avoir ont sont était sera dont cela ça ceci comme plus moins tout tous toute toutes très peut doit fait
faire selon entre sans sous chez si alors donc car ainsi aussi bien quel quelle quels quelles quoi comment pourquoi
quand combien lorsque afin chaque autre autres ci là ici l d s n j m t qu quelle est-ce qu'est-ce mes cours mon cours
""".split())
STOPWORDS_EN = set("""
a an the and or but if then else of to in on at by for with from as is are was were be been being this that these those
it its they them their there here what which who whom whose how why when where do does did done can could should would
may might will shall not no yes so such than too very into about over under between through during before after up down
out off again further once all any both each few more most other some own same only just also my our your his her we you
i me us according explain describe define give list tell
""".split())
STOPWORDS = STOPWORDS_FR | STOPWORDS_EN

# Termes techniques conservés tels quels : c++, c#, tcp/ip, 192.168.1.0, 802.1q, gpt-2, x86_64, a/b
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[+#]{1,2}|(?:[./_\-][a-z0-9]+)+)?")


@lru_cache(maxsize=200_000)
def fold(text: str) -> str:
    """Minuscules + suppression des accents (NFKD) + apostrophes typographiques unifiées."""
    t = unicodedata.normalize("NFKD", text.replace("’", "'").replace("‘", "'"))
    t = "".join(ch for ch in t if not unicodedata.combining(ch))
    return t.casefold()


def normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def match_key(text: str) -> str:
    """Clé de comparaison robuste (accents, casse, espaces, apostrophes)."""
    return normalize_ws(fold(text or ""))


def light_stem(tok: str) -> str:
    """Racinisation très légère et réversible (pluriels FR/EN) ; ne touche pas aux sigles ni aux nombres."""
    if len(tok) > 4 and tok.isalpha():
        if tok.endswith("ies") and len(tok) > 5:
            return tok[:-3] + "y"
        if tok.endswith(("s", "x")) and not tok.endswith(("ss", "us", "is")):
            tok = tok[:-1]
        if len(tok) > 5:                       # flexions FR : utilisée / utilisées / utilise → utilis
            for suf in ("ee", "e"):
                if tok.endswith(suf):
                    return tok[: -len(suf)]
    return tok


def tokenize(text: str, remove_stopwords: bool = True, stem: bool = True) -> list[str]:
    """Tokenisation BM25 : accents repliés, termes techniques conservés, mots vides FR+EN retirés."""
    toks = _TOKEN_RE.findall(fold(text or ""))
    out = []
    for t in toks:
        t = t.strip("._-")
        if not t or (remove_stopwords and t in STOPWORDS):
            continue
        if len(t) == 1 and not t.isdigit():
            continue
        out.append(light_stem(t) if stem else t)
    return out


def content_terms(text: str) -> list[str]:
    """Termes de contenu uniques, dans l'ordre d'apparition."""
    seen, out = set(), []
    for t in tokenize(text):
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out


_SENT_RE = re.compile(r"(?<=[.!?;:])\s+(?=[A-ZÀ-ÖØ-Þ0-9«\"'(•▪⮚-])|\n+|\s+[•▪⮚]\s+|\s+\|\s+")


def split_sentences(text: str, min_chars: int = 15) -> list[str]:
    parts = [normalize_ws(p) for p in _SENT_RE.split(text or "")]
    return [p for p in parts if len(p) >= min_chars]


def approx_tokens(text: str) -> int:
    """Estimation du nombre de tokens sous-mots (≈ 1,3 × mots + ponctuation) pour les budgets de contexte."""
    words = re.findall(r"\w+|[^\w\s]", text or "")
    return int(len(words) * 1.15) + 1


_FR_HINTS = set("le la les des une est que pour dans avec sur qui pas sont du au aux cette quel quelle comment pourquoi "
                "qu'est-ce quels quelles entre selon mes".split())
_EN_HINTS = set("the is are what which how why with for and of to in does do between according my explain".split())


def detect_language(text: str) -> str:
    """Langue d'une question courte : langdetect (graine fixée) avec garde-fous lexicaux FR/EN."""
    words = re.findall(r"[a-zA-ZÀ-ÿ'’-]+", (text or "").lower())
    fr = sum(w in _FR_HINTS for w in words) + sum(1 for c in (text or "") if c in "éèêàùçôîâ")
    en = sum(w in _EN_HINTS for w in words)
    if fr != en and (fr >= 2 or en >= 2):
        return "fr" if fr > en else "en"
    try:
        from langdetect import DetectorFactory, detect
        DetectorFactory.seed = 0
        lang = detect(text)
        return lang if lang in ("fr", "en", "ar") else ("fr" if fr >= en else "en")
    except Exception:
        return "fr" if fr >= en else "en"


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def shingles(text: str, n: int = 5) -> set:
    toks = tokenize(text, remove_stopwords=False, stem=False)
    return {tuple(toks[i:i + n]) for i in range(max(1, len(toks) - n + 1))} if toks else set()
