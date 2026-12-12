"""M7 — Compréhension de la question : prétraitement, langue, termes clés, intention, décomposition, plan.

Classification d'intention par règles FR/EN explicites (déterministe, testable, mesurée en M15). Un LLM peut
être branché plus tard, mais n'est pas requis.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import asdict, dataclass, field

from core.text import content_terms, detect_language, fold

INTENTS = ("fact", "definition", "explanation", "summary", "comparison", "multi_document", "relationship",
           "analytical", "quiz", "flashcards", "study_guide", "out_of_corpus")

_P = lambda *ps: [re.compile(p, re.I) for p in ps]  # noqa: E731
RULES: list[tuple[str, list[re.Pattern]]] = [
    ("quiz", _P(r"\b(quiz|qcm|vrai ?/ ?faux|true ?/ ?false|questions? de r[ée]vision)\b")),
    ("flashcards", _P(r"\bflash ?cards?\b", r"\bcartes? (de r[ée]vision|m[ée]moire)\b")),
    ("study_guide", _P(r"\b(study guide|guide d'(é|e)tude|guide de r[ée]vision|fiche de r[ée]vision)\b")),
    ("summary", _P(r"\b(r[ée]sum[ée]|r[ée]sume|summari[sz]e|summary|synth[èe]se de|overview of|vue d'ensemble)\b")),
    ("relationship", _P(r"\b(relation|lien|li[ée]s?|rapport entre|connect\w*|related|relationship|link between|d[ée]pend de)\b")),
    ("comparison", _P(r"\b(compar\w*|diff[ée]ren\w*|versus|vs\.?|distinguer|contrast|plut[ôo]t que|avantages? et inconv[ée]nients? de .+ et)\b",
                      r"\bentre .+ et .+\?", r"\bbetween .+ and .+\?")),
    ("multi_document", _P(r"\b(tous mes (cours|documents)|across (all )?(my )?(courses|documents)|dans (tous|plusieurs) (les|mes) documents|which documents|quels documents|quels cours)\b")),
    ("analytical", _P(r"\b(pourquoi|why|analy[sz]\w*|[ée]valu\w*|impact|cons[ée]quences?|justif\w*|avantages?|inconv[ée]nients?|advantages?|disadvantages?|limitations?|limites?)\b")),
    ("definition", _P(r"(?:qu['’]est[- ]ce qu|c['’]est quoi|\bd[ée]fini|\bque signifie|\bsignification|\bwhat (?:is|are) (?:a |an |the )?[\w\-]+(?: [\w\-]+){0,5}\s*\?$|\bwhat does .+ mean|\bmeaning of|\b(?:is|est|sont|are) (?:it )?d[ée]fini)")),
    ("explanation", _P(r"\b(explique\w*|explain\w*|comment|how (does|do|is|are|can)|describe|d[ée]cri\w*|fonctionne\w*)\b")),
]
FOLLOW_UP = re.compile(r"^\s*(et|and|aussi|also|puis|ensuite)\b|\b(il|elle|ils|elles|le|la|les|lui|leur|ses|son|sa|ce|cette|celui|celle|it|its|they|them|their|this|that|these|those)\b(?!\s*-)", re.I)
PRONOUN_ONLY = re.compile(r"\b(ses|son|sa|leurs?|its|their|it|them|celui-ci|celle-ci|ce dernier|cette derni[eè]re|-le|-la|-les)\b", re.I)


def preprocess(q: str) -> str:
    q = unicodedata.normalize("NFC", q or "").replace(" ", " ")
    q = re.sub(r"[​-‏﻿]", "", q)
    return re.sub(r"\s+", " ", q).strip()


def classify_intent(q: str) -> tuple[str, list[str]]:
    """Retourne (intention principale, toutes les intentions détectées)."""
    hits = [name for name, pats in RULES if any(p.search(q) for p in pats)]
    if not hits:
        return ("fact", [])
    return hits[0], hits


_SPLIT_CMP = re.compile(r"\b(?:compar\w*|diff[ée]rences? entre|difference between|between|entre)\s+(?:les |la |le |l'|the )?(.+?)\s+(?:et|and|avec|with|vs\.?|versus|à|to)\s+(?:les |la |le |l'|the )?(.+?)(?:\s+(?:selon|according|dans|in|d'après)\b.*)?\s*[?.!]?$", re.I)


def comparison_targets(q: str) -> list[str]:
    m = _SPLIT_CMP.search(q)
    if not m:
        return []
    a, b = (re.sub(r"^(les avantages de|the advantages of|avantages de)\s+", "", x.strip(" ?.,;"), flags=re.I) for x in m.groups())
    return [a, b] if a and b and fold(a) != fold(b) else []


def decompose(q: str, intent: str, lang: str) -> list[str]:
    """Sous-questions nécessaires (comparaison → une question par objet + synthèse)."""
    if intent == "comparison":
        t = comparison_targets(q)
        if len(t) == 2:
            asp = "avantages" if re.search(r"avantage|advantage", q, re.I) else None
            if lang == "fr":
                subs = [f"{'Quels sont les avantages de' if asp else 'Qu’est-ce que'} {x} ?" for x in t]
                subs.append(f"Quelles sont les différences entre {t[0]} et {t[1]} ?")
            else:
                subs = [f"{'What are the advantages of' if asp else 'What is'} {x}?" for x in t]
                subs.append(f"What are the differences between {t[0]} and {t[1]}?")
            return subs
    parts = [p.strip() for p in re.split(r"\?\s+|\s+(?:puis|ensuite|and then|et aussi)\s+", q) if len(p.strip()) > 8]
    return [p if p.endswith("?") else p + " ?" for p in parts] if len(parts) > 1 else [q]


@dataclass
class QueryAnalysis:
    question: str
    language: str
    intent: str
    intents: list[str]
    key_terms: list[str]
    sub_questions: list[str]
    comparison_targets: list[str] = field(default_factory=list)
    is_follow_up_candidate: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


def analyze(question: str) -> QueryAnalysis:
    q = preprocess(question)
    if not q:
        raise ValueError("question vide")
    lang = detect_language(q)
    intent, intents = classify_intent(q)
    return QueryAnalysis(q, lang, intent, intents, content_terms(q)[:12], decompose(q, intent, lang),
                         comparison_targets(q) if intent in ("comparison", "relationship") else [],
                         bool(PRONOUN_ONLY.search(q)) or len(content_terms(q)) <= 1)
