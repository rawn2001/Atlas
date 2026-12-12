"""M6 — Extraction de concepts et d'entités (méthode déterministe, mesurable, sans LLM).

1. Paires sigle ↔ forme développée : « Infrastructure as a Service (IaaS) », « PAT (Port Address Translation) »,
   « OSPF: Open Shortest Path First ». Une paire n'est retenue que si les initiales du développé couvrent le sigle
   (contrôle vérifiable, mesuré par `acronym_pairs_validity`).
2. Termes candidats : n-grammes de 1 à 4 mots sans mot vide aux bornes, apparaissant dans ≥ `min_df` chunks ou dans
   un titre de section, classés par TF-IDF documentaire ; ≤ `max_concepts_per_doc` par document.
3. Entités : sigles et noms techniques (≥ 2 majuscules ou CamelCase : IaaS, OSPF, BERT, FreeNAS, CloudFormation),
   typés par règles (ACRONYM, TECH) ; NER multilingue spaCy (xx_ent_wiki_sm) en option si le modèle est installé.
4. Normalisation : casse, accents, pluriels, tirets ; variantes lexicales et sigles fusionnés dans un même nœud
   (alias). Le nom affiché est la variante la plus fréquente.
Les relations sémantiques RELATED_TO ne sont créées que par des patrons explicites, jamais par co-occurrence.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from core.text import STOPWORDS, fold, light_stem

_WORD = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ][A-Za-zÀ-ÖØ-öø-ÿ0-9+#'’\-]*")
_ACR_AFTER = re.compile(r"((?:[A-Z][\w\-]*|of|as|a|the|de|des|du|d’|d'|à|et|and|to)(?:[\s\-]+(?:[A-Z][\w\-]*|[a-z][\w\-]*)){1,7})\s*\(\s*([A-Z][A-Za-z0-9\-]{1,9})\s*\)")
_ACR_BEFORE = re.compile(r"\b([A-Z][A-Z0-9\-]{1,8})\s*(?:\(|:)\s*([A-Z][A-Za-z\-]+(?:[\s\-]+[A-Za-z\-]+){1,7})\s*\)?")
_TECH = re.compile(r"\b(?:[A-Z]{2,}[a-z]*[A-Z0-9]*|[A-Z][a-z]+[A-Z][A-Za-z0-9]+|[a-z]+[A-Z][A-Za-z0-9]+|[A-Z]{2,}-?\d+[A-Za-z0-9]*|[A-Z][A-Za-z]*-\d+)\b")
_DEF_EN = re.compile(r"\b([A-Z][\w\- ]{1,40}?)\s+(?:is|are)\s+(?:a|an|the)\s+(?:form|type|kind|category|variant)\s+of\s+([\w\- ]{3,50}?)[\s.,;]")
_DEF_FR = re.compile(r"\b(?:Le |La |L'|L’|Un |Une )?([A-ZÀ-Ý][\w\- ]{1,40}?)\s+est\s+(?:un|une)\s+(?:type|forme|sorte|catégorie)?\s*(?:de\s+|d['’])?([\w\- ]{3,50}?)[\s.,;]")
_GENERIC = set(fold(w) for w in """example exemple exercice exercise chapter chapitre module figure slide diapositive page section part partie
objectif objectifs objectives introduction conclusion solution remarque remarques note notes definition définition
summary résumé question questions answer réponse cours course lesson plan overview learning outcomes table tableau
key using used use new also deep dive next steps step étape étapes cas case type types""".split())
_STOP_ACRONYMS = {"II", "III", "IV", "VI", "VII", "VIII", "IX", "XI", "XII", "PDF", "OK", "AU", "TP", "TD", "QCM", "NB", "VF"}


def canonical(term: str) -> str:
    toks = [light_stem(t) for t in re.findall(r"[a-z0-9+#]+", fold(term))]
    return " ".join(toks)


def initials_match(acronym: str, expansion: str) -> bool:
    """Les lettres du sigle apparaissent dans l'ordre parmi les initiales des mots du développé (mots vides tolérés)."""
    acr = [c for c in acronym.upper() if c.isalpha()]
    words = [w for w in re.findall(r"[A-Za-zÀ-ÿ]+", expansion)]
    initials = [w[0].upper() for w in words]
    i = 0
    for ini, w in zip(initials, words):
        if i < len(acr) and ini == acr[i]:
            i += 1
        elif i < len(acr) and w[1:].upper().startswith(acr[i]) and len(acr) > len(words):
            i += 1
    return i == len(acr) and len(acr) >= 2


@dataclass
class Concept:
    canonical: str
    kind: str = "Concept"               # Concept | Entity
    entity_type: str | None = None      # ACRONYM | TECH | ORG | PER | LOC
    surface: Counter = field(default_factory=Counter)
    aliases: set = field(default_factory=set)
    chunks: set = field(default_factory=set)
    documents: set = field(default_factory=set)
    methods: set = field(default_factory=set)

    @property
    def name(self) -> str:
        return self.surface.most_common(1)[0][0] if self.surface else self.canonical


@dataclass
class ExtractionResult:
    concepts: dict[str, Concept]
    relations: list[dict]                 # RELATED_TO explicites
    acronym_pairs: list[dict]
    stats: dict


class ConceptExtractor:
    def __init__(self, min_df: int = 2, max_per_doc: int = 60, use_spacy: bool = True) -> None:
        self.min_df, self.max_per_doc = min_df, max_per_doc
        self.nlp = None
        self.ner_status = "désactivé"
        if use_spacy:
            try:
                import spacy
                self.nlp = spacy.load("xx_ent_wiki_sm")
                self.ner_status = "spaCy xx_ent_wiki_sm"
            except Exception as exc:
                self.ner_status = f"indisponible ({type(exc).__name__}) → entités par règles uniquement"

    # ----------------------------------------------------------------- étapes
    def acronym_pairs(self, text: str) -> list[tuple[str, str]]:
        out = []
        for exp, acr in _ACR_AFTER.findall(text):
            exp = re.sub(r"^(?:the|a|an|of|as|de|des|du|le|la|les)\s+", "", exp.strip(), flags=re.I)
            words = exp.split()
            for start in range(len(words) - 1, -1, -1):   # plus COURT développé valide se terminant avant la parenthèse
                cand = " ".join(words[start:])
                if initials_match(acr, cand):
                    out.append((acr, cand))
                    break
        for acr, exp in _ACR_BEFORE.findall(text):
            exp = " ".join(exp.split()[: len(acr) + 3])
            for end in range(len(exp.split()), 1, -1):
                cand = " ".join(exp.split()[:end])
                if initials_match(acr, cand):
                    out.append((acr, cand))
                    break
        return [(a, e) for a, e in out if a not in _STOP_ACRONYMS]

    @staticmethod
    def candidate_terms(text: str, max_n: int = 4) -> list[str]:
        out = []
        for line in re.split(r"[\n|•▪⮚;:,.()\[\]?!]+", text):
            words = _WORD.findall(line)
            for n in range(1, max_n + 1):
                for i in range(len(words) - n + 1):
                    gram = words[i:i + n]
                    f0, fl = fold(gram[0]), fold(gram[-1])
                    if f0 in STOPWORDS or fl in STOPWORDS or f0 in _GENERIC or fl in _GENERIC:
                        continue
                    if n == 1 and (len(gram[0]) < 4 and not gram[0].isupper()):
                        continue
                    if any(len(w) < 2 for w in gram):
                        continue
                    out.append(" ".join(gram))
        return out

    def extract(self, chunks: list[dict]) -> ExtractionResult:
        concepts: dict[str, Concept] = {}
        alias_to_canon: dict[str, str] = {}
        pairs_all: list[dict] = []
        relations: list[dict] = []

        def get(canon: str, kind: str = "Concept", etype: str | None = None) -> Concept:
            canon = alias_to_canon.get(canon, canon)
            if canon not in concepts:
                concepts[canon] = Concept(canon, kind, etype)
            return concepts[canon]

        # (1) sigles ↔ développés : définissent les alias AVANT le comptage
        for c in chunks:
            for acr, exp in self.acronym_pairs(c["chunk_text"]):
                ce, ca = canonical(exp), canonical(acr)
                if not ce or not ca or ce == ca:
                    continue
                pairs_all.append({"acronym": acr, "expansion": exp, "chunk_id": c["chunk_id"], "valid": initials_match(acr, exp)})
                canon = alias_to_canon.get(ce, alias_to_canon.get(ca, ce))
                alias_to_canon[ce] = alias_to_canon[ca] = canon
                k = get(canon)
                k.aliases.update({acr, exp})
                k.methods.add("acronym_pair")
        # (2) termes candidats et entités par chunk
        doc_tf: dict[str, Counter] = defaultdict(Counter)
        term_chunks: dict[str, set] = defaultdict(set)
        term_surface: dict[str, Counter] = defaultdict(Counter)
        title_terms: set[str] = set()
        entity_types: dict[str, str] = {}
        for c in chunks:
            text = c["chunk_text"]
            seen = set()
            for t in self.candidate_terms(text):
                canon = alias_to_canon.get(canonical(t), canonical(t))
                if not canon or canon in seen:
                    continue
                seen.add(canon)
                term_chunks[canon].add(c["chunk_id"])
                doc_tf[c["document_id"]][canon] += 1
                term_surface[canon][t] += 1
            for m in _TECH.findall(text):
                if m in _STOP_ACRONYMS or len(m) < 2 or (m.isupper() and m.isalpha() and len(m) > 6):
                    continue   # mots de titre écrits en capitales (« COMPUTING ») ≠ sigles
                canon = alias_to_canon.get(canonical(m), canonical(m))
                entity_types.setdefault(canon, "ACRONYM" if m.isupper() else "TECH")
                term_chunks[canon].add(c["chunk_id"])
                term_surface[canon][m] += 1
                doc_tf[c["document_id"]][canon] += 1
            if c.get("section_title"):
                title_terms.update(alias_to_canon.get(canonical(t), canonical(t)) for t in self.candidate_terms(c["section_title"], 3))
            if self.nlp is not None:
                for ent in self.nlp(text[:5000]).ents:
                    if ent.label_ in ("ORG", "PER", "LOC") and len(ent.text) > 2:
                        canon = canonical(ent.text)
                        entity_types.setdefault(canon, ent.label_)
                        term_chunks[canon].add(c["chunk_id"])
                        term_surface[canon][ent.text] += 1
        # (3) sélection : df ≥ min_df ou titre ou sigle validé ; puis TF-IDF documentaire, plafonné par document
        n_docs = len(doc_tf) or 1
        doc_freq = Counter(t for tf in doc_tf.values() for t in tf)
        keep: set[str] = set(k for k, v in concepts.items() if "acronym_pair" in v.methods)
        for d, tf in doc_tf.items():
            scored = []
            for t, f in tf.items():
                df_chunks = len(term_chunks[t])
                if df_chunks < self.min_df and t not in title_terms and t not in entity_types:
                    continue
                if len(t) < 3 or t.isdigit():
                    continue
                if doc_freq[t] / n_docs > 0.4 and t not in entity_types:
                    continue   # terme transversal (« Esprit », « cours ») : non discriminant
                scored.append((f * math.log(1 + n_docs / doc_freq[t]) * (1.5 if t in title_terms else 1.0), t))
            keep.update(t for _, t in sorted(scored, reverse=True)[: self.max_per_doc])
        # (4) nœuds finaux
        chunk_doc = {c["chunk_id"]: c["document_id"] for c in chunks}
        for t in keep:
            k = get(t, "Entity" if t in entity_types and "acronym_pair" not in concepts.get(t, Concept(t)).methods else "Concept",
                    entity_types.get(t))
            k.surface.update(term_surface.get(t, {}))
            k.chunks |= term_chunks.get(t, set())
            k.documents |= {chunk_doc[x] for x in k.chunks}
            k.methods.add("entity_rule" if t in entity_types else ("title" if t in title_terms else "tfidf_ngram"))
            if not k.surface:
                k.surface.update({a: 1 for a in k.aliases})
        concepts = {k: v for k, v in concepts.items() if v.chunks}
        # (5) relations explicites
        # (sigle ↔ développé : fusionnés dans UN nœud avec alias ; la preuve est conservée dans acronym_pairs)
        for c in chunks:
            for pat, lang in ((_DEF_EN, "en"), (_DEF_FR, "fr")):
                for x, y in pat.findall(c["chunk_text"]):
                    cx, cy = alias_to_canon.get(canonical(x), canonical(x)), alias_to_canon.get(canonical(y), canonical(y))
                    if cx in concepts and cy in concepts and cx != cy:
                        relations.append({"source": cx, "target": cy, "type": "is_a", "evidence": c["chunk_id"], "confidence": 0.8,
                                          "note": f"patron de définition ({lang})"})
        uniq = {}
        for r in relations:
            uniq.setdefault((r["source"], r["target"], r["type"]), r)
        relations = list(uniq.values())
        valid_pairs = [p for p in pairs_all if p["valid"]]
        stats = {"chunks": len(chunks), "concepts": sum(v.kind == "Concept" for v in concepts.values()),
                 "entities": sum(v.kind == "Entity" for v in concepts.values()), "acronym_pairs_found": len(pairs_all),
                 "acronym_pairs_validity": round(len(valid_pairs) / len(pairs_all), 4) if pairs_all else None,
                 "explicit_relations": len(relations), "ner": self.ner_status}
        return ExtractionResult(concepts, relations, pairs_all, stats)
