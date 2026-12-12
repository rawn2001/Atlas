"""M8 — Ingénierie du contexte et raisonnement sur le graphe.

Étapes : sélection des preuves (ordre du reranking) → contrôle qualité (M5) → déduplication → diversité documentaire
(plafond par document, au moins un passage par cible de comparaison) → expansion par le graphe DANS le périmètre →
faits du graphe → points communs / divergences / contradictions candidates → assemblage sous budget de tokens avec
provenance complète (document, chunk, page/diapositive, section) et clés de citation [S1], [S2]…
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import asdict, dataclass, field

from core.text import approx_tokens, content_terms, fold, split_sentences
from processing.chunk_store import ChunkStore, Scope
from reranking.quality import quality_filter


@dataclass
class Evidence:
    key: str
    chunk_id: str
    document_id: str
    document_name: str
    page_number: int | None
    slide_number: int | None
    section: str | None
    location: str
    text: str
    score: float
    origin: str                     # retrieval | neighbor | graph_expansion
    extraction_method: str | None
    language: str | None
    target: str | None = None       # objet de comparaison auquel la preuve se rattache

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Context:
    question: str
    scope: dict
    sub_questions: list[str]
    evidence: list[Evidence]
    graph_facts: list[str]
    commonalities: list[str] = field(default_factory=list)
    divergences: dict = field(default_factory=dict)
    contradictions: list[dict] = field(default_factory=list)
    token_count: int = 0
    token_budget: int = 0
    dropped: dict = field(default_factory=dict)
    compressed: list[str] = field(default_factory=list)

    def evidence_map(self) -> dict[str, Evidence]:
        return {e.key: e for e in self.evidence}

    def render(self) -> str:
        """Texte du contexte fourni au LLM (sources numérotées + faits du graphe)."""
        lines = [f"QUESTION : {self.question}", f"PÉRIMÈTRE : {self.scope.get('mode')} {self.scope.get('document_ids') or ''}".strip()]
        if len(self.sub_questions) > 1:
            lines.append("SOUS-QUESTIONS : " + " | ".join(self.sub_questions))
        lines.append("SOURCES :")
        for e in self.evidence:
            lines.append(f"[{e.key}] {e.document_name} — {e.location} — section « {e.section or '—'} » (chunk {e.chunk_id})\n{e.text}")
        if self.graph_facts:
            lines.append("RELATIONS DU GRAPHE (indicatives, ne remplacent pas les sources) :")
            lines += [f"- {f}" for f in self.graph_facts]
        return "\n\n".join(lines)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["rendered_tokens"] = approx_tokens(self.render())
        return d


_NUM = re.compile(r"\b\d+(?:[.,]\d+)?\b")


def find_contradictions(evidence: list[Evidence], concepts: list[str]) -> list[dict]:
    """Contradictions CANDIDATES (à vérifier) : même concept, documents différents, phrases avec négation opposée
    ou valeurs numériques différentes associées au concept. Jamais présentées comme certaines."""
    out = []
    by_doc: dict[str, list[str]] = defaultdict(list)
    for e in evidence:
        by_doc[e.document_id] += split_sentences(e.text)
    neg = re.compile(r"\b(not|no|never|ne|n'|pas|jamais|aucun)\b", re.I)
    for k in concepts:
        kf = fold(k)
        claims = {d: [s for s in ss if kf in fold(s)] for d, ss in by_doc.items()}
        docs = [d for d, s in claims.items() if s]
        for i in range(len(docs)):
            for j in range(i + 1, len(docs)):
                for sa in claims[docs[i]][:4]:
                    for sb in claims[docs[j]][:4]:
                        na, nb = set(_NUM.findall(sa)), set(_NUM.findall(sb))
                        num_conflict = na and nb and not (na & nb) and len(set(content_terms(sa)) & set(content_terms(sb))) >= 3
                        neg_conflict = bool(neg.search(sa)) != bool(neg.search(sb)) and len(set(content_terms(sa)) & set(content_terms(sb))) >= 4
                        if num_conflict or neg_conflict:
                            out.append({"concept": k, "documents": [docs[i], docs[j]], "a": sa[:220], "b": sb[:220],
                                        "type": "numérique" if num_conflict else "négation", "status": "candidate_a_verifier"})
    return out[:5]


class ContextBuilder:
    def __init__(self, store: ChunkStore, kg=None, token_budget: int = 2500, max_evidence: int = 8, max_per_document: int = 4,
                 graph_facts: int = 10) -> None:
        self.store, self.kg = store, kg
        self.token_budget, self.max_evidence, self.max_per_document, self.n_facts = token_budget, max_evidence, max_per_document, graph_facts

    def _ev(self, cid: str, score: float, origin: str, target: str | None = None) -> Evidence:
        c = self.store.chunks[cid]
        doc = self.store.documents.get(c["document_id"], {})
        return Evidence("", cid, c["document_id"], doc.get("file_name") or c.get("source_file"), c.get("page_number"),
                        c.get("slide_number"), c.get("section_title"), self.store.location(c), c["chunk_text"], round(float(score), 6),
                        origin, c.get("extraction_method"), c.get("detected_language"), target)

    @staticmethod
    def _compress(text: str, question: str, max_tokens: int) -> str:
        """Compression contrôlée : on garde les phrases les plus liées à la question, dans l'ordre d'origine."""
        sents = split_sentences(text, 5) or [text]
        q = set(content_terms(question))
        ranked = sorted(range(len(sents)), key=lambda i: -len(q & set(content_terms(sents[i]))))
        keep, used = set(), 0
        for i in ranked:
            t = approx_tokens(sents[i])
            if used + t > max_tokens and keep:
                continue
            keep.add(i)
            used += t
        return " … ".join(sents[i] for i in sorted(keep))

    def build(self, question: str, scope: Scope, ranked: list[tuple[str, float, str]], sub_questions: list[str] | None = None,
              targets: dict[str, list[tuple[str, float]]] | None = None, use_graph: bool = True) -> Context:
        """ranked = [(chunk_id, score, origine)] déjà triés ; targets = {cible: [(chunk_id, score)]} (comparaisons)."""
        allowed_docs = set(scope.document_ids) if scope.document_ids is not None else None
        dropped: dict[str, str] = {}
        candidates: list[Evidence] = []
        for t, items in (targets or {}).items():     # au moins une preuve par cible de comparaison
            for cid, s in items[:2]:
                candidates.append(self._ev(cid, s, "retrieval", t))
        candidates += [self._ev(c, s, o) for c, s, o in ranked]
        # périmètre (défense en profondeur), qualité, doublons
        in_scope = []
        for e in candidates:
            if not scope.allows(self.store.chunks[e.chunk_id]):
                dropped[e.chunk_id] = "hors périmètre"
            elif e.chunk_id not in {x.chunk_id for x in in_scope}:
                in_scope.append(e)
        qrep = quality_filter([(e.chunk_id, e.text) for e in in_scope])
        dropped.update(qrep.rejected)
        kept_ids = set(qrep.kept)
        pool = [e for e in in_scope if e.chunk_id in kept_ids]
        # expansion par le graphe (strictement dans le périmètre)
        concepts: list[str] = []
        if use_graph and self.kg is not None:
            concepts = self.kg.find_concepts(question, allowed_docs)[:6]
            have = {e.chunk_id for e in pool}
            for x in self.kg.expand_chunks([e.chunk_id for e in pool[:3]], allowed_docs, max_new=2):
                if x["chunk_id"] not in have and scope.allows(self.store.chunks[x["chunk_id"]]):
                    pool.append(self._ev(x["chunk_id"], 0.0, "graph_expansion"))
        # diversité : plafond par document
        per_doc: dict[str, int] = defaultdict(int)
        selected: list[Evidence] = []
        for e in pool:
            if per_doc[e.document_id] >= self.max_per_document and not e.target:
                dropped.setdefault(e.chunk_id, "plafond par document")
                continue
            if len(selected) >= self.max_evidence:
                dropped.setdefault(e.chunk_id, "nombre maximal de preuves")
                continue
            per_doc[e.document_id] += 1
            selected.append(e)
        # budget de tokens (compression des preuves les moins prioritaires, puis abandon)
        facts = self.kg.facts_for_concepts(concepts, allowed_docs, self.n_facts) if (use_graph and self.kg is not None) else []
        overhead = approx_tokens(question) + sum(approx_tokens(f) for f in facts) + 40
        budget_left = self.token_budget - overhead
        final, compressed = [], []
        for e in selected:
            t = approx_tokens(e.text) + 25
            if t > budget_left:
                if budget_left > 120:
                    e.text = self._compress(e.text, question, budget_left - 25)
                    compressed.append(e.chunk_id)
                    t = approx_tokens(e.text) + 25
                else:
                    dropped[e.chunk_id] = "budget de tokens"
                    continue
            budget_left -= t
            final.append(e)
        for i, e in enumerate(final, 1):
            e.key = f"S{i}"
        # points communs / divergences entre documents (par concepts mentionnés)
        commonalities, divergences = [], {}
        if self.kg is not None and len({e.document_id for e in final}) > 1:
            doc_concepts: dict[str, set] = defaultdict(set)
            for e in final:
                node = f"chunk:{e.chunk_id}"
                if node in self.kg.g:
                    doc_concepts[e.document_id] |= {self.kg.g.nodes[k].get("name") for k in self.kg.g.successors(node)
                                                    if self.kg.g.nodes[k]["label"] in ("Concept", "Entity")}
            sets = list(doc_concepts.values())
            common = set.intersection(*sets) if sets else set()
            commonalities = sorted(common)[:15]
            divergences = {d: sorted(s - common)[:10] for d, s in doc_concepts.items()}
        ctx = Context(question, scope.to_dict(), sub_questions or [question], final, facts, commonalities, divergences,
                      find_contradictions(final, [self.kg.g.nodes[k].get("name") for k in concepts] if self.kg is not None else []),
                      0, self.token_budget, dropped, compressed)
        ctx.token_count = approx_tokens(ctx.render())
        return ctx
