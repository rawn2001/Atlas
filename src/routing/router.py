"""M7 — Routage documentaire et plan de requête.

Modes : GLOBAL (tous les documents) · DOCUMENT (un `document_id`, filtrage strict partout) · SELECTED_DOCUMENTS ·
NOTEBOOK (documents d'un notebook) · NEW_DOCUMENT (ingestion M1→M2→M3→M4→M6 puis question sur ce document).
Le périmètre (Scope) est calculé UNE fois ici et transmis à tous les composants : retrieval, graphe, agents.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from core.text import fold, match_key
from processing.chunk_store import ChunkStore, Scope

from .query_understanding import QueryAnalysis, analyze

MODES = ("GLOBAL", "DOCUMENT", "SELECTED_DOCUMENTS", "NOTEBOOK", "NEW_DOCUMENT")

TOOLS_BY_INTENT = {
    "fact": ["hybrid_retrieval", "rerank", "verify"], "definition": ["hybrid_retrieval", "rerank", "graph_concepts", "verify"],
    "explanation": ["hybrid_retrieval", "rerank", "graph_expand", "teacher", "verify"],
    "summary": ["document_chunks", "summarizer", "verify"],
    "comparison": ["decompose", "hybrid_retrieval_per_target", "rerank", "graph_shared_concepts", "reasoning", "verify"],
    "multi_document": ["hybrid_retrieval", "diversify", "graph_documents", "reasoning", "verify"],
    "relationship": ["graph_path", "graph_neighbors", "hybrid_retrieval", "reasoning", "verify"],
    "analytical": ["hybrid_retrieval", "rerank", "graph_expand", "reasoning", "verify"],
    "quiz": ["document_chunks", "quiz_generator"], "flashcards": ["document_chunks", "flashcard_generator"],
    "study_guide": ["document_chunks", "study_guide_generator"], "out_of_corpus": ["refuse"],
}


@dataclass
class QueryPlan:
    question: str
    resolved_question: str
    language: str
    intent: str
    intents: list[str]
    scope: dict
    document_ids: list[str] | None
    sub_questions: list[str]
    tools: list[str]
    retrieval_strategy: str
    graph_strategy: str
    top_k: int
    key_terms: list[str] = field(default_factory=list)
    comparison_targets: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


class QueryRouter:
    def __init__(self, store: ChunkStore, default_top_k: int = 8) -> None:
        self.store, self.default_top_k = store, default_top_k

    def resolve_scope(self, mode: str = "GLOBAL", document_ids: list[str] | None = None, notebook_id: str | None = None) -> Scope:
        mode = (mode or "GLOBAL").upper()
        if mode not in MODES:
            raise ValueError(f"mode inconnu : {mode} (attendus : {MODES})")
        active = set(self.store.active_documents())
        if mode == "GLOBAL":
            return Scope.of("GLOBAL")
        if mode in ("DOCUMENT", "NEW_DOCUMENT"):
            if not document_ids or len(document_ids) != 1:
                raise ValueError(f"le mode {mode} exige exactement un document_id")
            if document_ids[0] not in active:
                raise KeyError(f"document inconnu ou supprimé : {document_ids[0]}")
            return Scope.of(mode, document_ids)
        if mode == "SELECTED_DOCUMENTS":
            unknown = [d for d in document_ids or [] if d not in active]
            if not document_ids or unknown:
                raise ValueError(f"documents invalides : {unknown or 'liste vide'}")
            return Scope.of(mode, document_ids)
        if not notebook_id:
            raise ValueError("le mode NOTEBOOK exige un notebook_id")
        return Scope.of("NOTEBOOK", self.store.notebook_documents(notebook_id), notebook_id=notebook_id)

    def mentioned_documents(self, question: str, candidates: set[str] | None = None) -> list[str]:
        """Documents explicitement nommés dans la question (titre ou nom de fichier)."""
        qk = match_key(question)
        out = []
        for d in candidates or set(self.store.active_documents()):
            m = self.store.documents[d]
            for name in {m.get("title"), (m.get("file_name") or "").rsplit(".", 1)[0]}:
                if name and len(name) > 6 and match_key(name) in qk:
                    out.append(d)
                    break
        return sorted(out)

    def plan(self, question: str, mode: str = "GLOBAL", document_ids: list[str] | None = None, notebook_id: str | None = None,
             analysis: QueryAnalysis | None = None, resolved_question: str | None = None, top_k: int | None = None) -> QueryPlan:
        a = analysis or analyze(resolved_question or question)
        scope = self.resolve_scope(mode, document_ids, notebook_id)
        notes = []
        if scope.mode == "GLOBAL":
            named = self.mentioned_documents(a.question)
            if named:
                notes.append(f"documents cités dans la question (priorisés, périmètre inchangé) : {named}")
        if a.intent in ("summary", "quiz", "flashcards", "study_guide") and scope.document_ids is None:
            notes.append("génération sur l'ensemble du corpus (aucun document sélectionné)")
        retrieval = {"comparison": "hybrid_per_target", "summary": "document_chunks", "quiz": "document_chunks",
                     "flashcards": "document_chunks", "study_guide": "document_chunks"}.get(a.intent, "hybrid_neighbors")
        graph = {"relationship": "path_and_neighbors", "comparison": "shared_concepts", "multi_document": "documents_for_concepts",
                 "explanation": "controlled_expansion", "analytical": "controlled_expansion", "definition": "concept_facts"
                 }.get(a.intent, "concept_facts")
        k = top_k or (12 if a.intent in ("comparison", "multi_document", "relationship") else self.default_top_k)
        return QueryPlan(question, a.question, a.language, a.intent, a.intents, scope.to_dict(),
                         sorted(scope.document_ids) if scope.document_ids is not None else None, a.sub_questions,
                         TOOLS_BY_INTENT.get(a.intent, TOOLS_BY_INTENT["fact"]), retrieval, graph, k, a.key_terms,
                         a.comparison_targets, notes)

    @staticmethod
    def scope_from_plan(plan: QueryPlan) -> Scope:
        s = plan.scope
        return Scope.of(s["mode"], s["document_ids"], s.get("languages"), s.get("content_types"), s.get("notebook_id"))


def is_ambiguous(question: str) -> bool:
    """Question trop courte ou purement anaphorique sans contexte → à résoudre via la mémoire (M12)."""
    from core.text import content_terms
    return len(content_terms(question)) <= 1 or fold(question).strip(" ?") in {"et alors", "pourquoi", "why", "how", "comment", "et ensuite"}
