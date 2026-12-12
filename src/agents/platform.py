"""Façade applicative : assemble M2 → M13 autour d'un corpus persistant (chargement unique des modèles).

- `KnowledgePlatform.open(settings)` : recharge le corpus et les index s'ils existent et sont cohérents, sinon les
  construit (embeddings en cache, FAISS, BM25, graphe) ; synchronise les ajouts/suppressions.
- `ask(...)` : routage (M7) → orchestrateur multi-agents (M9) → réponse citée et vérifiée, avec mémoire (M12).
- `add_document(...)` : mode NEW DOCUMENT (M1 → M2 → M3 → M4 → M6 → Neo4j si configuré), anciens documents conservés.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

from core.config import Settings, load_settings
from core.io import get_logger, read_json, write_json
from core.resources import TIMER
from core.status import REGISTRY
from processing.chunk_store import ChunkStore, Scope

log = get_logger("platform")


@dataclass
class ComponentStatus:
    embedder: dict = field(default_factory=dict)
    reranker: dict = field(default_factory=dict)
    llm: dict = field(default_factory=dict)
    ooc: dict = field(default_factory=dict)
    neo4j: dict = field(default_factory=dict)
    index_actions: list = field(default_factory=list)


class KnowledgePlatform:
    def __init__(self, settings: Settings) -> None:
        self.s = settings
        self.status = ComponentStatus()

    # ================================================================== construction / chargement
    @classmethod
    def open(cls, settings: Settings | None = None, build_graph: bool = True, load_llm_backend: bool = True) -> "KnowledgePlatform":
        from agents.orchestrator import Orchestrator
        from citations.verifier import CitationVerifier
        from context_engineering.context_builder import ContextBuilder
        from embeddings.embedder import load_embedder
        from memory.conversation import ConversationMemory
        from rag.generator import AnswerGenerator
        from rag.llm import ExtractiveBackend, load_llm
        from reranking.ooc import OOCDetector
        from reranking.reranker import load_reranker
        from retrieval.hybrid import HybridRetriever
        from routing.router import QueryRouter

        p = cls(settings or load_settings())
        s = p.s
        with TIMER.measure("load_corpus"):
            p.store = ChunkStore.load_or_init(s)
        ids = p.store.ordered_ids()
        with TIMER.measure("load_embedder"):
            p.embedder, p.status.embedder = load_embedder(s.section("embeddings"), [p.store.text_of(c) for c in ids],
                                                          cache_dir=s.artifact("embeddings", "x").parent)
        p._sync_indexes()
        rcfg = s.section("retrieval")
        p.retriever = HybridRetriever(p.store, p.bm25, p.vindex, p.embedder, rcfg.get("rrf_k", 60), rcfg.get("candidate_k", 50),
                                      rcfg.get("neighbor_top_n", 3), rcfg.get("neighbor_decay", 0.85))
        p.reranker, p.status.reranker = load_reranker(s.section("reranker"), idf=p.bm25.idf)
        p.ooc = OOCDetector.load(s.path(s.get("ooc", "model_file")))
        p.status.ooc = {"calibrated": p.ooc.calibrated, **(p.ooc.info or {})}
        p.kg = None
        if build_graph:
            p._sync_graph()
        p.router = QueryRouter(p.store, rcfg.get("top_k", 10))
        c = s.section("context")
        p.context_builder = ContextBuilder(p.store, p.kg, c.get("token_budget", 2500), c.get("max_evidence", 8),
                                           c.get("max_per_document", 4), c.get("graph_facts", 10))
        llm_cfg = s.section("llm")
        if load_llm_backend:
            p.llm, p.status.llm = load_llm(llm_cfg)
        else:
            p.llm, p.status.llm = ExtractiveBackend(), {"loaded": "extractive-fallback (sans LLM)", "is_fallback": True, "requested": "extractive"}
        p.generator = AnswerGenerator(p.llm, llm_cfg.get("max_new_tokens", 512), llm_cfg.get("temperature", 0.0))
        cc = s.section("citations")
        p.verifier = CitationVerifier(p.store, cc.get("support_threshold", 0.5), cc.get("min_supported_ratio", 0.5),
                                      p.embedder, cc.get("semantic_threshold", 0.72))
        p.memory = ConversationMemory(s.path(s.get("memory", "db_file")), s.get("memory", "max_turns", 20))
        a = s.section("agents")
        p.orchestrator = Orchestrator(p, a.get("node_timeout_s", 120), a.get("use_langgraph", True))
        return p

    def _sync_indexes(self) -> None:
        """Recharge FAISS/BM25 si présents ; ajoute les chunks manquants, retire les chunks supprimés ; sinon construit."""
        from embeddings.faiss_index import VectorIndex
        from embeddings.store import EmbeddingStore
        from retrieval.bm25 import BM25Index
        s, store = self.s, self.store
        faiss_dir, bm25_file = s.artifacts_dir / "indexes" / "faiss", s.artifacts_dir / "indexes" / "bm25.json"
        active = set(store.ordered_ids())
        self.emb_store = EmbeddingStore(s.artifacts_dir / "embeddings", self.embedder.name)
        try:
            vi = VectorIndex.load(faiss_dir)
            if vi.model_name != self.embedder.name or vi.dim != self.embedder.dim:
                raise ValueError(f"modèle de l'index ({vi.model_name}) ≠ modèle chargé ({self.embedder.name})")
            self.status.index_actions.append("faiss: rechargé")
        except Exception as exc:
            vi = VectorIndex(self.embedder.dim)
            vi.model_name = self.embedder.name
            self.status.index_actions.append(f"faiss: reconstruit ({type(exc).__name__})")
        try:
            bm = BM25Index.load(bm25_file)
            self.status.index_actions.append("bm25: rechargé")
        except Exception:
            r = s.section("retrieval")
            bm = BM25Index(r.get("bm25_k1", 1.5), r.get("bm25_b", 0.75))
            self.status.index_actions.append("bm25: reconstruit")
        stale_v = [c for c in vi.chunk_to_id if c not in active]
        stale_b = [c for c in bm.doc_tf if c not in active]
        if stale_v:
            vi.remove(stale_v)
        if stale_b:
            bm.remove(stale_b)
        missing_v = [c for c in store.ordered_ids() if c not in vi.chunk_to_id]
        missing_b = [c for c in store.ordered_ids() if c not in bm.doc_tf]
        if missing_v:
            with TIMER.measure("embedding", n=len(missing_v)):
                ecfg = s.section("embeddings")
                M, st = self.emb_store.embed([store.text_of(c, ecfg.get("text_field", "text_for_embedding")) for c in missing_v],
                                             self.embedder, ecfg.get("batch_size", 16), ecfg.get("checkpoint_every", 64))
            vi.add(missing_v, M)
            self.status.index_actions.append(f"faiss: +{len(missing_v)} vecteurs ({st['from_cache']} depuis le cache)")
        if missing_b:
            with TIMER.measure("bm25_index", n=len(missing_b)):
                bm.add([(c, store.text_of(c, "chunk_text")) for c in missing_b])
            self.status.index_actions.append(f"bm25: +{len(missing_b)} chunks")
        if stale_v or missing_v or "reconstruit" in " ".join(self.status.index_actions):
            vi.save(faiss_dir)
        if stale_b or missing_b:
            bm.save(bm25_file)
        self.vindex, self.bm25 = vi, bm

    def _sync_graph(self, force: bool = False) -> None:
        from knowledge_graph.graph_engine import KnowledgeGraph, graph_fingerprint_inputs
        path = self.s.artifacts_dir / "knowledge_graph" / "knowledge_graph.json"
        fp = graph_fingerprint_inputs(self.store, self.embedder.name)
        fp_file = path.with_suffix(".fingerprint.json")
        if path.exists() and not force and read_json(fp_file) == fp:
            self.kg = KnowledgeGraph.load(path)
            self.status.index_actions.append("graphe: rechargé")
            return
        with TIMER.measure("knowledge_graph_build"):
            self.kg = KnowledgeGraph.build(self.store, self.s.section("knowledge_graph"), self.vindex)
        self.kg.save(path)
        write_json(fp_file, fp)
        self.status.index_actions.append("graphe: (re)construit")
        if hasattr(self, "context_builder"):
            self.context_builder.kg = self.kg

    # ================================================================== outils utilisés par les agents
    def multi_retrieve(self, plan, scope: Scope) -> tuple[list[tuple[str, float, str]], dict]:
        """Recherche par sous-question (fusion RRF) ; recherche par cible pour les comparaisons."""
        from retrieval.hybrid import rrf_fuse
        method = "hybrid_neighbors"
        k = max(plan.top_k, 20)
        targets: dict[str, list] = {}
        rankings: dict[str, list[str]] = {}
        best: dict[str, float] = {}
        with TIMER.measure("retrieval"):
            queries = list(dict.fromkeys([plan.resolved_question] + plan.sub_questions))
            for i, q in enumerate(queries):
                hits = self.retriever.search(q, scope, k, method)
                rankings[f"q{i}"] = [h.chunk_id for h in hits]
                for h in hits:
                    best[h.chunk_id] = max(best.get(h.chunk_id, 0), h.score)
            for t in plan.comparison_targets:
                hits = self.retriever.search(t, scope, 6, "hybrid")
                targets[t] = [(h.chunk_id, h.score) for h in hits]
        fused = rrf_fuse(rankings, self.retriever.rrf_k, {"q0": 1.5})
        ranked = sorted(fused, key=lambda c: -fused[c])
        return [(c, fused[c], "retrieval") for c in ranked], targets

    def rerank_and_check(self, question: str, candidates: list[tuple[str, float, str]], top_k: int,
                         scope: Scope | None = None) -> tuple[list, dict]:
        """Reranking + contrôle « hors périmètre ». Les signaux sont calculés DANS le périmètre : en mode DOCUMENT,
        une question dont la réponse est dans un autre document est traitée comme hors périmètre."""
        from reranking.ooc import extract_features
        pool = candidates[:int(self.s.get("reranker", "pool_size", 30))]
        with TIMER.measure("reranking", n=len(pool)):
            rr = self.reranker.rerank(question, [(c, self.store.text_of(c, "chunk_text")) for c, _, _ in pool])
        apply_fallback = self.s.get("reranker", "apply_fallback_reorder", False)
        if self.reranker.is_fallback and not apply_fallback:
            # repli lexical mesuré comme DÉGRADANT (M15) : l'ordre hybride est conservé, le score sert de signal
            rr_score = dict(rr)
            ranked = [(c, s, "retrieval") for c, s, _ in pool[:top_k]]
            rr = sorted(rr, key=lambda x: -x[1])
        else:
            ranked = [(c, s, "retrieval") for c, s in rr[:top_k]]
        allowed = self.store.allowed_ids(scope) if scope is not None and scope.is_restricted else None
        bm = self.bm25.search(question, 5, allowed=allowed)
        de = self.vindex.search(self.embedder.encode_query(question), 5, allowed_chunk_ids=allowed)
        feats = extract_features(question, self.bm25, [self.store.text_of(c, "chunk_text") for c, _, _ in ranked[:3]],
                                 [s for _, s in bm], [s for _, s in de], [s for _, s in rr[:1]])
        feats["vocab_coverage"] = feats["vocab_coverage"] if allowed is None else self._scoped_vocab_coverage(question, allowed)
        is_ooc, p = self.ooc.is_out_of_corpus(feats)
        return ranked, {"out_of_corpus": bool(is_ooc), "p_in_corpus": round(p, 4), "features": {k: round(v, 4) for k, v in feats.items()},
                        "calibrated": self.ooc.calibrated}

    def _scoped_vocab_coverage(self, question: str, allowed: set[str]) -> float:
        from core.text import tokenize
        terms = set(tokenize(question))
        return sum(bool(self.bm25.postings.get(t, set()) & allowed) for t in terms) / len(terms) if terms else 0.0

    def graph_insights(self, plan, scope: Scope) -> dict:
        if self.kg is None:
            return {}
        allowed = set(scope.document_ids) if scope.document_ids is not None else None
        concepts = self.kg.find_concepts(plan.resolved_question, allowed)[:6]
        out = {"concepts": concepts, "facts": []}
        if plan.intent == "relationship" and len(plan.comparison_targets) == 2:
            a = (self.kg.find_concepts(plan.comparison_targets[0], allowed) or [None])[0]
            b = (self.kg.find_concepts(plan.comparison_targets[1], allowed) or [None])[0]
            if a and b:
                path = self.kg.path_between(a, b, allowed)
                out["path"] = path
                if path:
                    names = [self.kg.g.nodes[n].get("name") or n for n in path]
                    out["facts"].append("Chemin dans le graphe : " + " → ".join(map(str, names)))
        if plan.intent == "multi_document":
            for k in concepts[:2]:
                docs = self.kg.documents_for_concept(k, allowed)
                out["facts"].append(f"{self.kg.g.nodes[k].get('name')} : documents {', '.join(docs[:8])}")
        return out

    # ================================================================== API haut niveau
    def ask(self, question: str, mode: str = "GLOBAL", document_ids: list[str] | None = None, notebook_id: str | None = None,
            session_id: str | None = None, fmt: str | None = None) -> dict:
        t0 = time.perf_counter()
        resolved, rewritten = question, False
        if session_id:
            st = self.memory.get_state(session_id)
            if mode == "SESSION":
                mode, document_ids, notebook_id = st.scope_mode, st.document_ids, st.notebook_id
            else:
                self.memory.set_scope(session_id, mode, document_ids, notebook_id)
            resolved, rewritten = self.memory.resolve(session_id, question)
        with TIMER.measure("orchestration"):
            state = self.orchestrator.run(resolved, mode, document_ids, notebook_id, fmt)
        ans, ver, plan = state.get("answer"), state.get("verification"), state.get("plan")
        cits = []
        if state.get("context") is not None and ans is not None:
            from citations.verifier import build_citations
            allc = build_citations(state["context"].evidence, self.store)
            keys = list(dict.fromkeys(ans.citations))
            if ver is not None and not ans.refused:       # citations implicites rattachées par M11
                for c in ver.claims:
                    if c.method.startswith("implicit"):
                        keys += [k for k in c.cited if k not in keys]     # pas de doublon (corrigé v2.2)
            cits = [allc[k].to_dict() for k in keys if k in allc]
        result = {"question": question, "resolved_question": resolved, "rewritten_by_memory": rewritten,
                  "plan": plan.to_dict() if plan else None, "answer": ans.to_dict() if ans else None, "citations": cits,
                  "verification": ver.to_dict() if ver else None, "ooc": state.get("ooc"), "trace": state.get("trace"),
                  "errors": state.get("errors"), "engine": self.orchestrator.engine, "seconds": round(time.perf_counter() - t0, 3),
                  "evidence": [e.to_dict() for e in state["context"].evidence] if state.get("context") is not None else []}
        if session_id:
            self.memory.add_message(session_id, "user", question, resolved)
            self.memory.add_message(session_id, "assistant", ans.text if ans else "", None,
                                    {"citations": [c["chunk_id"] for c in cits], "intent": plan.intent if plan else None})
            if plan and ans and not ans.refused:
                from memory.conversation import ConversationMemory
                names = [self.kg.g.nodes[k].get("name") for k in (state.get("graph") or {}).get("concepts", [])] if self.kg else []
                self.memory.update_after_turn(session_id, question, resolved, plan.intent,
                                              ConversationMemory.extract_focus(resolved, plan.comparison_targets, None if plan.intent != "comparison" else names))
        return result

    def add_document(self, file_path: Path, notebook_id: str | None = None, run_ocr: bool = False, ocr: str | None = None,
                     progress=None) -> dict:
        """Mode NEW DOCUMENT : M1 → M2 → embeddings (M3) → index (M4) → graphe (M6) → Neo4j. `progress(stage, status, detail)`."""
        from processing.incremental import NewDocumentIngestor
        P = progress or (lambda *a, **k: None)
        t0 = time.perf_counter()
        with TIMER.measure("new_document_m1_m2"):
            res = NewDocumentIngestor(self.s, run_ocr=run_ocr, ocr=ocr, progress=P).ingest(Path(file_path), self.store, notebook_id)
        if res["status"] == "added":
            n_before = self.kg.g.number_of_nodes() if self.kg else 0
            P("embedding", "running", f"{self.embedder.name} sur {len(res['chunks'])} chunks")
            t1 = time.perf_counter()
            self._sync_indexes()
            self.retriever.vindex, self.retriever.bm25 = self.vindex, self.bm25
            P("embedding", "done", f"{len(res['chunks'])} vecteurs ajoutés à FAISS + BM25 ({time.perf_counter() - t1:.1f} s)")
            P("graph", "running", "concepts, entités, co-occurrences, similarités inter-documents")
            t1 = time.perf_counter()
            self._sync_graph(force=True)
            self.context_builder.kg = self.kg
            res["graph_nodes_added"] = (self.kg.g.number_of_nodes() - n_before) if self.kg else None
            rel = self.kg.related_documents(res["document_id"], top=5) if self.kg else []
            res["related_documents"] = rel
            P("graph", "done", f"+{res['graph_nodes_added']} nœuds ; documents liés : "
                               + (", ".join(f"{r['document_id']} ({r['shared_concepts']})" for r in rel[:3]) or "aucun") +
                               f" ({time.perf_counter() - t1:.1f} s)")
            P("neo4j", "running", "synchronisation incrémentale (MERGE)")
            res["neo4j"] = self.sync_neo4j({res["document_id"]})
            P("neo4j", {"PASS": "done", "SKIP": "skip"}.get(res["neo4j"]["status"], "warn"),
              res["neo4j"].get("detail") or f"{res['neo4j'].get('counts')}")
        res["seconds"] = round(time.perf_counter() - t0, 2)
        res["chunks"] = len(res["chunks"])
        return res

    def delete_document(self, doc_id: str) -> dict:
        removed = self.store.remove_document(doc_id)
        self._sync_indexes()
        self.retriever.vindex, self.retriever.bm25 = self.vindex, self.bm25
        self._sync_graph(force=True)
        self.context_builder.kg = self.kg
        return {"document_id": doc_id, "chunks_removed": len(removed)}

    def sync_neo4j(self, document_ids: set[str] | None = None) -> dict:
        from knowledge_graph.neo4j_adapter import Neo4jAdapter
        try:
            ad = Neo4jAdapter.from_env(self.s.get("neo4j", "batch_size", 500))
        except Exception as exc:
            return {"status": "FAIL", "detail": f"{type(exc).__name__}: {exc}"}
        if ad is None:
            return {"status": "SKIP", "detail": "Neo4j non configuré (NEO4J_URI / NEO4J_USERNAME / NEO4J_PASSWORD absents)"}
        with ad:
            ok, msg = ad.is_available()
            if not ok:
                return {"status": "FAIL", "detail": msg}
            counts = ad.import_graph(self.kg, document_ids)
            counts["document_relations"] = ad.import_document_relations(self.kg.document_relations())
            ver = ad.verify(self.kg) if document_ids is None else {}
            return {"status": "PASS" if (document_ids is not None or ver.get("consistent")) else "WARN", "counts": counts, "verify": ver}

    def save_indexes(self) -> None:
        self.vindex.save(self.s.artifacts_dir / "indexes" / "faiss")
        self.bm25.save(self.s.artifacts_dir / "indexes" / "bm25.json")
