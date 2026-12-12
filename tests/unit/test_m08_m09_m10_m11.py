"""M8 contexte · M9 orchestration · M10 génération · M11 citations."""

import time

import pytest

from citations.verifier import Citation, CitationVerifier, build_citations
from core.text import approx_tokens
from processing.chunk_store import Scope
from rag.generator import AnswerGenerator
from rag.llm import BaseLLM, ExtractiveBackend


def _ctx(platform, q="Quelle est la seule métrique utilisée par RIP ?", scope=None, budget=None):
    scope = scope or Scope()
    hits = platform.retriever.search(q, scope, 8, "hybrid_neighbors")
    cb = platform.context_builder
    if budget:
        cb = type(cb)(platform.store, platform.kg, token_budget=budget)
    return cb.build(q, scope, [(h.chunk_id, h.score, "retrieval") for h in hits])


# ---------------------------------------------------------------- M8
def test_context_budget_provenance_and_dedup(platform):
    ctx = _ctx(platform, budget=600)
    assert ctx.token_count <= 600 + 60          # marge : en-têtes de rendu
    assert ctx.evidence and all(e.document_id and e.chunk_id and e.location for e in ctx.evidence)
    assert len({e.chunk_id for e in ctx.evidence}) == len(ctx.evidence)
    assert [e.key for e in ctx.evidence] == [f"S{i}" for i in range(1, len(ctx.evidence) + 1)]


def test_context_scope_defense_in_depth(platform):
    scope = Scope.of("DOCUMENT", ["doc_016"])
    foreign = [("doc_001_chunk_0006", 1.0, "retrieval")]
    ctx = platform.context_builder.build("grid", scope, foreign)
    assert not ctx.evidence and ctx.dropped.get("doc_001_chunk_0006") == "hors périmètre"


# ---------------------------------------------------------------- M9
def test_orchestrator_runs_all_agents_with_trace(platform):
    r = platform.ask("What is grid computing?")
    nodes = [t["node"] for t in r["trace"]]
    assert nodes == ["supervisor", "research", "rerank_qc", "knowledge_graph", "reasoning", "generate", "verify"]
    assert all(t["status"] == "ok" for t in r["trace"]) and r["engine"] in ("langgraph", "sequential")


def test_optional_node_timeout_degrades_gracefully(platform, monkeypatch):
    from agents.orchestrator import Orchestrator
    # délai assez large pour les nœuds réels (reranking GPU/CPU), nœud graphe artificiellement bloqué au-delà
    orch = Orchestrator(platform, timeout_s=8, use_langgraph=True)
    monkeypatch.setattr(platform, "graph_insights", lambda *a, **k: time.sleep(20) or {})
    s = orch.run("Quelle est la seule métrique utilisée par RIP ?", "DOCUMENT", ["doc_016"])
    assert any("knowledge_graph: délai dépassé" in e for e in s["errors"]), s["errors"]
    assert next(t for t in s["trace"] if t["node"] == "knowledge_graph")["status"] == "timeout"
    assert s.get("context") is not None and s["context"].evidence          # le contexte est construit sans le graphe


def test_essential_node_error_becomes_controlled_refusal(platform, monkeypatch):
    from agents.orchestrator import Orchestrator
    orch = Orchestrator(platform, timeout_s=5, use_langgraph=True)
    monkeypatch.setattr(platform, "multi_retrieve", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("index indisponible")))
    s = orch.run("What is grid computing?")
    assert any("research: RuntimeError" in e for e in s["errors"]) and s["answer"].refused
    assert [t["node"] for t in s["trace"]][-1] == "refuse"


# ---------------------------------------------------------------- M10
def test_extractive_answer_cites_only_existing_sources(platform):
    ctx = _ctx(platform)
    a = AnswerGenerator(ExtractiveBackend()).generate(ctx, "fr", "fact")
    assert a.is_fallback and a.citations and set(a.citations) <= {e.key for e in ctx.evidence}


def test_generation_refuses_without_evidence(platform):
    ctx = _ctx(platform)
    ctx.evidence = []
    assert AnswerGenerator(ExtractiveBackend()).generate(ctx, "en", "fact").refused


def test_llm_path_prompt_and_citation_parsing(platform):
    """MOCK de LLM : vérifie le contrat (prompt + extraction des citations valides), pas la qualité d'un modèle."""
    class Fake(BaseLLM):
        name = "fake"
        def chat(self, system, user, max_new_tokens=512, temperature=0.1):
            assert "[S1]" in user and "UNIQUEMENT" in system
            return "RIP utilise le nombre de sauts [S1]. Inventé [S99]."
    a = AnswerGenerator(Fake()).generate(_ctx(platform), "fr", "fact")
    assert a.citations == ["S1"]


# ---------------------------------------------------------------- M11
def _cits(platform):
    ctx = _ctx(platform)
    return ctx, build_citations(ctx.evidence, platform.store)


def test_correct_citation_verified(platform):
    ctx, c = _cits(platform)
    sentence = "La seule mesure qu’il utilise pour le choix du chemin d’accès est le nombre de sauts"
    key = next(k for k, cit in c.items() if sentence[:40] in " ".join(platform.store.chunks[cit.chunk_id]["chunk_text"].split()))
    v = CitationVerifier(platform.store).verify(f"{sentence}. [{key}]", c, Scope())
    assert v.verdict == "verified" and not v.citation_errors


def test_llm_style_citation_formats_are_accepted(platform):
    """Réponse au style LLM : citations « [S1, S2] », titre en gras, ligne d'interprétation, phrase sans citation."""
    from rag.generator import normalize_citations
    ctx, c = _cits(platform)
    key = next(k for k, cit in c.items() if "nombre de sauts" in platform.store.chunks[cit.chunk_id]["chunk_text"])
    raw = (f"**Réponse**\nLa seule mesure qu’il utilise pour le choix du chemin d’accès est le nombre de sauts [{key}, S1].\n"
           "Interprétation : RIP convient donc aux petits réseaux.\n"
           "La seule mesure qu’il utilise pour le choix du chemin d’accès est le nombre de sauts.")
    v = CitationVerifier(platform.store).verify(normalize_citations(raw, len(c)), c, Scope())
    assert all(x.status == "supported" for x in v.claims), [(x.claim, x.status) for x in v.claims]
    assert any(x.method.startswith("implicit") for x in v.claims) and not v.should_refuse


def test_nonexistent_citation_and_wrong_page(platform):
    ctx, c = _cits(platform)
    k = next(iter(c))
    bad = dict(c)
    bad[k] = Citation(**{**c[k].to_dict(), "page_number": 999})
    v = CitationVerifier(platform.store).verify("RIP utilise le nombre de sauts [S1] [S42].", bad, Scope())
    errs = " ".join(e["error"] for e in v.citation_errors)
    assert "inexistante" in errs and "page 999 incorrecte" in errs


def test_out_of_scope_citation_flagged(platform):
    ctx, c = _cits(platform)
    v = CitationVerifier(platform.store).verify("x [S1]", c, Scope.of("DOCUMENT", ["doc_001"]))
    assert any("hors périmètre" in e["error"] for e in v.citation_errors) and v.should_refuse


def test_unsupported_and_partially_supported_answers(platform):
    ctx, c = _cits(platform)
    ver = CitationVerifier(platform.store)
    no_proof = ver.verify("Les licornes configurent BGP sur Mars avec des arcs-en-ciel.", c, Scope())
    assert no_proof.verdict == "insufficient" and no_proof.should_refuse
    partial = ver.verify("La seule mesure utilisée est le nombre de sauts [S1]. Les licornes configurent BGP sur Mars [S1].", c, Scope())
    assert partial.verdict in ("partially_supported", "insufficient") and any(x.status != "supported" for x in partial.claims)
