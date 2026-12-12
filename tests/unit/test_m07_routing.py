"""M7 — compréhension des questions et routage."""

import pytest

from routing.query_understanding import analyze


@pytest.mark.parametrize("q,intent,lang", [
    ("What is grid computing?", "definition", "en"), ("Qu'est-ce que le PAT ?", "definition", "fr"),
    ("Compare les avantages de CNN et RNN selon mes cours.", "comparison", "fr"), ("Résume le chapitre sur OSPF", "summary", "fr"),
    ("Génère un quiz sur les boucles", "quiz", "fr"), ("Quel est le lien entre NAT et PAT ?", "relationship", "fr"),
    ("Dans quels documents parle-t-on de virtualisation ?", "multi_document", "fr"), ("Explique DDP", "explanation", "fr"),
])
def test_intents_and_language(q, intent, lang):
    a = analyze(q)
    assert a.intent == intent and a.language == lang


def test_decomposition_of_comparison():
    a = analyze("Compare les avantages de CNN et RNN selon mes cours.")
    assert a.comparison_targets == ["CNN", "RNN"] and len(a.sub_questions) == 3


def test_empty_question_rejected():
    with pytest.raises(ValueError):
        analyze("   ")


def test_scope_resolution_and_errors(platform):
    r = platform.router
    assert r.resolve_scope("DOCUMENT", ["doc_016"]).document_ids == frozenset({"doc_016"})
    assert r.resolve_scope("NOTEBOOK", None, "nb_ipnet").document_ids >= {"doc_016", "doc_017"}
    for bad in (("DOCUMENT", ["doc_999"], None), ("DOCUMENT", None, None), ("NOTEBOOK", None, "nb_inconnu"), ("XYZ", None, None)):
        with pytest.raises((ValueError, KeyError)):
            r.resolve_scope(*bad)


def test_plan_structure(platform):
    p = platform.router.plan("Compare RIP et OSPF", "SELECTED_DOCUMENTS", ["doc_016", "doc_017"])
    assert p.intent == "comparison" and p.document_ids == ["doc_016", "doc_017"] and p.tools and p.retrieval_strategy == "hybrid_per_target"


def test_document_mode_never_leaks_even_through_agents_and_graph(platform):
    r = platform.ask("Explain grid computing and Docker containers", "DOCUMENT", ["doc_016"])
    assert all(e["document_id"] == "doc_016" for e in r["evidence"])
    assert all(c["document_id"] == "doc_016" for c in r["citations"])
