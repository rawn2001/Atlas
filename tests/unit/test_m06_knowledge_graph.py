"""M6 — graphe NetworkX (réel), export, adaptateur Neo4j (mock signalé + réel si configuré)."""

from unittest.mock import MagicMock

import pytest

from knowledge_graph.concept_extractor import ConceptExtractor, initials_match
from knowledge_graph.graph_engine import KnowledgeGraph
from knowledge_graph.graph_export import export_all
from knowledge_graph.graph_tests import validate_graph
from knowledge_graph.neo4j_adapter import Neo4jAdapter, neo4j_env


def test_acronym_pairs_and_initials():
    assert initials_match("IaaS", "Infrastructure as a Service") and not initials_match("OSPF", "Routing Information Protocol")
    pairs = ConceptExtractor(use_spacy=False).acronym_pairs("Le PAT (Port Address Translation) et Distributed Data Parallel (DDP).")
    assert ("PAT", "Port Address Translation") in pairs and ("DDP", "Distributed Data Parallel") in pairs


def test_graph_validity_on_real_corpus(platform):
    res = validate_graph(platform.kg, platform.store)
    assert all(ok for ok, _ in res.values()), {k: d for k, (ok, d) in res.items() if not ok}


def test_build_is_idempotent(platform, settings):
    kg2 = KnowledgeGraph.build(platform.store, settings.section("knowledge_graph"), platform.vindex)
    assert kg2.fingerprint() == KnowledgeGraph.build(platform.store, settings.section("knowledge_graph"), platform.vindex).fingerprint()


def test_save_load_roundtrip(platform, tmp_path):
    platform.kg.save(tmp_path / "kg.json")
    kg = KnowledgeGraph.load(tmp_path / "kg.json")
    assert kg.fingerprint() == platform.kg.fingerprint() and kg.find_concepts("OSPF") == platform.kg.find_concepts("OSPF")


def test_concept_queries(platform):
    kg = platform.kg
    ospf = kg.find_concepts("OSPF")[0]
    assert "OSPF" in kg.g.nodes[ospf]["aliases"] and "doc_017" in kg.documents_for_concept(ospf)
    assert kg.concept_neighbors(ospf)
    assert kg.documents_sharing_concepts("doc_016")


def test_expansion_and_paths_respect_scope(platform):
    kg = platform.kg
    out = kg.expand_chunks(["doc_016_chunk_0001"], {"doc_016"}, 10)
    assert out and all(x["chunk_id"].startswith("doc_016") for x in out)
    a, b = kg.find_concepts("RIP")[0], kg.find_concepts("OSPF")[0]
    p = kg.path_between(a, b, {"doc_014", "doc_016", "doc_017"})
    assert p is None or all(kg.node_docs(n) & {"doc_014", "doc_016", "doc_017"} for n in p)


def test_exports(platform, tmp_path):
    files = export_all(platform.kg, tmp_path)
    assert (tmp_path / "knowledge_graph.graphml").exists() and any((tmp_path / "neo4j_csv").glob("rels_*.csv"))


def test_neo4j_adapter_with_mocked_driver(platform):
    """MOCK — vérifie la construction des requêtes et le découpage en batchs, PAS une base Neo4j réelle."""
    driver = MagicMock()
    session = driver.session.return_value.__enter__.return_value
    ad = Neo4jAdapter("bolt://mock", "u", "p", driver=driver, batch_size=1000)
    counts = ad.import_graph(platform.kg)
    assert counts["nodes"] == platform.kg.g.number_of_nodes() and counts["relationships"] == platform.kg.g.number_of_edges()
    assert session.execute_write.called and session.run.called
    ad.close()
    driver.close.assert_called_once()


@pytest.mark.skipif(neo4j_env() is None, reason="Neo4j non configuré (NEO4J_URI/NEO4J_USERNAME/NEO4J_PASSWORD)")
def test_neo4j_real_import_and_counts(platform):
    with Neo4jAdapter.from_env() as ad:
        ok, msg = ad.is_available()
        assert ok, msg
        ad.import_graph(platform.kg)
        assert ad.verify(platform.kg)["consistent"]
