"""M4 — BM25, hybride RRF, filtres, voisins."""

import math

import pytest

from core.text import tokenize
from processing.chunk_store import Scope
from retrieval.bm25 import BM25Index
from retrieval.hybrid import rrf_fuse


def test_tokenizer_accents_and_technical_terms():
    toks = tokenize("Le routeur utilise 192.168.1.0/24, TCP/IP et C++ ; élasticité réseau")
    assert "192.168.1.0/24" in toks and "tcp/ip" in toks and "c++" in toks
    assert "elasticit" in " ".join(toks) and "le" not in toks


def test_bm25_formula_on_toy_corpus():
    idx = BM25Index(k1=1.5, b=0.75)
    idx.add([("a", "routage statique routage"), ("b", "routage dynamique"), ("c", "conteneur docker")])
    s = idx.score_all("routage")
    n, df, avgdl = 3, 2, (3 + 2 + 2) / 3
    idf = math.log((n - df + 0.5) / (df + 0.5) + 1)
    expect_a = idf * 2 * 2.5 / (2 + 1.5 * (1 - 0.75 + 0.75 * 3 / avgdl))
    assert s["a"] == pytest.approx(expect_a) and s["a"] > s["b"] and "c" not in s


def test_bm25_exact_phrase_and_remove(tmp_path):
    idx = BM25Index()
    idx.add([("a", "la route par défaut est utilisée"), ("b", "route statique par défaut absente"), ("c", "défaut de route")])
    assert [c for c, _ in idx.search('"route par défaut"')] == ["a"]
    idx.remove(["a"])
    assert "a" not in dict(idx.search("route"))
    idx.save(tmp_path / "b.json")
    assert BM25Index.load(tmp_path / "b.json").search("route") == idx.search("route")


def test_rrf_math():
    f = rrf_fuse({"x": ["a", "b"], "y": ["b", "c"]}, k=60)
    assert f["b"] == pytest.approx(1 / 62 + 1 / 61) and f["b"] > f["a"] > f["c"]


@pytest.mark.parametrize("method", ["bm25", "dense", "hybrid", "hybrid_neighbors"])
def test_global_retrieval_finds_reference(platform, bench, method):
    q = next(x for x in bench["questions"] if x["id"] == "cl01")
    ids = [h.chunk_id for h in platform.retriever.search(q["question"], Scope(), 5, method)]
    assert set(ids) & set(q["relevant_chunk_ids"])


@pytest.mark.parametrize("method", ["bm25", "dense", "hybrid", "hybrid_neighbors"])
def test_document_filter_is_strict(platform, method):
    scope = Scope.of("DOCUMENT", ["doc_017"])
    hits = platform.retriever.search("grid computing distributed resources", scope, 10, method)
    assert all(platform.store.chunks[h.chunk_id]["document_id"] == "doc_017" for h in hits)


def test_language_and_content_type_filters(platform):
    hits = platform.retriever.search("routage", Scope.of("GLOBAL", languages=["fr"], content_types=["table"]), 10)
    assert hits and all(platform.store.chunks[h.chunk_id]["detected_language"] == "fr" and
                        platform.store.chunks[h.chunk_id]["content_type"] == "table" for h in hits)


def test_neighbors_stay_in_scope(platform):
    # doc_013 (42 chunks) : les voisins ne sont pas déjà tous dans les résultats directs
    hits = platform.retriever.search("tâche critique marge totale", Scope.of("DOCUMENT", ["doc_013"]), 4, "hybrid_neighbors")
    assert any(h.via == "neighbor" for h in hits)
    assert all(platform.store.chunks[h.chunk_id]["document_id"] == "doc_013" for h in hits)


def test_m2_duplicates_are_deduplicated(platform):
    dups = [c for c in platform.store.chunks.values() if c.get("duplicate_of_chunk_id")]
    if not dups:
        pytest.skip("aucun doublon signalé par M2")
    d = dups[0]
    ids = [h.chunk_id for h in platform.retriever.search(d["chunk_text"][:200], Scope(), 20, "bm25")]
    assert not (d["chunk_id"] in ids and d["duplicate_of_chunk_id"] in ids)
