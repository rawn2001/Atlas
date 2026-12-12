"""M5 — reranking, contrôle qualité, hors corpus."""

import pytest

from reranking.ooc import FEATURES, OOCDetector
from reranking.quality import ocr_noise_score, quality_filter
from reranking.reranker import LexicalReranker, load_reranker


def test_quality_filter_rejects_empty_short_noise_and_near_duplicates():
    txt = "Le protocole OSPF est un protocole de routage à état de liens normalisé par l'IETF."
    rep = quality_filter([("a", txt), ("b", ""), ("c", "ok"), ("d", "#$%&*@!^~|<>{}[]" * 10), ("e", txt + " ")])
    assert rep.kept == ["a"]
    assert rep.rejected["b"] == "vide" and "court" in rep.rejected["c"] and "bruit" in rep.rejected["d"] and "doublon" in rep.rejected["e"]


def test_ocr_noise_score_orders_clean_and_noisy():
    assert ocr_noise_score("Une constante est une variable dont la valeur reste inchangée.") < 0.2 < ocr_noise_score("§§§ ¤¤¤ ### @@@ ~~~ ^^^ |||")


def test_lexical_reranker_prefers_relevant(platform):
    r = LexicalReranker(platform.bm25.idf)
    ranked = r.rerank("nombre de sauts RIP", [("x", platform.store.text_of("doc_001_chunk_0006", "chunk_text")),
                                               ("y", platform.store.text_of("doc_016_chunk_0001", "chunk_text"))])
    assert ranked[0][0] == "y" and r.is_fallback


def test_real_cross_encoder_when_available(settings):
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
    except ImportError:
        pytest.skip("torch/transformers absents : bge-reranker-v2-m3 non exécutable ici")
    r, st = load_reranker({**settings.section("reranker"), "allow_fallback": False})
    s = r.score("What is grid computing?", ["Grid computing is a form of distributed computing.", "Docker Hub is a registry."])
    assert s[0] > s[1]


def test_ooc_detector_fit_on_synthetic_features_is_separable():
    """Cas limite technique sur caractéristiques SYNTHÉTIQUES (séparées des résultats du dataset)."""
    pos = [dict(zip(FEATURES, [0.9, 0.8, 3.0, 0.7, 0.2, 0.8])) for _ in range(6)]
    neg = [dict(zip(FEATURES, [0.2, 0.1, 0.3, 0.3, 0.02, 0.1])) for _ in range(6)]
    d = OOCDetector()
    info = d.fit(pos + neg, [1] * 6 + [0] * 6, pos[:3] + neg[:3], [1, 1, 1, 0, 0, 0])
    assert info["validation_balanced_accuracy"] == 1.0
    assert not d.is_out_of_corpus(pos[0])[0] and d.is_out_of_corpus(neg[0])[0]


def test_calibrated_detector_rejects_real_ooc_question(platform):
    if not platform.ooc.calibrated:
        pytest.skip("détecteur non encore calibré (exécuter l'évaluation M15)")
    r = platform.ask("What is the capital of Australia?")
    assert r["answer"]["refused"] and r["ooc"]["out_of_corpus"]
