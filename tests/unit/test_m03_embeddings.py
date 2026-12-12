"""M3 — embeddings, cache/reprise, index FAISS."""

import numpy as np
import pytest

from embeddings.embedder import BGEM3Embedder, LSAEmbedder, l2_normalize, load_embedder
from embeddings.faiss_index import VectorIndex
from embeddings.store import EmbeddingStore, check_vectors


def test_check_vectors_rejects_nan_dim_and_norm():
    good = l2_normalize(np.random.default_rng(0).normal(size=(4, 8)))
    assert check_vectors(good, 8)["n"] == 4
    bad = good.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        check_vectors(bad)
    with pytest.raises(ValueError, match="dimension"):
        check_vectors(good, 16)
    with pytest.raises(ValueError, match="normalisé"):
        check_vectors(good * 2)


def test_lsa_fallback_deterministic_and_normalized(platform):
    texts = [platform.store.text_of(c) for c in platform.store.ordered_ids()[:60]]
    a = LSAEmbedder(32).fit(texts).encode(texts[:5])
    b = LSAEmbedder(32).fit(texts).encode(texts[:5])
    assert np.allclose(a, b) and np.allclose(np.linalg.norm(a, axis=1), 1, atol=1e-5)


def test_embedding_cache_and_resume(tmp_path, platform):
    emb = platform.embedder
    texts = [platform.store.text_of(c) for c in platform.store.ordered_ids()[:20]]
    st = EmbeddingStore(tmp_path, emb.name)
    m1, s1 = st.embed(texts[:12], emb, checkpoint_every=5)
    assert s1["computed"] == 12 and len(st.manifest["shards"]) == 3
    st2 = EmbeddingStore(tmp_path, emb.name)                    # « redémarrage » : reprise depuis les fragments
    m2, s2 = st2.embed(texts, emb, checkpoint_every=5)
    assert s2["from_cache"] == 12 and s2["computed"] == 8
    assert np.allclose(m1, m2[:12])


def test_corrupted_shard_is_ignored_and_recomputed(tmp_path, platform):
    emb = platform.embedder
    texts = [platform.store.text_of(c) for c in platform.store.ordered_ids()[:6]]
    st = EmbeddingStore(tmp_path, emb.name)
    st.embed(texts, emb, checkpoint_every=3)
    (st.dir / st.manifest["shards"][0]).write_bytes(b"tronque")
    _, s = EmbeddingStore(tmp_path, emb.name).embed(texts, emb, checkpoint_every=3)
    assert s["computed"] == 3 and s["from_cache"] == 3


def test_bge_m3_wrapper_batching_with_injected_backend():
    """MOCK explicite : vérifie uniquement la logique du wrapper (normalisation, forme), pas le modèle bge-m3."""
    class Fake:
        def encode(self, texts, **kw):
            return np.arange(len(texts) * 4, dtype=float).reshape(len(texts), 4) + 1
    e = BGEM3Embedder(backend=Fake())
    out = e.encode(["a", "b", "c"])
    assert out.shape == (3, 4) and np.allclose(np.linalg.norm(out, axis=1), 1)


def test_real_bge_m3_loads_when_available(settings):
    import os
    os.environ.pop("PKA_FORCE_FALLBACK_EMBEDDER", None)
    try:
        import torch  # noqa: F401
    except ImportError:
        pytest.skip("torch absent : bge-m3 ne peut pas être chargé dans cet environnement")
    emb, st = load_embedder({**settings.section("embeddings"), "allow_fallback": False})
    assert emb.dim == 1024 and not st["is_fallback"]


def test_faiss_mapping_search_filter_persist(tmp_path, platform):
    vi = platform.vindex
    assert len(vi) == len(platform.store.ordered_ids()) and not vi.integrity_problems()
    cid = platform.store.ordered_ids()[10]
    top = vi.search(vi.vector(cid), 1)
    assert top[0][0] == cid and top[0][1] == pytest.approx(1.0, abs=1e-4)
    doc = platform.store.chunks[cid]["document_id"]
    allowed = {c["chunk_id"] for c in platform.store.by_document("doc_017")}
    res = vi.search(vi.vector(cid), 50, allowed_chunk_ids=allowed)
    assert res and all(c in allowed for c, _ in res) and doc != "doc_017"
    vi.save(tmp_path / "f")
    vi2 = VectorIndex.load(tmp_path / "f")
    assert vi2.checksum() == vi.checksum() and vi2.search(vi.vector(cid), 3) == vi.search(vi.vector(cid), 3)


def test_faiss_add_remove_and_duplicate_guard():
    vi = VectorIndex(4)
    v = l2_normalize(np.eye(4))
    vi.add(["a", "b", "c", "d"], v)
    with pytest.raises(ValueError):
        vi.add(["a"], v[:1])
    assert vi.remove(["b"]) == 1 and len(vi) == 3
    assert all(c != "b" for c, _ in vi.search(v[1], 4))
    assert vi.search(v[0], 3, allowed_chunk_ids=set()) == []
