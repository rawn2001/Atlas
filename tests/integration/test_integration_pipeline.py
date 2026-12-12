"""Intégration M1/M2 → M3 → M4 → M6 → M9 sur les fichiers réels."""

from processing.chunk_store import ChunkStore, Scope


def test_m2_contract_is_valid(platform):
    assert platform.store.validate() == []
    assert len(platform.store.active_documents()) >= 27


def test_m1_m2_ids_traceable(platform, settings):
    import json

    import pytest
    if not (settings.m1_kb_dir / "text" / "segments.jsonl").exists():
        pytest.skip("segments M1 complets absents (la démo n'embarque que les chunks M2 du run Kaggle)")
    segs = {json.loads(l)["segment_id"] for l in (settings.m1_kb_dir / "text" / "segments.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
    for c in list(platform.store.chunks.values())[:200]:
        assert set(c["original_segment_ids"]) <= segs


def test_indexes_match_corpus(platform):
    ids = set(platform.store.ordered_ids())
    assert set(platform.vindex.chunk_to_id) == ids and set(platform.bm25.doc_tf) == ids
    assert {a["chunk_id"] for _, a in platform.kg.g.nodes(data=True) if a["label"] == "Chunk"} == ids


def test_reopen_reloads_without_rebuild(platform, settings):
    from agents.platform import KnowledgePlatform
    platform.save_indexes()
    p2 = KnowledgePlatform.open(settings, load_llm_backend=False)
    assert "faiss: rechargé" in p2.status.index_actions and "bm25: rechargé" in p2.status.index_actions
    q = "Quelle est la seule métrique utilisée par RIP ?"
    assert [h.chunk_id for h in p2.retriever.search(q, Scope(), 5)] == [h.chunk_id for h in platform.retriever.search(q, Scope(), 5)]


def test_all_modes_through_platform(platform):
    for mode, docs, nb in (("GLOBAL", None, None), ("DOCUMENT", ["doc_017"], None), ("SELECTED_DOCUMENTS", ["doc_016", "doc_017"], None),
                           ("NOTEBOOK", None, "nb_ipnet")):
        r = platform.ask("Comment OSPF élit-il le DR ?", mode, docs, nb)
        allowed = set(docs) if docs else (set(platform.store.notebook_documents(nb)) if nb else None)
        if allowed:
            assert all(e["document_id"] in allowed for e in r["evidence"])
