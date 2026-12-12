"""M12 mémoire · M13 studio · M14 API · M15 métriques."""

import zipfile

import pytest

from evaluation.metrics import all_metrics, ndcg_at_k, reciprocal_rank
from memory.conversation import ConversationMemory


# ---------------------------------------------------------------- M12
def test_follow_up_resolution_and_persistence(tmp_path):
    m = ConversationMemory(tmp_path / "m.sqlite")
    sid = m.new_session("u1")
    m.update_after_turn(sid, "Explique DDP", "Explique DDP", "explanation", ["DDP"])
    assert m.resolve(sid, "Quels sont ses avantages ?")[0] == "Quels sont les avantages de DDP ?"
    assert m.resolve(sid, "Compare-le avec FSDP")[0] == "Compare DDP avec FSDP"
    m.add_message(sid, "user", "Explique DDP")
    m2 = ConversationMemory(tmp_path / "m.sqlite")          # redémarrage
    assert m2.get_state(sid).focus == ["DDP"] and m2.history(sid)[0]["content"] == "Explique DDP"


def test_document_change_resets_focus_and_sessions_are_independent(tmp_path):
    m = ConversationMemory(tmp_path / "m.sqlite")
    a, b = m.new_session("u"), m.new_session("u")
    m.update_after_turn(a, "Explique OSPF", "Explique OSPF", "explanation", ["OSPF"])
    assert m.resolve(b, "Quels sont ses avantages ?") == ("Quels sont ses avantages ?", False)
    m.set_scope(a, "DOCUMENT", ["doc_016"])
    assert m.get_state(a).focus == []


def test_notebook_long_term_memory(tmp_path):
    m = ConversationMemory(tmp_path / "m.sqlite")
    m.add_note("nb_ipnet", "Examen : insister sur OSPF")
    assert m.notes("nb_ipnet") == ["Examen : insister sur OSPF"]


def test_end_to_end_follow_up_conversation(platform):
    sid = platform.memory.new_session("pytest")
    platform.ask("Explique DDP", session_id=sid)
    r = platform.ask("Compare-le avec FSDP", session_id=sid)
    assert "DDP" in r["resolved_question"] and "FSDP" in r["resolved_question"] and not r["answer"]["refused"]


# ---------------------------------------------------------------- M13
def test_summary_sources_exist(platform):
    from intelligence_studio.generators import summarize
    s = summarize(platform.store, ["doc_017"], "document", 4)
    for x in s["parts"][0]["sentences"]:
        assert x["text"][:30] in " ".join(platform.store.chunks[x["source"]["chunk_id"]]["chunk_text"].split())


def test_quiz_flashcards_guide_checks(platform):
    from intelligence_studio.generators import generate_flashcards, generate_quiz, generate_study_guide
    q = generate_quiz(platform.store, platform.kg, ["doc_001", "doc_002", "doc_003"], 9)
    assert q["items"] and q["all_checks_pass"]
    assert {i["qtype"] for i in q["items"]} == {"mcq", "true_false", "open"}
    assert all(i["source"]["chunk_id"] in platform.store.chunks for i in q["items"])
    f = generate_flashcards(platform.store, platform.kg, ["doc_011"])
    assert f["cards"] and all(c["source"]["chunk_id"] in platform.store.chunks for c in f["cards"])
    g = generate_study_guide(platform.store, platform.kg, ["doc_011"])
    assert g["key_concepts"] and g["summaries"] and g["review_questions"]


def test_comparison_and_exports(platform, tmp_path):
    from intelligence_studio.exporters import graph_html, markdown_to_docx, markdown_to_pdf, study_guide_markdown
    from intelligence_studio.generators import compare_documents, generate_study_guide
    c = compare_documents(platform.store, platform.kg, ["doc_016", "doc_017"])
    assert c["common_concepts"] and c["unique_concepts"]["doc_016"]
    md = study_guide_markdown(generate_study_guide(platform.store, platform.kg, ["doc_017"]), "Guide OSPF")
    d = markdown_to_docx(md, tmp_path / "g.docx")
    p = markdown_to_pdf(md, tmp_path / "g.pdf")
    assert zipfile.is_zipfile(d) and p.read_bytes()[:4] == b"%PDF"
    h = graph_html(platform.kg.subgraph_for_documents({"doc_016", "doc_017"}, 30), tmp_path / "g.html")
    assert h.stat().st_size > 1000


# ---------------------------------------------------------------- M14
@pytest.fixture(scope="module")
def client(platform, tmp_path_factory):
    from fastapi.testclient import TestClient
    from api.app import create_app
    d = tmp_path_factory.mktemp("api")
    return TestClient(create_app(platform, f"sqlite:///{d}/app.sqlite", d / "storage"))


def test_api_health_and_notebooks(client):
    assert client.get("/health").json()["documents"] >= 27
    nbs = client.get("/notebooks", headers={"X-User-Id": "demo"}).json()
    assert {"cloud", "ipnet"} <= {n["name"] for n in nbs}


def test_api_chat_and_permissions(client):
    h = {"X-User-Id": "demo"}
    r = client.post("/chat", json={"question": "Quelle est la seule métrique utilisée par RIP ?", "mode": "DOCUMENT",
                                   "document_ids": ["doc_016"]}, headers=h)
    assert r.status_code == 200 and all(c["document_id"] == "doc_016" for c in r.json()["citations"])
    intruder = {"X-User-Id": "intrus"}
    assert client.post("/chat", json={"question": "RIP ?", "mode": "DOCUMENT", "document_ids": ["doc_016"]}, headers=intruder).status_code == 403
    assert client.post("/studio/quiz", json={"document_ids": ["doc_016"]}, headers=intruder).status_code == 403
    assert client.get("/notebooks", headers=intruder).json() == []
    assert client.post("/chat", json={"question": "x"}).status_code == 422          # en-tête d'identité manquant


def test_api_retrieve_scope_and_studio(client):
    h = {"X-User-Id": "demo"}
    res = client.post("/retrieve", json={"query": "aires OSPF", "mode": "DOCUMENT", "document_ids": ["doc_017"]}, headers=h).json()
    assert res and all(x["document_id"] == "doc_017" for x in res)
    assert client.post("/studio/summary", json={"document_ids": ["doc_017"], "n": 3}, headers=h).json()["parts"]
    assert client.post("/notebooks/demo_nb_ipnet/documents", files={"file": ("x.txt", b"abc")}, headers=h).status_code == 415


def test_postgres_ddl_contains_tables():
    from api.db import postgres_ddl
    ddl = postgres_ddl()
    for t in ("users", "notebooks", "documents", "conversations", "messages", "jobs", "metadata"):
        assert f"CREATE TABLE {t}" in ddl


# ---------------------------------------------------------------- M15
def test_metrics_hand_computed():
    rel, ranked = {"b", "d"}, ["a", "b", "c", "d"]
    m = all_metrics(rel, ranked, (1, 3))
    assert m["MRR"] == 0.5 and m["Recall@3"] == 0.5 and m["Hit@1"] == 0 and m["Precision@3"] == pytest.approx(1 / 3)
    assert reciprocal_rank(rel, ["x"]) == 0 and ndcg_at_k({"a"}, ["a"], 5) == 1.0


def test_benchmark_fully_resolved_and_split_without_leakage(bench):
    assert bench["counts"]["unresolved"] == 0 and bench["counts"]["in_corpus_resolved"] >= 60
    ids = {s: {q["id"] for q in bench["questions"] if q["split"] == s} for s in ("calibration", "validation", "evaluation")}
    assert not (ids["calibration"] & ids["evaluation"]) and not (ids["validation"] & ids["evaluation"])
