import json
from pathlib import Path

SAMPLE = Path(__file__).parent / "fixtures" / "Kubernetes_Orchestration.pdf"


def _chat(client, h, **body):
    with client.stream("POST", "/api/chat/stream", headers=h, json=body) as r:
        assert r.status_code == 200
        evs = [json.loads(line[6:]) for line in r.iter_lines() if line.startswith("data: ")]
    return evs


def test_auth_rules(client):
    assert client.post("/api/auth/register", json={"full_name": "X", "email": "bad", "password": "secret123"}).status_code == 422
    assert client.post("/api/auth/register", json={"full_name": "Xy", "email": "x@t.tn", "password": "short"}).status_code == 422
    assert client.get("/api/documents").status_code == 401
    assert client.get("/api/documents", headers={"Authorization": "Bearer faux"}).status_code == 401


def test_login_and_duplicate(client, alice):
    assert client.post("/api/auth/login", json={"email": "alice@test.tn", "password": "nope1234"}).status_code == 401
    assert client.post("/api/auth/login", json={"email": "alice@test.tn", "password": "secret123"}).status_code == 200
    assert client.post("/api/auth/register", json={"full_name": "A2", "email": "alice@test.tn", "password": "secret123"}).status_code == 409


def test_kaggle_corpus_visible(client, alice):
    docs = client.get("/api/documents", headers=alice).json()
    assert len(docs) == 27 and all(d["source"] == "dataset" for d in docs)
    assert sum(d["ocr_chunks"] for d in docs) > 0                     # texte DeepSeek-OCR importé du run Kaggle
    d = client.get("/api/documents/doc_017", headers=alice).json()
    assert d["units"] and d["chunk_list"] and d["kaggle"]["ocr"]


def test_chat_stream_agents_and_citations(client, alice):
    evs = _chat(client, alice, question="Quelle est la métrique utilisée par RIP ?")
    nodes = [e["node"] for e in evs if e["event"] == "node_end"]
    assert nodes[:3] == ["supervisor", "research", "rerank_qc"]       # événements réels de l'orchestrateur
    res = evs[-1]["result"]
    assert evs[-1]["event"] == "final" and res["citations"]
    keys = [c["key"] for c in res["citations"]]
    assert len(keys) == len(set(keys))                                # plus de citations en double
    assert all(c["location"] and c["document_title"] for c in res["citations"])
    conv = client.get(f"/api/conversations/{res['conversation_id']}", headers=alice).json()
    assert [m["role"] for m in conv["messages"]] == ["user", "assistant"]


def test_document_scope(client, alice):
    res = _chat(client, alice, question="Quelle est la métrique utilisée par RIP ?", document_ids=["doc_016"])[-1]["result"]
    assert res["mode"] == "DOCUMENT"
    assert {c["document_id"] for c in res["citations"]} <= {"doc_016"}


def test_upload_full_pipeline_and_privacy(client, alice, bob):
    r = client.post("/api/upload", headers=alice, files={"file": (SAMPLE.name, SAMPLE.read_bytes(), "application/pdf")}, data={"ocr": "light"})
    assert r.status_code == 200
    jid = r.json()["job_id"]
    import time
    for _ in range(240):
        j = client.get(f"/api/jobs/{jid}", headers=alice).json()
        if j["status"] in ("done", "failed", "duplicate"):
            break
        time.sleep(0.5)
    assert j["status"] == "done", j
    st = {s["key"]: s["status"] for s in j["stages"]}
    assert st["validation"] == st["extraction"] == st["chunking"] == st["embedding"] == st["graph"] == "done"
    new = j["result"]["document_id"]
    assert new in {d["document_id"] for d in client.get("/api/documents", headers=alice).json()}
    assert new not in {d["document_id"] for d in client.get("/api/documents", headers=bob).json()}      # import privé
    assert client.get(f"/api/documents/{new}", headers=bob).status_code == 403
    res = _chat(client, alice, question="Qu'est-ce qu'un Pod dans Kubernetes ?", document_ids=[new])[-1]["result"]
    assert res["citations"] and res["citations"][0]["document_id"] == new
    assert client.delete(f"/api/documents/{new}", headers=bob).status_code == 403
    assert client.delete(f"/api/documents/{new}", headers=alice).status_code == 200


def test_graph_and_relations(client, alice):
    g = client.get("/api/graph/overview", headers=alice).json()
    assert len(g["nodes"]) >= 27 and g["edges"]
    e = g["edges"][0]
    assert e["shared_concepts"] > 0 and e["examples"] and "deepseek" not in [x.lower() for x in e["examples"]]
    assert client.get("/api/graph/document/doc_017", headers=alice).json()["nodes"]
    assert client.get("/api/graph/concepts?q=OSPF", headers=alice).json()


def test_studio(client, alice):
    q = client.post("/api/studio/quiz", headers=alice, json={"document_ids": ["doc_017"], "n": 5}).json()
    assert q["items"] and all(it["source"]["location"] for it in q["items"])
    assert client.post("/api/studio/flashcards", headers=alice, json={"document_ids": ["doc_017"]}).json()["cards"]
    assert client.post("/api/studio/guide", headers=alice, json={"document_ids": ["doc_017"]}).json()["markdown"].startswith("#")
    r = client.post("/api/studio/export", headers=alice, json={"document_ids": ["doc_017"], "format": "docx"})
    assert r.status_code == 200 and r.content[:2] == b"PK"
    assert client.post("/api/studio/result", headers=alice, json={"score": 4, "total": 5, "document_ids": ["doc_017"]}).json()["saved"]


def test_evaluation_neo4j_system(client, alice):
    ev = client.get("/api/evaluation", headers=alice).json()
    assert ev["summary"]["run_id"] and ev["tests"]["totals"]["PASS"] > 0
    n = client.get("/api/neo4j/status", headers=alice).json()
    assert n["configured"] is False                                # SKIP honnête sans .env
    assert client.post("/api/neo4j/query", headers=alice, json={"name": "counts"}).status_code == 409
    s = client.get("/api/system", headers=alice).json()
    assert s["components"]["llm"]["is_fallback"] is True           # replis explicitement signalés
