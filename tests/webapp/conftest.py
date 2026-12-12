"""Tests de l'application web de démonstration (couche API : authentification, permissions, chat SSE, import,
graphe, studio). Les MODÈLES ne sont pas testés ici (ils le sont par tests/unit et le run Kaggle) : pour que ces
tests soient rapides et reproductibles sur n'importe quel PC, ils utilisent explicitement les replis signalés
(embedding LSA, reranker lexical, génération extractive) et un dossier d'artefacts temporaire."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))


@pytest.fixture(scope="session")
def client(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("artifacts")
    os.environ.update({"PKA_PROJECT_ROOT": str(ROOT), "PKA_PATHS__ARTIFACTS_DIR": str(tmp), "PKA_FORCE_FALLBACK_EMBEDDER": "1",
                       "PKA_LLM__BACKEND": "extractive", "PKA_RERANKER__MODEL_NAME": "__fallback_lexical__"})
    for k in ("DATABASE_URL", "PKA_DATABASE_URL", "NEO4J_URI"):
        os.environ.pop(k, None)
    from fastapi.testclient import TestClient

    import webapp.server as W
    app = W.create_app(ROOT, start_loading=False)
    W.RT._load()
    assert W.RT.phase == "ready", W.RT.error
    return TestClient(app)


def _auth(client, email, name="Test"):
    r = client.post("/api/auth/register", json={"full_name": name, "email": email, "password": "secret123"})
    assert r.status_code == 200, r.text
    return {"Authorization": f"Bearer {r.json()['token']}"}


@pytest.fixture(scope="session")
def alice(client):
    return _auth(client, "alice@test.tn", "Alice")


@pytest.fixture(scope="session")
def bob(client):
    return _auth(client, "bob@test.tn", "Bob")
