"""Fixtures partagées des tests M3–M15 (données RÉELLES du dataset ; aucun mock sauf mention explicite).

Copié dans unit/, integration/ et end_to_end/ ; tests/conftest.py (Module 1) reste inchangé."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(os.environ.get("PKA_PROJECT_ROOT", Path(__file__).resolve().parents[2]))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


def _real_data_available() -> bool:
    from core.config import load_settings
    s = load_settings(project_root=ROOT)
    return s.final_chunks_file.exists() and (s.m1_kb_dir / "documents" / "documents.json").exists()


requires_real = pytest.mark.skipif(not _real_data_available(), reason="sorties M1/M2 réelles absentes (exécuter d'abord M1 et M2)")


@pytest.fixture(scope="session")
def settings():
    from core.config import load_settings
    return load_settings(project_root=ROOT)


@pytest.fixture(scope="session")
def platform(settings):
    if not _real_data_available():
        pytest.skip("sorties M1/M2 réelles absentes")
    from agents.platform import KnowledgePlatform
    return KnowledgePlatform.open(settings, load_llm_backend=False)


@pytest.fixture(scope="session")
def bench(platform, settings):
    from evaluation.benchmark import load_benchmark
    return load_benchmark(settings.benchmark_file, platform.store)
