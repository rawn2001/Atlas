"""Scénarios bout en bout obligatoires (8). Upload → M1 → M2 → M3 → M4 → M6 → M7 → M9 → M10 → M11.

Le scénario 8 (Neo4j réel) est SKIP sans configuration ; il n'est jamais compté comme réussi."""

import pytest

from evaluation.runner import run_e2e


@pytest.fixture(scope="module")
def e2e(platform, bench, tmp_path_factory):
    return {r["scenario"]: r for r in run_e2e(platform, bench, tmp_path_factory.mktemp("e2e"))}


@pytest.mark.parametrize("name", ["1_question_tous_documents", "2_question_document_specifique", "3_comparaison_deux_documents",
                                  "4_question_hors_corpus", "5_question_de_suivi", "6_ajout_nouveau_document", "7_recherche_apres_redemarrage"])
def test_scenario(e2e, name):
    r = e2e[name]
    if r["status"] == "SKIP":
        pytest.skip(r["detail"])
    assert r["status"] in ("PASS", "WARN"), r["detail"]


def test_scenario_8_neo4j(e2e):
    r = e2e["8_import_reel_neo4j"]
    if r["status"] == "SKIP":
        pytest.skip(r["detail"])
    assert r["status"] == "PASS", r["detail"]
