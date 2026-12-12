"""M15 — Exécution complète et reproductible : reconstruction des index, évaluations, tests, exports, rapports.

Usage : PYTHONPATH=src python -m evaluation.run_all [--keep-cache]
Chaque rapport porte le même `run_id`, l'empreinte du code source et de la configuration.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

from core.config import load_settings
from core.io import get_logger, read_json, write_json
from core.resources import TIMER, hardware_report
from core.status import REGISTRY

log = get_logger("run_all")
MODULE_OF_TEST = [(r"test_ingestion", "M1"), (r"test_m03", "M3"), (r"test_m04", "M4"), (r"test_m05", "M5"), (r"test_m06", "M6"),
                  (r"test_m07", "M7"), (r"test_m08_m09_m10_m11.*test_context", "M8"), (r"test_m08_m09_m10_m11.*(orchestrator|node)", "M9"),
                  (r"test_m08_m09_m10_m11.*(extractive|generation|llm_path)", "M10"), (r"test_m08_m09_m10_m11", "M11"),
                  (r"test_m12_m13_m14_m15.*(follow_up|document_change|notebook_long|conversation)", "M12"),
                  (r"test_m12_m13_m14_m15.*(summary|quiz|comparison_and)", "M13"), (r"test_m12_m13_m14_m15.*(api|postgres)", "M14"),
                  (r"test_m12_m13_m14_m15", "M15"), (r"integration", "INTEGRATION"), (r"end_to_end", "E2E")]


def code_fingerprint(root: Path) -> str:
    h = hashlib.sha256()
    for f in sorted((root / "src").rglob("*.py")):
        if "__pycache__" not in f.parts:
            h.update(f.relative_to(root).as_posix().encode())
            h.update(f.read_bytes())
    for f in [root / "configs" / "config.yaml", root / "benchmark" / "benchmark_questions.json"]:
        h.update(f.read_bytes())
    return h.hexdigest()[:16]


def run_pytest(root: Path, out_xml: Path) -> list[dict]:
    cmd = [sys.executable, "-m", "pytest", "tests", "-q", "-p", "no:cacheprovider", "-W", "ignore", f"--junitxml={out_xml}"]
    env = {**__import__("os").environ, "PKA_PROJECT_ROOT": str(root), "PYTHONPATH": str(root / "src")}
    proc = subprocess.run(cmd, cwd=root, capture_output=True, text=True, env=env, timeout=3600)
    (out_xml.parent / "pytest_output.txt").write_text(proc.stdout[-20000:] + "\n" + proc.stderr[-5000:], encoding="utf-8")
    rows = []
    for tc in ET.parse(out_xml).getroot().iter("testcase"):
        name = f"{tc.get('classname')}::{tc.get('name')}"
        status, detail = "PASS", ""
        for child in tc:
            if child.tag in ("failure", "error"):
                status, detail = "FAIL", (child.get("message") or "")[:300]
            elif child.tag == "skipped":
                status, detail = "SKIP", (child.get("message") or "")[:300]
        module = next((m for pat, m in MODULE_OF_TEST if re.search(pat, name)), "OTHER")
        kind = "e2e" if "end_to_end" in name else ("integration" if "integration" in name else "unit")
        is_mock = bool(re.search(r"mock|injected_backend|llm_path", name))
        rows.append({"module": module, "test": name, "status": status, "detail": detail, "kind": kind, "is_mock": is_mock,
                     "seconds": float(tc.get("time") or 0)})
    return rows


def main(keep_cache: bool = False) -> dict:
    from agents.platform import KnowledgePlatform
    from evaluation import runner as R
    from evaluation.benchmark import load_benchmark
    from intelligence_studio import exporters as X
    from intelligence_studio import generators as G
    from knowledge_graph.graph_export import export_all

    s = load_settings()
    root = s.project_root
    rid = R.run_id()
    reports = s.artifacts_dir / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    # --- reconstruction propre (le cache d'embeddings peut être conservé : il est indexé par texte + modèle)
    for d in ("corpus", "indexes", "knowledge_graph"):
        shutil.rmtree(s.artifacts_dir / d, ignore_errors=True)
    if not keep_cache:
        shutil.rmtree(s.artifacts_dir / "embeddings", ignore_errors=True)
    ooc_file = s.path(s.get("ooc", "model_file"))
    if ooc_file.exists():
        ooc_file.unlink()
    (s.artifacts_dir / "memory.sqlite").unlink(missing_ok=True)
    hw = hardware_report()
    with TIMER.measure("platform_open_total"):
        p = KnowledgePlatform.open(s)
    p.save_indexes()
    bench = load_benchmark(s.benchmark_file, p.store)
    manifest = {"run_id": rid, "code_fingerprint": code_fingerprint(root), "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "hardware": hw, "components": {"embedder": p.status.embedder, "reranker": p.status.reranker, "llm": p.status.llm,
                                               "orchestrator": p.orchestrator.engine}, "index_actions": p.status.index_actions,
                "benchmark_counts": bench["counts"], "config": s.to_dict()}
    write_json(reports / "run_manifest.json", manifest)

    log.info("1/8 inspection du corpus")
    corpus = R.corpus_inspection(p)
    m1_report = read_json(root / "reports" / "processing_report.json", {})
    m2_report = read_json(s.m2_output_dir / "reports" / "module2_report.json", {})
    processing = {"run_id": rid, "corpus_inspection": corpus, "module1_processing_report": m1_report,
                  "module2_summary": {k: m2_report.get(k) for k in ("inputs", "cleaning", "language_detection", "final_strategy",
                                                                    "final_parameters", "final_chunks")},
                  "corpus_after_m2": {"documents": len(p.store.active_documents()), "chunks": len(p.store.ordered_ids()),
                                      "chunks_by_content_type": dict(Counter(c["content_type"] for c in p.store.chunks.values())),
                                      "chunks_by_language": dict(Counter(c["detected_language"] for c in p.store.chunks.values())),
                                      "tokenizer": next(iter(p.store.chunks.values())).get("tokenizer")}}
    write_json(root / "processing_report.json", processing)

    log.info("2/8 calibration hors corpus (calibration → validation) et évaluation")
    ooc = R.calibrate_and_eval_ooc(p, bench)
    log.info("3/8 retrieval")
    ret_df, ret = R.eval_retrieval(p, bench)
    ret_df.to_csv(root / "retrieval_evaluation.csv", index=False)
    ret_df_all, ret_all = R.eval_retrieval(p, bench, ("calibration", "validation", "evaluation"))
    ret_df_all.to_csv(reports / "retrieval_evaluation_all_splits.csv", index=False)
    log.info("4/8 routage et périmètre")
    routing = R.eval_routing(p, bench)
    log.info("5/8 génération et citations (seuil sémantique M11 calibré d'abord)")
    sem_cal = R.calibrate_semantic_threshold(p, bench)
    write_json(reports / "citation_semantic_calibration.json", sem_cal)
    gen_df, gen = R.eval_generation(p, bench)
    gen_df.to_csv(reports / "generation_evaluation.csv", index=False)
    traces = []
    for q, mode, docs in [("Quelle est la différence entre DDP et FSDP ?", "GLOBAL", None),
                          ("Quel est le lien entre NAT et PAT ?", "NOTEBOOK", None),
                          ("Quelle est la seule métrique utilisée par RIP ?", "DOCUMENT", ["doc_017"]),
                          ("Compare les avantages de CNN et RNN selon mes cours.", "GLOBAL", None)]:
        r = p.ask(q, mode, docs, "nb_ipnet" if mode == "NOTEBOOK" else None)
        traces.append({"question": q, "mode": mode, "document_ids": docs, "intent": (r["plan"] or {}).get("intent"),
                       "trace": r["trace"], "answer": r["answer"], "ooc": r["ooc"], "verdict": (r["verification"] or {}).get("verdict"),
                       "citations": [{k: c[k] for k in ("key", "document_id", "chunk_id", "page_number", "slide_number")} for c in r["citations"]]})
    write_json(reports / "agent_traces.json", traces)
    log.info("6/8 graphe + exports + studio")
    graph = R.eval_graph(p)
    exports = export_all(p.kg, s.artifacts_dir / "knowledge_graph")
    sub = p.kg.subgraph_for_documents({"doc_016", "doc_017", "doc_014", "doc_015", "doc_018"}, 50)
    X.graph_html(sub, s.artifacts_dir / "exports" / "kg_ipnet.html", "Knowledge Graph — IPNET")
    X.graph_png(sub, s.artifacts_dir / "exports" / "kg_ipnet.png", "Knowledge Graph — IPNET (concepts les plus mentionnés)")
    guide = G.generate_study_guide(p.store, p.kg, ["doc_017"])
    md = X.study_guide_markdown(guide, "Guide d'étude — OSPF (Chapitre 5)")
    X.write_markdown(md, s.artifacts_dir / "exports" / "study_guide_ospf.md")
    X.markdown_to_docx(md, s.artifacts_dir / "exports" / "study_guide_ospf.docx")
    X.markdown_to_pdf(md, s.artifacts_dir / "exports" / "study_guide_ospf.pdf")
    studio = {"quiz_cloud": G.generate_quiz(p.store, p.kg, ["doc_001", "doc_002", "doc_003"], 9),
              "quiz_algo_hard": G.generate_quiz(p.store, p.kg, ["doc_020", "doc_022", "doc_024", "doc_026"], 6, difficulty="hard"),
              "flashcards_llm": G.generate_flashcards(p.store, p.kg, ["doc_010", "doc_011"]),
              "summary_ospf": G.summarize(p.store, ["doc_017"], "document", 5),
              "summary_sections_rip": G.summarize(p.store, ["doc_016"], "section", 2),
              "summary_multi_cloud": G.summarize(p.store, ["doc_002", "doc_003"], "multi", 6),
              "comparison_rip_ospf": G.compare_documents(p.store, p.kg, ["doc_016", "doc_017"]), "study_guide_ospf": guide}
    write_json(s.artifacts_dir / "exports" / "studio_outputs.json", studio)
    studio_stats = {"quiz_items": sum(len(studio[k]["items"]) for k in ("quiz_cloud", "quiz_algo_hard")),
                    "quiz_all_checks_pass": all(studio[k]["all_checks_pass"] for k in ("quiz_cloud", "quiz_algo_hard")),
                    "flashcards": studio["flashcards_llm"]["n_cards"], "summary_sentences": len(studio["summary_ospf"]["parts"][0]["sentences"]),
                    "comparison_common_concepts": len(studio["comparison_rip_ospf"]["common_concepts"]),
                    "all_sources_exist": all(i["source"]["chunk_id"] in p.store.chunks for k in ("quiz_cloud", "quiz_algo_hard") for i in studio[k]["items"])}
    write_json(root / "knowledge_graph_report.json", {"run_id": rid, **graph, "exports": exports})
    log.info("7/8 scénarios bout en bout")
    e2e = R.run_e2e(p, bench, s.artifacts_dir / "e2e_work")
    write_json(reports / "e2e_results.json", e2e)
    perf = R.performance_report(p)
    log.info("8/8 tests pytest")
    tests = run_pytest(root, reports / "pytest_junit.xml")
    summary_tests = {}
    for r in tests:
        summary_tests.setdefault(r["module"], Counter())[r["status"]] += 1
    checks = [{"module": "M6", "check": k, "status": "PASS" if v["ok"] else "FAIL", "detail": v["detail"]} for k, v in graph["checks"].items()]
    checks += [{"module": "M3", "check": "embedder_bge_m3", "status": "WARN" if p.status.embedder.get("is_fallback") else "PASS",
                "detail": f"chargé : {p.status.embedder.get('loaded')} ; erreur bge-m3 : {p.status.embedder.get('error')}"},
               {"module": "M5", "check": "cross_encoder_bge_reranker", "status": "WARN" if p.status.reranker.get("is_fallback") else "PASS",
                "detail": f"chargé : {p.status.reranker.get('loaded')}"},
               {"module": "M10", "check": "llm_generation", "status": "WARN" if p.status.llm.get("is_fallback") else "PASS",
                "detail": f"chargé : {p.status.llm.get('loaded')} ; {p.status.llm.get('errors')}"},
               {"module": "M1", "check": "deepseek_ocr", "status": "PASS" if corpus["ocr_executed"] else "SKIP",
                "detail": (f"OCR exécuté : {m1_report.get('ocr_operations_executed')} opérations, {m1_report.get('ocr_operations_success')} réussies, "
                           f"{m1_report.get('characters_ocr')} caractères") if corpus["ocr_executed"] else
                          "OCR non exécuté dans cet environnement (pas de GPU / modèle inaccessible)"},
               {"module": "M11", "check": "seuil_semantique_calibre", "status": sem_cal["status"], "detail": json.dumps(sem_cal)[:300]},
               {"module": "M6", "check": "neo4j_real", "status": graph["neo4j"]["status"], "detail": graph["neo4j"].get("detail", "")},
               {"module": "M7", "check": "scope_no_leak", "status": "PASS" if not routing["scope_violations"] and routing["orchestrator_document_mode"]["violations"] == 0 else "FAIL",
                "detail": f"{sum(routing['scope_checks'].values())} contrôles + {routing['orchestrator_document_mode']['runs']} exécutions d'agents"}]
    module_results = {"run_id": rid, "code_fingerprint": manifest["code_fingerprint"],
                      "summary_by_module": {m: dict(c) for m, c in sorted(summary_tests.items())},
                      "totals": dict(Counter(r["status"] for r in tests)), "tests": tests, "component_checks": checks,
                      "e2e": e2e, "note": "SKIP ≠ PASS. Les tests marqués is_mock=true valident un contrat, pas un service réel."}
    write_json(root / "module_test_results.json", module_results)
    evaluation = {"run_id": rid, "code_fingerprint": manifest["code_fingerprint"], "components": manifest["components"],
                  "benchmark": bench["counts"], "retrieval_evaluation_split": ret, "retrieval_all_splits": {"aggregate": ret_all["aggregate"]},
                  "out_of_corpus": ooc, "routing": {k: v for k, v in routing.items() if k != "orchestrator_document_mode"},
                  "routing_orchestrator_document_mode": {k: v for k, v in routing["orchestrator_document_mode"].items() if k != "details"},
                  "generation": gen, "citation_semantic_calibration": sem_cal, "graph": {"nodes": graph["networkx"]["nodes"], "edges": graph["networkx"]["edges"],
                                               "checks_passed": sum(v["ok"] for v in graph["checks"].values()), "checks_total": len(graph["checks"]),
                                               "neo4j": graph["neo4j"]["status"]},
                  "studio": studio_stats, "e2e": {r["scenario"]: r["status"] for r in e2e}, "performance": perf,
                  "total_runtime_s": round(time.time() - t_start, 1)}
    write_json(root / "evaluation_summary.json", evaluation)
    write_json(reports / "routing_details.json", routing)
    log.info("Terminé en %.1f s (run %s)", time.time() - t_start, rid)
    return evaluation


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep-cache", action="store_true")
    main(ap.parse_args().keep_cache)
