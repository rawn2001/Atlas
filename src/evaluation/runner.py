"""M15 — Exécution des évaluations sur le corpus réel et production des rapports mesurés.

Toutes les valeurs écrites proviennent d'exécutions effectives ; tout composant de repli (embedding LSA, reranker
lexical, génération extractive) est indiqué dans chaque rapport. Un indicateur non mesurable est marqué comme tel.
"""

from __future__ import annotations

import json
import os
import platform as _pf
import re
import shutil
import time
import uuid
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from core.io import get_logger, read_json, write_json
from core.resources import TIMER, hardware_report, rss_gb
from core.status import REGISTRY
from core.text import content_terms, fold
from evaluation.benchmark import load_benchmark
from evaluation.metrics import all_metrics
from processing.chunk_store import Scope

log = get_logger("evaluation")
KS = (1, 3, 5, 10)
INTENT_EXPECTED = {"definition": {"definition"}, "fact": {"fact", "definition"}, "explanation": {"explanation", "analytical"},
                   "comparison": {"comparison"}}


def run_id() -> str:
    return time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]


# =============================================================================== corpus
def corpus_inspection(platform) -> dict:
    s, store = platform.s, platform.store
    docs = read_json(s.m1_kb_dir / "documents" / "documents.json", [])
    manifest = read_json(s.m1_kb_dir / "metadata" / "kb_manifest.json", {})
    tables = [json.loads(l) for l in (s.m1_kb_dir / "tables" / "tables.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()] \
        if (s.m1_kb_dir / "tables" / "tables.jsonl").exists() else []
    arabic = re.compile(r"[؀-ۿ]")
    formula = re.compile(r"(\b[a-zA-Z]\s*[=←]\s*[\w(]|[∑√∫≤≥≠±×÷^]|n\(n-1\)|\bO\(n)")
    rows = []
    for d in docs:
        did = d["document_id"]
        chunks = [c for c in store.chunks.values() if c["document_id"] == did]
        chars = Counter()
        for c in chunks:
            chars[c.get("detected_language") or "unknown"] += len(c["chunk_text"])
        tot = sum(chars.values()) or 1
        text = " ".join(c["chunk_text"] for c in chunks)
        rows.append({"document_id": did, "file_name": d.get("file_name"), "relative_path": d.get("original_relative_path"),
                     "domain": store.documents[did]["domain"], "file_type": d.get("file_extension"),
                     "size_kb": round((d.get("file_size") or 0) / 1024, 1), "pages": d.get("total_pages"), "slides": d.get("total_slides"),
                     "docx_paragraphs": d.get("total_paragraphs"), "tables": d.get("total_tables"), "images": d.get("total_images"),
                     "native_characters": d.get("native_characters"), "ocr_characters": d.get("ocr_characters"),
                     "requires_ocr_per_m1": d.get("requires_ocr"), "extraction_status": d.get("extraction_status"),
                     "chunks": len(chunks), "language_main": max(chars, key=chars.get) if chars else None,
                     "language_share": {k: round(v / tot, 3) for k, v in chars.most_common()},
                     "arabic_characters": len(arabic.findall(text)), "formula_like_lines": len(formula.findall(text)),
                     "chars_per_unit": round((d.get("native_characters") or 0) / max(1, (d.get("total_pages") or d.get("total_slides") or d.get("total_sections") or 1)), 1)})
    df = pd.DataFrame(rows)
    lang_chars = Counter()
    for c in store.chunks.values():
        lang_chars[c.get("detected_language") or "unknown"] += len(c["chunk_text"])
    tot = sum(lang_chars.values()) or 1
    problems = []
    for r in rows:
        if r["chars_per_unit"] < 150 and (r["slides"] or r["pages"]):
            problems.append(f"{r['document_id']} {r['file_name']} : {r['chars_per_unit']} caractères natifs par page/diapo → contenu surtout en images (OCR nécessaire)")
    return {"n_documents": len(rows), "by_type": dict(Counter(r["file_type"] for r in rows)),
            "by_domain": dict(Counter(r["domain"] for r in rows)), "total_size_mb": round(df["size_kb"].sum() / 1024, 1),
            "total_pages_pdf": int(df["pages"].fillna(0).sum()), "total_slides_pptx": int(df["slides"].fillna(0).sum()),
            "total_paragraphs_docx": int(df["docx_paragraphs"].fillna(0).sum()), "total_tables": int(df["tables"].fillna(0).sum()),
            "total_images": int(df["images"].fillna(0).sum()), "arabic_documents": int((df["arabic_characters"] > 0).sum()),
            "language_share_by_characters": {k: round(v / tot, 3) for k, v in lang_chars.most_common()},
            "documents_by_main_language": dict(Counter(r["language_main"] for r in rows)),
            "ocr_executed": bool(manifest.get("n_ocr_results") or manifest.get("n_segments_ocr")), "m1_manifest_counts": {k: manifest.get(k) for k in
            ("n_documents", "n_segments", "n_segments_native", "n_segments_ocr", "n_tables_native", "n_tables_ocr", "n_images", "n_ocr_results")},
            "native_tables_m1": len([t for t in tables if t.get("extraction_method") == "native"]),
            "extraction_quality_problems": problems, "documents": rows}


# =============================================================================== retrieval
def eval_retrieval(platform, bench: dict, splits=("evaluation",)) -> tuple[pd.DataFrame, dict]:
    rows = []
    for q in bench["questions"]:
        if q["split"] not in splits:
            continue
        rel = set(q["relevant_chunk_ids"])
        for method in ("bm25", "dense", "hybrid", "hybrid_neighbors"):
            t0 = time.perf_counter()
            hits = platform.retriever.search(q["question"], Scope(), 10, method)
            dt = time.perf_counter() - t0
            rows.append({"id": q["id"], "domain": q["domain"], "lang": q["lang"], "split": q["split"], "method": method,
                         "seconds": dt, **all_metrics(rel, [h.chunk_id for h in hits], KS)})
        # hybride + reranking (M5) : avant/après sur les mêmes 30 candidats
        cands = platform.retriever.search(q["question"], Scope(), 30, "hybrid")
        t0 = time.perf_counter()
        rr = platform.reranker.rerank(q["question"], [(h.chunk_id, platform.store.text_of(h.chunk_id, "chunk_text")) for h in cands])
        rows.append({"id": q["id"], "domain": q["domain"], "lang": q["lang"], "split": q["split"], "method": "hybrid+rerank",
                     "seconds": time.perf_counter() - t0, **all_metrics(rel, [c for c, _ in rr], KS)})
    df = pd.DataFrame(rows)
    cols = ["MRR"] + [f"{m}@{k}" for m in ("Recall", "Hit", "Precision", "nDCG") for k in KS]
    agg = df.groupby("method")[cols].mean().round(4)
    agg["n_questions"] = df.groupby("method").size()
    agg["mean_latency_ms"] = (df.groupby("method")["seconds"].mean() * 1000).round(2)
    by_lang = df.groupby(["method", "lang"])["Hit@5"].mean().unstack().round(4)
    by_domain = df.groupby(["method", "domain"])["Hit@5"].mean().unstack().round(4)
    return df, {"aggregate": agg.reset_index().to_dict(orient="records"), "hit5_by_language": by_lang.reset_index().to_dict(orient="records"),
                "hit5_by_domain": by_domain.reset_index().to_dict(orient="records"),
                "embedder": platform.status.embedder, "reranker": platform.status.reranker}


# =============================================================================== hors corpus
def _ooc_features(platform, question: str) -> dict:
    plan = platform.router.plan(question)
    cands, _ = platform.multi_retrieve(plan, Scope())
    _, info = platform.rerank_and_check(question, cands, plan.top_k)
    return info["features"]


def calibrate_and_eval_ooc(platform, bench: dict) -> dict:
    from reranking.ooc import OOCDetector
    data = defaultdict(lambda: ([], []))
    for q in bench["questions"]:
        X, y = data[q["split"]]
        X.append(_ooc_features(platform, q["question"]))
        y.append(1)
    for q in bench["out_of_corpus"]:
        X, y = data[q["split"]]
        X.append(_ooc_features(platform, q["question"]))
        y.append(0)
    det = OOCDetector()
    info = det.fit(*data["calibration"], *data["validation"])
    det.save(platform.s.path(platform.s.get("ooc", "model_file")))
    platform.ooc = det
    platform.status.ooc = {"calibrated": True, **info}
    Xe, ye = data["evaluation"]
    pred = [int(det.prob_in_corpus(f) >= det.threshold) for f in Xe]
    tp = sum(p == 1 and y == 1 for p, y in zip(pred, ye))
    tn = sum(p == 0 and y == 0 for p, y in zip(pred, ye))
    fp = sum(p == 1 and y == 0 for p, y in zip(pred, ye))
    fn = sum(p == 0 and y == 1 for p, y in zip(pred, ye))
    # référence naïve : seuil sur la seule similarité dense (même protocole) pour montrer pourquoi on ne s'en contente pas
    dense_cal = [f["dense_top"] for f in data["validation"][0]]
    best = max(((th, np.mean([(d >= th) == bool(y) for d, y in zip(dense_cal, data["validation"][1])])) for th in np.linspace(0, 1, 101)), key=lambda x: x[1])
    naive = [int(f["dense_top"] >= best[0]) for f in Xe]
    naive_bal = (sum(p == 1 and y == 1 for p, y in zip(naive, ye)) / max(1, sum(ye)) + sum(p == 0 and y == 0 for p, y in zip(naive, ye)) / max(1, len(ye) - sum(ye))) / 2
    return {"calibration": info, "evaluation": {"n_in_corpus": sum(ye), "n_out_of_corpus": len(ye) - sum(ye), "true_accept": tp, "true_reject": tn,
            "false_accept_ooc": fp, "false_reject_in_corpus": fn, "ooc_rejection_rate": round(tn / max(1, tn + fp), 4),
            "in_corpus_acceptance_rate": round(tp / max(1, tp + fn), 4), "balanced_accuracy": round((tp / max(1, tp + fn) + tn / max(1, tn + fp)) / 2, 4)},
            "baseline_dense_threshold_only": {"threshold": round(float(best[0]), 3), "balanced_accuracy_eval": round(float(naive_bal), 4)}}


# =============================================================================== routage / périmètre
def eval_routing(platform, bench: dict) -> dict:
    store = platform.store
    res = {"intent": [], "scope_violations": defaultdict(int), "scope_checks": defaultdict(int)}
    for q in bench["questions"]:
        a = platform.router.plan(q["question"])
        exp = INTENT_EXPECTED.get(q["qtype"])
        if exp:
            res["intent"].append({"id": q["id"], "qtype": q["qtype"], "predicted": a.intent, "ok": a.intent in exp})
    docs = store.active_documents()
    rng = np.random.default_rng(0)
    for q in [x for x in bench["questions"] if x["split"] == "evaluation"]:
        target = q["doc_ids"][0]
        other = docs[int(rng.integers(len(docs)))]
        for mode, ids in (("DOCUMENT", [target]), ("DOCUMENT", [other]), ("SELECTED_DOCUMENTS", q["doc_ids"]),
                          ("NOTEBOOK", None)):
            nb = f"nb_{store.documents[target]['domain']}" if mode == "NOTEBOOK" else None
            scope = platform.router.resolve_scope(mode, ids, nb)
            allowed_docs = set(scope.document_ids)
            hits = platform.retriever.search(q["question"], scope, 10, "hybrid_neighbors")
            exp = platform.kg.expand_chunks([h.chunk_id for h in hits[:3]], allowed_docs, 4)
            ctx = platform.context_builder.build(q["question"], scope, [(h.chunk_id, h.score, "retrieval") for h in hits])
            leaked = [h.chunk_id for h in hits if store.chunks[h.chunk_id]["document_id"] not in allowed_docs]
            leaked += [x["chunk_id"] for x in exp if store.chunks[x["chunk_id"]]["document_id"] not in allowed_docs]
            leaked += [e.chunk_id for e in ctx.evidence if e.document_id not in allowed_docs]
            res["scope_checks"][mode] += 1
            if leaked:
                res["scope_violations"][mode] += 1
    # orchestrateur complet (agents) en mode DOCUMENT, y compris quand le document ne contient pas la réponse
    orch = []
    for q in [x for x in bench["questions"] if x["split"] == "evaluation"][:12]:
        other = next(d for d in docs if d not in q["doc_ids"])
        for d in (q["doc_ids"][0], other):
            r = platform.ask(q["question"], "DOCUMENT", [d])
            cited_docs = {c["document_id"] for c in r["citations"]}
            orch.append({"id": q["id"], "doc": d, "contains_answer": d in q["doc_ids"], "refused": r["answer"]["refused"],
                         "violations": len(cited_docs - {d}) + sum(e["document_id"] != d for e in r["evidence"])})
    acc = np.mean([x["ok"] for x in res["intent"]]) if res["intent"] else None
    return {"intent_accuracy": round(float(acc), 4) if acc is not None else None, "intent_n": len(res["intent"]),
            "intent_confusions": [x for x in res["intent"] if not x["ok"]],
            "scope_checks": dict(res["scope_checks"]), "scope_violations": dict(res["scope_violations"]),
            "scope_routing_accuracy": {m: round(1 - res["scope_violations"].get(m, 0) / n, 4) for m, n in res["scope_checks"].items()},
            "orchestrator_document_mode": {"runs": len(orch), "violations": sum(x["violations"] for x in orch),
                                           "refusal_when_document_lacks_answer": round(np.mean([x["refused"] for x in orch if not x["contains_answer"]]), 4),
                                           "answered_when_document_has_answer": round(np.mean([not x["refused"] for x in orch if x["contains_answer"]]), 4),
                                           "details": orch}}


# =============================================================================== seuil sémantique M11
def calibrate_semantic_threshold(platform, bench: dict, seed: int = 0) -> dict:
    """Seuil cosinus (bge-m3) du vérificateur M11, choisi sur le jeu de CALIBRATION :
    positifs = (réponse attendue, phrases de ses passages de référence) ; négatifs = (réponse attendue, phrases de
    passages d'autres documents). Le seuil maximise l'exactitude équilibrée ; il est rapporté puis vérifié sur VALIDATION."""
    v = platform.verifier
    if v.embedder is None:
        return {"status": "SKIP", "detail": "aucun embedder neuronal : contrôle lexical seul", "threshold": None}
    rng = np.random.default_rng(seed)
    ids = platform.store.ordered_ids()

    def pairs(split):
        P, N = [], []
        for q in [x for x in bench["questions"] if x["split"] == split and x.get("expected_answer")]:
            pos = {c: platform.store.chunks[c]["chunk_text"] for c in q["relevant_chunk_ids"][:3]}
            others = [c for c in ids if platform.store.chunks[c]["document_id"] not in q["doc_ids"]]
            neg = {c: platform.store.chunks[c]["chunk_text"] for c in rng.choice(others, 3, replace=False)}
            sp, sn = v._semantic([q["expected_answer"]], pos), v._semantic([q["expected_answer"]], neg)
            P.append(max(sp[0].values()))
            N += list(sn[0].values())
        return P, N

    Pc, Nc = pairs("calibration")
    best = max(((th, (np.mean([p >= th for p in Pc]) + np.mean([n < th for n in Nc])) / 2) for th in np.linspace(0.4, 0.95, 111)),
               key=lambda x: (x[1], x[0]))
    Pv, Nv = pairs("validation")
    th = float(round(best[0], 3))
    val = (np.mean([p >= th for p in Pv]) + np.mean([n < th for n in Nv])) / 2
    v.sem_th = th
    return {"status": "PASS" if val >= 0.8 else "WARN", "threshold": th, "calibration_balanced_accuracy": round(float(best[1]), 4),
            "validation_balanced_accuracy": round(float(val), 4), "n_pos_cal": len(Pc), "n_neg_cal": len(Nc),
            "pos_median": round(float(np.median(Pc)), 3), "neg_median": round(float(np.median(Nc)), 3), "model": platform.embedder.name}


# =============================================================================== génération + citations
def eval_generation(platform, bench: dict) -> tuple[pd.DataFrame, dict]:
    rows = []
    for q in [x for x in bench["questions"] if x["split"] == "evaluation"]:
        r = platform.ask(q["question"])
        a, v = r["answer"], r["verification"] or {}
        rel, rel_docs = set(q["relevant_chunk_ids"]), set(q["doc_ids"])
        cited = [c["chunk_id"] for c in r["citations"]]
        text = fold(a["text"])
        kws = [fold(k) for k in q.get("keywords", [])]
        rows.append({"id": q["id"], "domain": q["domain"], "lang": q["lang"], "qtype": q["qtype"], "refused": a["refused"],
                     "n_citations": len(cited), "citation_chunk_precision": (sum(c in rel for c in cited) / len(cited)) if cited else None,
                     "citation_document_precision": (sum(platform.store.chunks[c]["document_id"] in rel_docs for c in cited) / len(cited)) if cited else None,
                     "citation_errors": len(v.get("citation_errors", [])), "faithfulness_supported_ratio": v.get("supported_ratio"),
                     "verdict": v.get("verdict"), "keyword_recall": (sum(k in text for k in kws) / len(kws)) if kws else None,
                     "answer_relevance_any_keyword": float(any(k in text for k in kws)) if kws else None,
                     "language_match": None if a["is_fallback"] else (a["language"] == q["lang"]),
                     "draft_withheld": (a.get("draft_withheld") or "")[:600],
                     "claims_supported": sum(c["status"] == "supported" for c in v.get("claims", [])),
                     "claims_total": len(v.get("claims", [])),
                     "backend": a["backend"], "seconds": r["seconds"]})
    ooc_rows = []
    for q in [x for x in bench["out_of_corpus"] if x["split"] == "evaluation"]:
        r = platform.ask(q["question"])
        ooc_rows.append({"id": q["id"], "refused": r["answer"]["refused"], "p_in_corpus": (r["ooc"] or {}).get("p_in_corpus")})
    df = pd.DataFrame(rows)
    ans = df[~df.refused]
    summary = {"n_questions": len(df), "answered_rate": round(1 - df.refused.mean(), 4),
               "faithfulness_mean_supported_ratio": round(ans.faithfulness_supported_ratio.mean(), 4) if len(ans) else None,
               "citation_chunk_precision": round(ans.citation_chunk_precision.mean(), 4) if len(ans) else None,
               "citation_document_precision": round(ans.citation_document_precision.mean(), 4) if len(ans) else None,
               "citation_errors_total": int(df.citation_errors.sum()),
               "answer_relevance_any_keyword": round(ans.answer_relevance_any_keyword.mean(), 4) if len(ans) else None,
               "completeness_keyword_recall": round(ans.keyword_recall.mean(), 4) if len(ans) else None,
               "verdicts": dict(Counter(df.verdict.fillna("none"))), "backend": df.backend.iloc[0] if len(df) else None,
               "generation_is_fallback": bool(platform.status.llm.get("is_fallback")),
               "ooc_refusal_rate_end_to_end": round(float(np.mean([x["refused"] for x in ooc_rows])), 4) if ooc_rows else None,
               "ooc_details": ooc_rows, "mean_latency_s": round(df.seconds.mean(), 3) if len(df) else None,
               "notes": ["Métriques déterministes : faithfulness = part des affirmations soutenues lexicalement par les sources citées (M11) ; "
                         "pertinence/complétude = présence des mots-clés de la réponse attendue ; aucun LLM-juge.",
                         "language_match non mesurable en mode extractif (les extraits restent dans leur langue d'origine)."]}
    return df, summary


# =============================================================================== graphe
def eval_graph(platform) -> dict:
    from knowledge_graph.graph_tests import validate_graph
    st = platform.kg.stats()
    checks = validate_graph(platform.kg, platform.store)
    return {"networkx": {k: v for k, v in st.items() if k not in ("config",)},
            "checks": {k: {"ok": ok, "detail": d} for k, (ok, d) in checks.items()},
            "neo4j": platform.sync_neo4j(None) if platform.kg is not None else {"status": "SKIP"},
            "note": "Statistiques NetworkX mesurées localement ; les statistiques Neo4j ne figurent que si une connexion réelle a eu lieu."}


# =============================================================================== bout en bout
def _isolated_platform(settings, exclude_doc: str, root: Path):
    """Projet isolé (copie) dont le corpus de départ EXCLUT `exclude_doc`, pour tester l'ajout réel de ce fichier."""
    from agents.platform import KnowledgePlatform
    from core.config import load_settings
    if root.exists():
        shutil.rmtree(root)
    (root / "data" / "knowledge_base" / "documents").mkdir(parents=True)
    (root / "configs").mkdir()
    shutil.copy2(settings.project_root / "configs" / "config.yaml", root / "configs" / "config.yaml")
    os.symlink(settings.project_root / "src", root / "src")
    docs = [d for d in read_json(settings.m1_kb_dir / "documents" / "documents.json") if d["document_id"] != exclude_doc]
    write_json(root / "data" / "knowledge_base" / "documents" / "documents.json", docs)
    m2 = root / "m2" / "chunks"
    m2.mkdir(parents=True)
    with open(settings.final_chunks_file, encoding="utf-8") as fi, open(m2 / "final_chunks.jsonl", "w", encoding="utf-8") as fo:
        for line in fi:
            if line.strip() and json.loads(line)["document_id"] != exclude_doc:
                fo.write(line)
    os.environ["PKA_M2_OUTPUT_DIR"] = str(root / "m2")
    try:
        s2 = load_settings(project_root=root)
        s2.raw["paths"]["project_root"] = str(root)
        # embeddings en cache partagé (même modèle) ; le modèle hors corpus calibré est réutilisé
        s2.raw["paths"]["artifacts_dir"] = str(root / "artifacts")
        ooc_src = settings.path(settings.get("ooc", "model_file"))
        if ooc_src.exists():
            (root / "artifacts" / "reports").mkdir(parents=True, exist_ok=True)
            shutil.copy2(ooc_src, root / "artifacts" / "reports" / ooc_src.name)
        lsa = settings.artifacts_dir / "embeddings" / "lsa_fallback.joblib"
        if lsa.exists():
            (root / "artifacts" / "embeddings").mkdir(parents=True, exist_ok=True)
            shutil.copy2(lsa, root / "artifacts" / "embeddings" / lsa.name)
        return KnowledgePlatform.open(s2), s2
    finally:
        os.environ.pop("PKA_M2_OUTPUT_DIR", None)


def run_e2e(platform, bench: dict, work_root: Path) -> list[dict]:
    from agents.platform import KnowledgePlatform
    from intelligence_studio.generators import compare_documents
    out = []

    def rec(name, status, detail, **extra):
        out.append({"scenario": name, "status": status, "detail": detail, **extra})
        REGISTRY.add("E2E", name, status, detail, kind="e2e")

    q = next(x for x in bench["questions"] if x["id"] == "cl01")
    r = platform.ask(q["question"])
    ok = not r["answer"]["refused"] and any(c["chunk_id"] in q["relevant_chunk_ids"] for c in r["citations"])
    rec("1_question_tous_documents", "PASS" if ok else "FAIL", f"citations={[c['chunk_id'] for c in r['citations']]}", answer=r["answer"]["text"][:400])
    q = next(x for x in bench["questions"] if x["id"] == "nt03")
    r = platform.ask(q["question"], "DOCUMENT", ["doc_016"])
    docs_cited = {c["document_id"] for c in r["citations"]}
    ok = not r["answer"]["refused"] and docs_cited == {"doc_016"} and all(e["document_id"] == "doc_016" for e in r["evidence"])
    rec("2_question_document_specifique", "PASS" if ok else "FAIL", f"documents cités={docs_cited}", answer=r["answer"]["text"][:400])
    r = platform.ask("Compare RIP et OSPF", "SELECTED_DOCUMENTS", ["doc_016", "doc_017"])
    cmp_ = compare_documents(platform.store, platform.kg, ["doc_016", "doc_017"])
    docs_cited = {c["document_id"] for c in r["citations"]}
    ok = not r["answer"]["refused"] and docs_cited <= {"doc_016", "doc_017"} and len(cmp_["comparison_table"]) > 0
    rec("3_comparaison_deux_documents", "PASS" if ok else "FAIL", f"documents cités={sorted(docs_cited)}, concepts communs={cmp_['common_concepts'][:5]}",
        answer=r["answer"]["text"][:600])
    oc = [platform.ask(x["question"])["answer"]["refused"] for x in bench["out_of_corpus"] if x["split"] == "evaluation"]
    cnn = platform.ask("Compare les avantages de CNN et RNN selon mes cours.")
    rate = float(np.mean(oc))
    rec("4_question_hors_corpus", "PASS" if rate >= 0.8 else ("WARN" if rate >= 0.5 else "FAIL"),
        f"refus {sum(oc)}/{len(oc)} questions hors corpus (évaluation) ; « CNN vs RNN » : refusée={cnn['answer']['refused']}, "
        f"objets absents signalés={(cnn['ooc'] or {}).get('missing_targets')}")
    sid = platform.memory.new_session("e2e")
    t1 = platform.ask("Explique DDP", session_id=sid)
    t2 = platform.ask("Quels sont ses avantages ?", session_id=sid)
    t3 = platform.ask("Compare-le avec FSDP", session_id=sid)
    ok = ("DDP" in t2["resolved_question"] and "DDP" in t3["resolved_question"] and "FSDP" in t3["resolved_question"]
          and not t3["answer"]["refused"])
    rec("5_question_de_suivi", "PASS" if ok else "FAIL", f"T2 résolue : « {t2['resolved_question']} » ; T3 résolue : « {t3['resolved_question']} »")
    # 6 + 7 : ajout réel d'un document du dataset dans un projet isolé, puis redémarrage
    try:
        excl = "doc_025"
        src_file = Path(platform.store.documents[excl].get("original_relative_path") or "")
        src_file = next(Path("/kaggle/input").rglob(src_file.name), None) if src_file.name else None
        src_file = src_file or Path(read_json(platform.s.m1_kb_dir / "documents" / "documents.json")[24]["file_path"])
        iso, s2 = _isolated_platform(platform.s, excl, work_root / "e2e_new_document")
        n_before, old_ids = len(iso.store.active_documents()), set(iso.store.active_documents())
        q_old = iso.ask("Quelle est la seule métrique utilisée par RIP ?", "DOCUMENT", ["doc_016"])
        t0 = time.perf_counter()
        add = iso.add_document(src_file)
        add_again = iso.add_document(src_file)
        new_id = add["document_id"]
        r = iso.ask("Que peuvent contenir les champs d'un enregistrement ?", "DOCUMENT", [new_id])
        cited = {c["document_id"] for c in r["citations"]}
        still = iso.ask("Quelle est la seule métrique utilisée par RIP ?", "DOCUMENT", ["doc_016"])
        ok = (add["status"] == "added" and add_again["status"] == "already_present" and len(iso.store.active_documents()) == n_before + 1
              and old_ids <= set(iso.store.active_documents()) and cited == {new_id} and not still["answer"]["refused"])
        rec("6_ajout_nouveau_document", "PASS" if ok else "FAIL",
            f"{src_file.name} → {new_id} ({add['chunks']} chunks, {add['seconds']} s, M1+M2 {add.get('timings')}), ré-import = {add_again['status']}, "
            f"documents {n_before}→{len(iso.store.active_documents())}, citations nouvelle question={sorted(cited)}, ancienne question toujours servie={not still['answer']['refused']}",
            answer=r["answer"]["text"][:400])
        os.environ["PKA_M2_OUTPUT_DIR"] = str(work_root / "e2e_new_document" / "m2")
        try:
            iso2 = KnowledgePlatform.open(s2)
        finally:
            os.environ.pop("PKA_M2_OUTPUT_DIR", None)
        r2 = iso2.ask("Que peuvent contenir les champs d'un enregistrement ?", "DOCUMENT", [new_id])
        same = [c["chunk_id"] for c in r2["citations"]] == [c["chunk_id"] for c in r["citations"]]
        reloaded = all("rechargé" in a for a in iso2.status.index_actions if a.split(":")[0] in ("faiss", "bm25", "graphe"))
        ok = new_id in iso2.store.active_documents() and same and reloaded
        rec("7_recherche_apres_redemarrage", "PASS" if ok else "FAIL", f"index au redémarrage : {iso2.status.index_actions} ; mêmes citations : {same}")
    except Exception as exc:
        log.exception("scénarios 6/7")
        rec("6_ajout_nouveau_document", "FAIL", f"{type(exc).__name__}: {exc}")
        rec("7_recherche_apres_redemarrage", "SKIP", "dépend du scénario 6")
    neo = platform.sync_neo4j(None)
    rec("8_import_reel_neo4j", neo["status"], neo.get("detail") or json.dumps(neo.get("verify", {}))[:300])
    return out


# =============================================================================== performance
def performance_report(platform) -> dict:
    def size(p: Path) -> float:
        p = Path(p)
        if p.is_file():
            return round(p.stat().st_size / 1024**2, 3)
        return round(sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 1024**2, 3) if p.exists() else 0.0
    a = platform.s.artifacts_dir
    steps = pd.DataFrame(TIMER.records)
    agg = steps.groupby("step")["seconds"].agg(["count", "sum", "mean", "max"]).round(4).reset_index().to_dict(orient="records") if len(steps) else []
    return {"timings": agg, "rss_gb_now": rss_gb(), "vram_peak_gb": max([r.get("vram_peak_gb") or 0 for r in TIMER.records] or [0]) or None,
            "index_sizes_mb": {"faiss": size(a / "indexes" / "faiss"), "bm25": size(a / "indexes" / "bm25.json"),
                               "embeddings_cache": size(a / "embeddings"), "knowledge_graph": size(a / "knowledge_graph")}}
