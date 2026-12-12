"""Préparation de la démo (À LANCER UNE FOIS, avant `start_demo.bat`) :

1. importe les résultats réels du run Kaggle (M1 + M2 avec DeepSeek-OCR) ;
2. calcule les embeddings bge-m3 des 636 chunks, les index FAISS/BM25 et le knowledge graph (sur le PC) ;
3. calibre le détecteur « hors corpus » sur le benchmark (calibration → validation → évaluation), comme sur Kaggle,
   avec les modèles du PC ; écrit artifacts/reports/local_calibration.json ;
4. synchronise Neo4j si NEO4J_URI / NEO4J_USERNAME / NEO4J_PASSWORD sont définis.

Pendant cette étape le reranker peut utiliser le GPU (Ollama n'est pas encore sollicité) : `--reranker-device auto`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("PKA_PROJECT_ROOT", str(ROOT))


def main() -> int:
    from webapp.server import _load_dotenv
    _load_dotenv(ROOT / ".env")
    ap = argparse.ArgumentParser()
    ap.add_argument("--reranker-device", default="auto", help="auto | cpu | cuda (calibration plus rapide sur GPU)")
    ap.add_argument("--skip-calibration", action="store_true")
    ap.add_argument("--no-llm", action="store_true", help="ne pas contacter Ollama pendant la préparation")
    a = ap.parse_args()
    os.environ["PKA_RERANKER__DEVICE"] = a.reranker_device
    from agents.platform import KnowledgePlatform
    from core.config import load_settings
    from core.io import write_json
    from core.resources import hardware_report
    from evaluation import runner as R
    from evaluation.benchmark import load_benchmark
    from webapp.kaggle_import import import_kaggle_results

    t0 = time.time()
    hw = hardware_report()
    print("== Matériel :", json.dumps({k: hw.get(k) for k in ("python", "cuda_available", "gpus", "ram_total_gb")}, ensure_ascii=False))
    print("== 1/4 Import des résultats Kaggle :", import_kaggle_results(ROOT))
    s = load_settings(ROOT / "configs" / "config.yaml", ROOT)
    print("== 2/4 Embeddings bge-m3, index FAISS/BM25, knowledge graph (quelques minutes la première fois)…")
    p = KnowledgePlatform.open(s, load_llm_backend=not a.no_llm)
    for k in ("embedder", "reranker", "llm"):
        st = getattr(p.status, k)
        print(f"   {k:9s}: {st.get('loaded')}  device={st.get('device')}  fallback={st.get('is_fallback')}  {st.get('error') or st.get('errors') or ''}")
    print("   index :", "; ".join(p.status.index_actions))
    print("   graphe :", {k: v for k, v in p.kg.stats().items() if k in ("nodes", "edges")})
    report = {"at": time.strftime("%Y-%m-%d %H:%M:%S"), "hardware": hw,
              "components": {k: getattr(p.status, k) for k in ("embedder", "reranker", "llm")}, "index_actions": p.status.index_actions}
    if not a.skip_calibration:
        print("== 3/4 Calibration du détecteur hors corpus (benchmark : calibration → validation → évaluation)…")
        bench = load_benchmark(s.benchmark_file, p.store)
        ooc = R.calibrate_and_eval_ooc(p, bench)
        report["ooc"] = ooc
        ev = ooc["evaluation"]
        print(f"   seuil={ooc['calibration'].get('threshold'):.3f}  exactitude équilibrée (évaluation)={ev['balanced_accuracy']}  "
              f"refus hors corpus={ev['ooc_rejection_rate']}  acceptation dans le corpus={ev['in_corpus_acceptance_rate']}")
    else:
        print("== 3/4 Calibration ignorée (--skip-calibration)")
    print("== 4/4 Neo4j :", end=" ")
    res = p.sync_neo4j(None)
    print(res.get("status"), res.get("detail") or res.get("counts"))
    report["neo4j"] = {k: v for k, v in res.items() if k != "verify"}
    if res.get("status") in ("PASS", "WARN"):
        write_json(s.artifacts_dir / "neo4j_sync.json", {"fingerprint": p.kg.fingerprint(), "at": time.time(), "counts": res.get("counts")})
    report["seconds"] = round(time.time() - t0, 1)
    write_json(s.artifacts_dir / "reports" / "local_calibration.json", report)
    print(f"== Préparation terminée en {report['seconds']} s. Lancer maintenant : start_demo.bat")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
