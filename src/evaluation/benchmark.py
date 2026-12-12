"""M15 — Benchmark de référence : chargement, résolution VÉRIFIÉE des passages, découpage sans fuite.

- Chaque question porte un ou plusieurs extraits verbatim (`evidence`) ; les chunks pertinents sont TOUS les chunks
  des documents attendus qui contiennent un extrait (casse, accents d'apostrophes et espaces normalisés). Une
  question dont aucun extrait n'est retrouvé est exclue et signalée (jamais « devinée »).
- Découpage déterministe stratifié par domaine : calibration (≈ 20 %), validation (≈ 20 %), évaluation (≈ 60 %).
  Les seuils (hors corpus) sont appris sur calibration/validation et mesurés UNIQUEMENT sur évaluation.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from core.io import read_json
from core.text import match_key


def assign_split(i: int) -> str:
    return "calibration" if i % 5 == 0 else ("validation" if i % 5 == 1 else "evaluation")


def load_benchmark(path: Path, store) -> dict:
    raw = read_json(path)
    by_domain: dict[str, list] = defaultdict(list)
    for q in raw["questions"]:
        by_domain[q["domain"]].append(q)
    resolved, unresolved = [], []
    keys = {cid: match_key(c["chunk_text"]) for cid, c in store.chunks.items() if not c.get("deleted")}
    for dom in sorted(by_domain):
        for i, q in enumerate(sorted(by_domain[dom], key=lambda x: x["id"])):
            rel, found = set(), {}
            for ev in q["evidence"]:
                k = match_key(ev)
                hits = {cid for cid, t in keys.items() if store.chunks[cid]["document_id"] in q["doc_ids"] and k in t}
                found[ev] = sorted(hits)
                rel |= hits
            item = {**q, "split": assign_split(i), "relevant_chunk_ids": sorted(rel), "evidence_resolution": found,
                    "relevant_documents": sorted({store.chunks[c]["document_id"] for c in rel})}
            (resolved if rel else unresolved).append(item)
    ooc = [{**q, "split": assign_split(i)} for i, q in enumerate(sorted(raw["out_of_corpus"], key=lambda x: x["id"]))]
    # contrôle : les questions hors corpus ne doivent contenir aucun terme rare présent dans le corpus ? (indicatif)
    return {"questions": resolved, "unresolved": unresolved, "out_of_corpus": ooc,
            "counts": {"in_corpus_resolved": len(resolved), "unresolved": len(unresolved), "out_of_corpus": len(ooc),
                       "by_split": {s: sum(q["split"] == s for q in resolved) for s in ("calibration", "validation", "evaluation")},
                       "ooc_by_split": {s: sum(q["split"] == s for q in ooc) for s in ("calibration", "validation", "evaluation")},
                       "by_domain": {d: sum(q["domain"] == d for q in resolved) for d in sorted(by_domain)},
                       "by_language": {l: sum(q["lang"] == l for q in resolved) for l in ("fr", "en")}}}
