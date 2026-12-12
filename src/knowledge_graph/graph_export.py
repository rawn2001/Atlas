"""M6 — Exports du graphe local : JSON node-link, GraphML, CSV compatibles `neo4j-admin import`, script Cypher."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import networkx as nx

from .graph_engine import KnowledgeGraph


_CTRL = __import__("re").compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ufffe\uffff]")


def _scalar(v):
    """Valeur exportable (GraphML/CSV) : listes sérialisées, caractères de contrôle XML retirés."""
    if isinstance(v, (list, tuple, set)):
        v = json.dumps(sorted(v) if isinstance(v, set) else list(v), ensure_ascii=False)
    return _CTRL.sub(" ", v) if isinstance(v, str) else v


def export_all(kg: KnowledgeGraph, out_dir: Path) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = {}
    kg.save(out_dir / "knowledge_graph.json")
    files["json"] = str(out_dir / "knowledge_graph.json")
    gml = nx.MultiDiGraph()
    for n, a in kg.g.nodes(data=True):
        gml.add_node(n, **{k: _scalar(v) for k, v in a.items() if v is not None})
    for u, v, k, a in kg.g.edges(keys=True, data=True):
        gml.add_edge(u, v, key=k, **{x: _scalar(y) for x, y in a.items() if y is not None})
    nx.write_graphml(gml, out_dir / "knowledge_graph.graphml")
    files["graphml"] = str(out_dir / "knowledge_graph.graphml")
    # CSV par label (en-têtes neo4j-admin : id:ID, :LABEL)
    csv_dir = out_dir / "neo4j_csv"
    csv_dir.mkdir(exist_ok=True)
    by_label: dict[str, list] = {}
    for n, a in kg.g.nodes(data=True):
        by_label.setdefault(a["label"], []).append({**a, "id": n})
    for lbl, rows in by_label.items():
        keys = sorted({k for r in rows for k in r} - {"label", "id"})
        with open(csv_dir / f"nodes_{lbl}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["id:ID", ":LABEL", *keys])
            for r in rows:
                w.writerow([r["id"], lbl, *[_scalar(r.get(k)) for k in keys]])
    by_type: dict[str, list] = {}
    for u, v, k, a in kg.g.edges(keys=True, data=True):
        by_type.setdefault(k, []).append((u, v, a))
    for t, rows in by_type.items():
        keys = sorted({k for _, _, a in rows for k in a} - {"type"})
        with open(csv_dir / f"rels_{t}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow([":START_ID", ":END_ID", ":TYPE", *keys])
            for u, v, a in rows:
                w.writerow([u, v, t, *[_scalar(a.get(k)) for k in keys]])
    files["neo4j_csv_dir"] = str(csv_dir)
    files["counts"] = {"nodes": kg.g.number_of_nodes(), "edges": kg.g.number_of_edges()}
    return files
