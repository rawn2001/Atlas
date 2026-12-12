"""M6 — Contrôles de validité du graphe réutilisables (appelés par pytest et par le rapport M15)."""

from __future__ import annotations

from .graph_engine import KnowledgeGraph
from .graph_schema import NODE_TYPES, RELATIONS


def validate_graph(kg: KnowledgeGraph, store) -> dict[str, tuple[bool, str]]:
    g = kg.g
    res: dict[str, tuple[bool, str]] = {}
    labels = {a["label"] for _, a in g.nodes(data=True)}
    res["labels_conformes_au_schema"] = (labels <= set(NODE_TYPES), f"labels hors schéma : {labels - set(NODE_TYPES)}")
    bad = [(u, v, k) for u, v, k in g.edges(keys=True)
           if k in RELATIONS and not (g.nodes[u]["label"] in RELATIONS[k][0] and g.nodes[v]["label"] in RELATIONS[k][1])]
    res["relations_conformes_au_schema"] = (not bad, f"{len(bad)} relation(s) hors schéma {bad[:3]}")
    active = set(store.ordered_ids())
    chunk_nodes = {a["chunk_id"] for _, a in g.nodes(data=True) if a["label"] == "Chunk"}
    res["un_noeud_par_chunk"] = (chunk_nodes == active, f"{len(chunk_nodes)} nœuds / {len(active)} chunks actifs")
    wrong = [n for n, a in g.nodes(data=True) if a["label"] == "Chunk"
             and store.chunks[a["chunk_id"]]["document_id"] != a["document_id"]]
    res["references_documentaires_valides"] = (not wrong, f"{len(wrong)} chunk(s) mal rattaché(s)")
    st = kg.stats()
    res["aucun_noeud_orphelin"] = (st["orphan_nodes"] == 0, f"{st['orphan_nodes']} orphelin(s) {st['orphan_examples']}")
    res["references_document_existantes"] = (st["nodes_with_invalid_document_ref"] == 0, f"{st['nodes_with_invalid_document_ref']} invalide(s)")
    co = [a for _, _, k, a in g.edges(keys=True, data=True) if k == "CO_OCCURS_WITH"]
    res["cooccurrence_non_semantique"] = (all(a.get("semantic") is False for a in co), f"{len(co)} arêtes CO_OCCURS_WITH")
    rel = [a for _, _, k, a in g.edges(keys=True, data=True) if k == "RELATED_TO"]
    res["related_to_avec_preuve"] = (all(a.get("evidence_chunk") in store.chunks for a in rel), f"{len(rel)} arêtes RELATED_TO")
    return res
