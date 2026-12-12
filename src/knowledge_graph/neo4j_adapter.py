"""M6 — Adaptateur Neo4j (AuraDB ou serveur), indépendant du moteur local.

Configuration UNIQUEMENT par variables d'environnement : NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD
(+ NEO4J_DATABASE optionnelle). Aucun secret dans le code ni dans le notebook.

Fonctions : connexion et vérification, transactions, contraintes et index, import par batch idempotent (MERGE),
synchronisation incrémentale par document, vérification des comptes, requêtes Cypher, fermeture propre.
Absence de configuration → statut SKIP (jamais un échec bloquant pour M7 à M15).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from core.io import get_logger

from . import graph_schema as S
from .graph_engine import KnowledgeGraph

log = get_logger("neo4j")
CYPHER_DIR = Path(__file__).parent / "cypher_queries"


def neo4j_env() -> dict | None:
    uri, user, pwd = (os.environ.get(k) for k in ("NEO4J_URI", "NEO4J_USERNAME", "NEO4J_PASSWORD"))
    if not (uri and user and pwd):
        return None
    return {"uri": uri, "user": user, "password": pwd, "database": os.environ.get("NEO4J_DATABASE", "neo4j")}


def load_cypher(name: str) -> str:
    return (CYPHER_DIR / f"{name}.cypher").read_text(encoding="utf-8")


def _props(a: dict) -> dict:
    """Neo4j n'accepte que des scalaires ou listes homogènes : les structures sont sérialisées en JSON."""
    out = {}
    for k, v in a.items():
        if v is None or k == "label":
            continue
        if isinstance(v, (list, tuple, set)):
            v = list(v)
            out[k] = [str(x) for x in v] if any(not isinstance(x, (str, int, float, bool)) for x in v) else v
        elif isinstance(v, dict):
            out[k] = json.dumps(v, ensure_ascii=False)
        else:
            out[k] = v
    return out


class Neo4jAdapter:
    def __init__(self, uri: str, user: str, password: str, database: str = "neo4j", driver=None, batch_size: int = 500) -> None:
        self.database, self.batch_size = database, batch_size
        if driver is None:
            from neo4j import GraphDatabase
            driver = GraphDatabase.driver(uri, auth=(user, password))
        self.driver = driver

    @classmethod
    def from_env(cls, batch_size: int = 500) -> "Neo4jAdapter | None":
        env = neo4j_env()
        return cls(env["uri"], env["user"], env["password"], env["database"], batch_size=batch_size) if env else None

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        if self.driver is not None:
            self.driver.close()
            self.driver = None

    def is_available(self) -> tuple[bool, str]:
        try:
            self.driver.verify_connectivity()
            return True, "connecté"
        except Exception as exc:
            return False, f"{type(exc).__name__}: {str(exc)[:200]}"

    def run(self, query: str, **params) -> list[dict]:
        with self.driver.session(database=self.database) as s:
            return [r.data() for r in s.run(query, **params)]

    def _write(self, query: str, rows: list[dict]) -> int:
        n = 0
        with self.driver.session(database=self.database) as s:
            for i in range(0, len(rows), self.batch_size):
                batch = rows[i:i + self.batch_size]
                s.execute_write(lambda tx, b=batch: tx.run(query, rows=b).consume())
                n += len(batch)
        return n

    def ensure_schema(self) -> None:
        with self.driver.session(database=self.database) as s:
            for q in S.CONSTRAINTS_CYPHER + S.INDEXES_CYPHER:
                s.run(q).consume()

    def import_graph(self, kg: KnowledgeGraph, document_ids: set[str] | None = None) -> dict:
        """Import idempotent (MERGE). `document_ids` : synchronisation incrémentale limitée à ces documents
        (+ les concepts qu'ils mentionnent)."""
        self.ensure_schema()
        nodes_by_label: dict[str, list] = {}
        keep = None
        if document_ids is not None:
            keep = {n for n in kg.g if kg.node_docs(n) & document_ids}
        for n, a in kg.g.nodes(data=True):
            if keep is None or n in keep:
                nodes_by_label.setdefault(a["label"], []).append({"id": n, "props": _props(a)})
        counts = {"nodes": 0, "relationships": 0}
        for lbl, rows in nodes_by_label.items():
            counts["nodes"] += self._write(f"UNWIND $rows AS r MERGE (n:{lbl} {{id: r.id}}) SET n += r.props", rows)
        rels: dict[tuple, list] = {}
        for u, v, k, a in kg.g.edges(keys=True, data=True):
            if keep is None or (u in keep and v in keep):
                key = (k, kg.g.nodes[u]["label"], kg.g.nodes[v]["label"])     # labels explicites → index sur `id` utilisé
                rels.setdefault(key, []).append({"s": u, "t": v, "props": _props({x: y for x, y in a.items() if x != "type"})})
        for (t, lu, lv), rows in rels.items():
            counts["relationships"] += self._write(
                f"UNWIND $rows AS r MATCH (a:{lu} {{id: r.s}}) MATCH (b:{lv} {{id: r.t}}) MERGE (a)-[e:{t}]->(b) SET e += r.props", rows)
        return counts

    def import_document_relations(self, relations: list[dict]) -> int:
        """Relations dérivées Document ↔ Document (concepts partagés, chunks sémantiquement proches) : la « base de
        relations entre documents » interrogeable en Cypher. Remplacées à chaque synchronisation (pas de relation périmée)."""
        self.run("MATCH (:Document)-[e:SHARES_CONCEPTS_WITH]->(:Document) DELETE e")
        rows = [{"s": f"doc:{r['source']}", "t": f"doc:{r['target']}",
                 "props": {"shared_concepts": r["shared_concepts"], "examples": r["examples"], "similar_chunks": r["similar_chunks"],
                           "max_cosine": r["max_cosine"], "score": r["score"], "method": "M6 : concepts partagés + SIMILAR_TO bge-m3"}}
                for r in relations]
        rows = [{**r, "props": {k: v for k, v in r["props"].items() if v is not None}} for r in rows]
        return self._write("UNWIND $rows AS r MATCH (a:Document {id: r.s}) MATCH (b:Document {id: r.t}) "
                           "MERGE (a)-[e:SHARES_CONCEPTS_WITH]->(b) SET e += r.props", rows) if rows else 0

    def delete_document(self, document_id: str) -> None:
        self.run("MATCH (n) WHERE n.document_id = $d DETACH DELETE n", d=document_id)

    def verify(self, kg: KnowledgeGraph) -> dict:
        db_nodes = {r["label"]: r["n"] for r in self.run("MATCH (n) RETURN labels(n)[0] AS label, count(*) AS n")}
        db_rels = {r["t"]: r["n"] for r in self.run("MATCH ()-[e]->() RETURN type(e) AS t, count(*) AS n")}
        st = kg.stats()
        diff_nodes = {k: (v, db_nodes.get(k, 0)) for k, v in st["nodes_by_label"].items() if db_nodes.get(k, 0) != v}
        diff_rels = {k: (v, db_rels.get(k, 0)) for k, v in st["edges_by_type"].items() if db_rels.get(k, 0) != v}
        return {"neo4j_nodes": db_nodes, "neo4j_relationships": db_rels, "node_mismatches": diff_nodes,
                "relationship_mismatches": diff_rels, "consistent": not diff_nodes and not diff_rels}
