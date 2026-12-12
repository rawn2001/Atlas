"""M6 — Moteur de Knowledge Graph local (NetworkX), fonctionnel SANS Neo4j.

Construit à partir des chunks réels (M2), des concepts extraits et, si disponible, de l'index vectoriel (M3).
Toutes les requêtes acceptent un ensemble `allowed_docs` : aucun nœud rattaché à un document hors périmètre n'est
renvoyé (respect strict du mode DOCUMENT, y compris pendant l'expansion de contexte).
"""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import networkx as nx

from core.io import atomic_write_bytes, get_logger
from core.text import fold

from . import graph_schema as S
from .concept_extractor import ConceptExtractor, canonical

log = get_logger("kg")
# mots trop génériques ou artefacts (marqueur « [Texte extrait par OCR (DeepSeek-OCR)…] ») exclus des liens document ↔ document
_REL_STOP = {"deepseek", "ocr", "deepseek ocr", "texte", "image", "extrait", "enter", "choix", "definir", "exemple", "example",
             "figure", "chapitre", "chapter", "introduction", "conclusion", "esprit", "module", "configuration", "configure"}


class KnowledgeGraph:
    def __init__(self) -> None:
        self.g = nx.MultiDiGraph()
        self.meta: dict = {}
        self._alias_index: dict[str, str] = {}

    # ================================================================== construction
    def _node(self, nid: str, label: str, **props) -> None:
        if nid in self.g:   # nœud déjà créé (éventuellement implicitement par une arête vers l'avant, ex. NEXT)
            self.g.nodes[nid].update({"label": label, "id": nid, **{k: v for k, v in props.items() if v is not None}})
        else:
            self.g.add_node(nid, label=label, id=nid, **{k: v for k, v in props.items() if v is not None})

    def _edge(self, u: str, v: str, rel: str, **props) -> None:
        if not self.g.has_edge(u, v, key=rel):
            self.g.add_edge(u, v, key=rel, type=rel, **props)

    @classmethod
    def build(cls, store, cfg: dict | None = None, vindex=None, extractor: ConceptExtractor | None = None) -> "KnowledgeGraph":
        cfg = cfg or {}
        kg = cls()
        chunks = [store.chunks[c] for c in store.ordered_ids()]
        docs = {d: m for d, m in store.documents.items() if not m.get("deleted")}
        # --- structure documentaire
        for d, m in docs.items():
            kg._node(S.doc_node(d), "Document", document_id=d, title=m.get("title"), file_name=m.get("file_name"),
                     file_type=m.get("file_type"), domain=m.get("domain"))
        for c in chunks:
            d, cn = c["document_id"], S.chunk_node(c["chunk_id"])
            kg._node(cn, "Chunk", chunk_id=c["chunk_id"], document_id=d, chunk_index=c["chunk_index"],
                     language=c.get("detected_language"), content_type=c.get("content_type"), page=c.get("page_number"),
                     slide=c.get("slide_number"), section=c.get("section_title"), preview=c["chunk_text"][:160])
            kg._edge(S.doc_node(d), cn, "HAS_CHUNK")
            if c.get("section_title"):
                sn = S.section_node(d, c["section_title"])
                kg._node(sn, "Section", document_id=d, title=c["section_title"])
                kg._edge(S.doc_node(d), sn, "HAS_SECTION")
                kg._edge(sn, cn, "CONTAINS")
            for p in (c.get("page_numbers") or ([c["page_number"]] if c.get("page_number") else [])):
                pn = S.page_node(d, p)
                kg._node(pn, "Page", document_id=d, number=p)
                kg._edge(S.doc_node(d), pn, "HAS_PAGE")
                kg._edge(pn, cn, "CONTAINS")
            for s in (c.get("slide_numbers") or ([c["slide_number"]] if c.get("slide_number") else [])):
                sl = S.slide_node(d, s)
                kg._node(sl, "Slide", document_id=d, number=s)
                kg._edge(S.doc_node(d), sl, "HAS_SLIDE")
                kg._edge(sl, cn, "CONTAINS")
            nxt = (c.get("overlap_information") or {}).get("next_chunk_id")
            if nxt and nxt in store.chunks and not store.chunks[nxt].get("deleted"):
                kg._edge(cn, S.chunk_node(nxt), "NEXT")
            dup = c.get("duplicate_of_chunk_id")
            if dup and dup in store.chunks:
                kg._edge(cn, S.chunk_node(dup), "DUPLICATE_OF", method="M2 texte identique")
            for t in filter(None, [c.get("table_id"), *(c.get("related_table_ids") or [])]):
                kg._node(S.table_node(t), "Table", table_id=t, document_id=d)
                kg._edge(cn, S.table_node(t), "REFERENCES", target_kind="table")
            for im in filter(None, [c.get("image_id"), *(c.get("related_image_ids") or [])]):
                kg._node(S.image_node(im), "Image", image_id=im, document_id=d)
                kg._edge(cn, S.image_node(im), "REFERENCES", target_kind="image")
        # --- concepts / entités
        extractor = extractor or ConceptExtractor(cfg.get("min_concept_df", 2), cfg.get("max_concepts_per_doc", 60))
        ex = extractor.extract(chunks)
        chunk_concepts: dict[str, set] = defaultdict(set)
        for canon, k in ex.concepts.items():
            nid = S.concept_node(canon) if k.kind == "Concept" else S.entity_node(k.entity_type or "TECH", canon)
            kg._node(nid, k.kind, name=k.name, canonical=canon, entity_type=k.entity_type, aliases=sorted(k.aliases),
                     df=len(k.chunks), documents=sorted(k.documents), source_methods=sorted(k.methods))
            for cid in k.chunks:
                kg._edge(S.chunk_node(cid), nid, "MENTIONS", method="occurrence lexicale normalisée")
                chunk_concepts[cid].add(nid)
            for a in {canon, *map(canonical, k.aliases)}:
                kg._alias_index[a] = nid
        canon_to_node = {kg.g.nodes[n]["canonical"]: n for n in kg.g if kg.g.nodes[n]["label"] in ("Concept", "Entity")}
        for r in ex.relations:
            u, v = canon_to_node.get(r["source"]), canon_to_node.get(r["target"])
            if u and v and u != v:
                kg._edge(u, v, "RELATED_TO", relation=r["type"], evidence_chunk=r["evidence"], confidence=r["confidence"],
                         method=r["note"])
        # --- co-occurrences (statistiques, signalées comme telles)
        n = max(1, len(chunk_concepts))
        pair_count: Counter = Counter()
        for cs in chunk_concepts.values():
            for a, b in combinations(sorted(cs), 2):
                pair_count[(a, b)] += 1
        dfc = Counter(c for cs in chunk_concepts.values() for c in cs)
        min_count, min_npmi = cfg.get("cooccurrence_min_count", 2), cfg.get("cooccurrence_min_npmi", 0.2)
        n_co = 0
        for (a, b), cnt in pair_count.items():
            if cnt < min_count:
                continue
            p_ab, p_a, p_b = cnt / n, dfc[a] / n, dfc[b] / n
            npmi = math.log(p_ab / (p_a * p_b)) / -math.log(p_ab) if p_ab < 1 else 1.0
            if npmi >= min_npmi:
                kg._edge(a, b, "CO_OCCURS_WITH", count=cnt, npmi=round(npmi, 4), semantic=False)
                n_co += 1
        # --- similarité de chunks (embeddings)
        n_sim = 0
        if vindex is not None:
            th, topk = cfg.get("similar_to_threshold", 0.8), cfg.get("similar_to_top_k", 3)
            for c in chunks:
                if c["chunk_id"] not in vindex.chunk_to_id:
                    continue
                for other, s in vindex.search(vindex.vector(c["chunk_id"]), topk + 1):
                    if other != c["chunk_id"] and s >= th and store.chunks[other]["document_id"] != c["document_id"]:
                        kg._edge(S.chunk_node(c["chunk_id"]), S.chunk_node(other), "SIMILAR_TO", cosine=round(s, 4),
                                 model=vindex.model_name)
                        n_sim += 1
        kg.meta = {"extraction_stats": ex.stats, "acronym_pairs": ex.acronym_pairs[:500], "cooccurrence_edges": n_co,
                   "similar_to_edges": n_sim, "similar_to_model": getattr(vindex, "model_name", None), "config": cfg}
        log.info("KG : %d nœuds, %d relations", kg.g.number_of_nodes(), kg.g.number_of_edges())
        return kg

    # ================================================================== utilitaires de périmètre
    def node_docs(self, nid: str) -> set[str]:
        a = self.g.nodes[nid]
        if a.get("document_id"):
            return {a["document_id"]}
        return set(a.get("documents") or [])

    def _in_scope(self, nid: str, allowed_docs: set[str] | None) -> bool:
        if allowed_docs is None:
            return True
        lbl = self.g.nodes[nid]["label"]
        if lbl in ("Concept", "Entity"):
            return bool(self.node_docs(nid) & allowed_docs)
        return bool(self.node_docs(nid)) and self.node_docs(nid) <= allowed_docs

    # ================================================================== requêtes
    def find_concepts(self, text: str, allowed_docs: set[str] | None = None, max_n: int = 4) -> list[str]:
        """Concepts/entités mentionnés dans un texte (correspondance des formes canoniques et alias)."""
        words = [w for w in __import__("re").findall(r"[a-z0-9+#]+", fold(text))]
        found: list[str] = []
        for n in range(max_n, 0, -1):
            for i in range(len(words) - n + 1):
                nid = self._alias_index.get(canonical(" ".join(words[i:i + n])))
                if nid and nid not in found and self._in_scope(nid, allowed_docs):
                    found.append(nid)
        return found

    def concept_neighbors(self, nid: str, rel_types: tuple = ("RELATED_TO", "CO_OCCURS_WITH"), allowed_docs: set[str] | None = None,
                          limit: int = 10) -> list[dict]:
        out = []
        for u, v, k, a in list(self.g.out_edges(nid, keys=True, data=True)) + list(self.g.in_edges(nid, keys=True, data=True)):
            if k not in rel_types:
                continue
            other = v if u == nid else u
            if self.g.nodes[other]["label"] in ("Concept", "Entity") and self._in_scope(other, allowed_docs):
                out.append({"concept": other, "name": self.g.nodes[other].get("name"), "rel_type": k,
                            "subtype": a.get("relation"), "npmi": a.get("npmi"), "count": a.get("count"),
                            "evidence_chunk": a.get("evidence_chunk")})
        out.sort(key=lambda r: (r["rel_type"] != "RELATED_TO", -(r.get("npmi") or 0)))
        return out[:limit]

    def chunks_for_concept(self, nid: str, allowed_docs: set[str] | None = None) -> list[str]:
        return sorted(u.removeprefix("chunk:") for u, _, k in self.g.in_edges(nid, keys=True)
                      if k == "MENTIONS" and self._in_scope(u, allowed_docs))

    def documents_for_concept(self, nid: str, allowed_docs: set[str] | None = None) -> list[str]:
        docs = Counter(self.g.nodes[f"chunk:{c}"]["document_id"] for c in self.chunks_for_concept(nid, allowed_docs))
        return [d for d, _ in docs.most_common()]

    def documents_sharing_concepts(self, doc_id: str, allowed_docs: set[str] | None = None, top: int = 5) -> list[dict]:
        mine = {v for c in self.g.successors(f"doc:{doc_id}") if self.g.nodes[c]["label"] == "Chunk"
                for v in self.g.successors(c) if self.g.nodes[v]["label"] in ("Concept", "Entity")}
        shared: dict[str, set] = defaultdict(set)
        for k in mine:
            for d in self.node_docs(k):
                if d != doc_id and (allowed_docs is None or d in allowed_docs):
                    shared[d].add(self.g.nodes[k].get("name"))
        ranked = sorted(shared.items(), key=lambda x: -len(x[1]))[:top]
        return [{"document_id": d, "shared_concepts": len(s), "examples": sorted(s)[:8]} for d, s in ranked]

    def document_relations(self, allowed_docs: set[str] | None = None, min_shared: int = 3, max_df_ratio: float = 0.5) -> list[dict]:
        """Relations DOCUMENT ↔ DOCUMENT dérivées du graphe (aucune invention) :
        - `shared_concepts` : concepts/entités mentionnés dans les deux documents (les concepts présents dans plus de
          `max_df_ratio` des documents sont ignorés : trop génériques pour caractériser un lien) ;
        - `similar_chunks` : paires de chunks SIMILAR_TO (cosinus bge-m3 ≥ seuil, M6) entre les deux documents.
        Le score combine les deux signaux ; chaque relation garde ses preuves (concepts, paires de chunks)."""
        docs = [n[4:] for n, a in self.g.nodes(data=True) if a["label"] == "Document"
                and (allowed_docs is None or n[4:] in allowed_docs)]
        n_docs = max(1, len(docs))
        per_doc: dict[str, set] = {d: set() for d in docs}
        for n, a in self.g.nodes(data=True):
            if a["label"] in ("Concept", "Entity"):
                ds = [d for d in self.node_docs(n) if d in per_doc]
                if 2 <= len(ds) and len(ds) / n_docs <= max_df_ratio and fold(str(a.get("name") or "")) not in _REL_STOP \
                        and len(str(a.get("name") or "")) >= 3:
                    for d in ds:
                        per_doc[d].add(n)
        sim: dict[tuple, list] = defaultdict(list)
        for u, v, k, a in self.g.edges(keys=True, data=True):
            if k == "SIMILAR_TO":
                du, dv = self.g.nodes[u].get("document_id"), self.g.nodes[v].get("document_id")
                if du in per_doc and dv in per_doc and du != dv:
                    sim[tuple(sorted((du, dv)))].append({"a": u[6:], "b": v[6:], "cosine": a.get("cosine")})
        out = []
        for i, a in enumerate(docs):
            for b in docs[i + 1:]:
                shared = per_doc[a] & per_doc[b]
                pairs = {(x["a"], x["b"]) if x["a"] < x["b"] else (x["b"], x["a"]): x for x in sim.get(tuple(sorted((a, b))), [])}
                if len(shared) < min_shared and not pairs:
                    continue
                ndocs = {k: max(1, len(self.node_docs(k))) for k in shared}       # concepts les plus spécifiques d'abord
                names = [self.g.nodes[k].get("name") for k in sorted(shared, key=lambda k: (ndocs[k], -(self.g.nodes[k].get("df") or 0), k))]
                idf_score = sum(math.log(n_docs / ndocs[k]) for k in shared)
                out.append({"source": a, "target": b, "shared_concepts": len(shared), "examples": [str(x) for x in names[:10]],
                            "similar_chunks": len(pairs), "max_cosine": max((x["cosine"] or 0 for x in pairs.values()), default=None),
                            "chunk_pairs": list(pairs.values())[:5],
                            "score": round(idf_score + 5 * len(pairs), 2)})
        return sorted(out, key=lambda r: -r["score"])

    def related_documents(self, doc_id: str, allowed_docs: set[str] | None = None, top: int = 5) -> list[dict]:
        """Documents les plus liés à `doc_id` (mêmes preuves et même score que `document_relations`)."""
        out = []
        for r in self.document_relations(allowed_docs, min_shared=1):
            if doc_id in (r["source"], r["target"]):
                other = r["target"] if r["source"] == doc_id else r["source"]
                out.append({"document_id": other, **{k: r[k] for k in ("shared_concepts", "examples", "similar_chunks", "max_cosine", "score")}})
        return out[:top]

    def path_between(self, a: str, b: str, allowed_docs: set[str] | None = None, max_len: int = 6) -> list[str] | None:
        """Plus court chemin (non orienté) restreint aux nœuds du périmètre ; None si aucun chemin."""
        nodes = [n for n in self.g if self._in_scope(n, allowed_docs) and self.g.nodes[n]["label"] in ("Concept", "Entity", "Chunk")]
        sub = nx.Graph(self.g.subgraph(nodes))
        try:
            p = nx.shortest_path(sub, a, b)
            return p if len(p) - 1 <= max_len else None
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            return None

    def expand_chunks(self, seed_chunk_ids: list[str], allowed_docs: set[str] | None, max_new: int = 4, max_df: int = 15) -> list[dict]:
        """Expansion CONTRÔLÉE : chunks du périmètre partageant des concepts rares (df ≤ max_df) avec les graines,
        puis voisins SIMILAR_TO. Chaque ajout est justifié (concepts partagés)."""
        seeds = {f"chunk:{c}" for c in seed_chunk_ids if f"chunk:{c}" in self.g}
        score: Counter = Counter()
        why: dict[str, set] = defaultdict(set)
        for s in seeds:
            for k in self.g.successors(s):
                a = self.g.nodes[k]
                if a["label"] not in ("Concept", "Entity") or a.get("df", 99) > max_df:
                    continue
                for c, _, rel in self.g.in_edges(k, keys=True):
                    if rel == "MENTIONS" and c not in seeds and self._in_scope(c, allowed_docs):
                        score[c] += 1.0 / max(1, a.get("df", 1))
                        why[c].add(a.get("name"))
            for _, o, rel in self.g.out_edges(s, keys=True):
                if rel == "SIMILAR_TO" and o not in seeds and self._in_scope(o, allowed_docs):
                    score[o] += 0.5
                    why[o].add("similarité d'embedding")
        out = [{"chunk_id": c.removeprefix("chunk:"), "score": round(s, 4), "reason": sorted(why[c])[:5]} for c, s in score.most_common(max_new)]
        assert all(self._in_scope(f"chunk:{o['chunk_id']}", allowed_docs) for o in out)
        return out

    def facts_for_concepts(self, concept_ids: list[str], allowed_docs: set[str] | None, limit: int = 10) -> list[str]:
        facts = []
        for k in concept_ids:
            nm = self.g.nodes[k].get("name")
            al = [a for a in self.g.nodes[k].get("aliases") or [] if a != nm]
            if al:
                facts.append(f"« {nm} » a pour variante(s) : {', '.join(al[:3])}")
            for nb in self.concept_neighbors(k, allowed_docs=allowed_docs, limit=4):
                if nb["rel_type"] == "RELATED_TO":
                    facts.append(f"{nm} —{nb.get('subtype')}→ {nb['name']} (preuve {nb.get('evidence_chunk')})")
                else:
                    facts.append(f"{nm} co-apparaît avec {nb['name']} (statistique, NPMI={nb.get('npmi')})")
            docs = self.documents_for_concept(k, allowed_docs)
            if docs:
                facts.append(f"{nm} est mentionné dans : {', '.join(docs[:5])}")
        return list(dict.fromkeys(facts))[:limit]

    def subgraph_for_documents(self, doc_ids: set[str], max_concepts: int = 60) -> nx.MultiDiGraph:
        keep = {f"doc:{d}" for d in doc_ids}
        conc = Counter()
        for d in doc_ids:
            for c in self.g.successors(f"doc:{d}"):
                if self.g.nodes[c]["label"] == "Chunk":
                    for k in self.g.successors(c):
                        if self.g.nodes[k]["label"] in ("Concept", "Entity"):
                            conc[k] += 1
        top = [k for k, _ in conc.most_common(max_concepts)]
        keep |= set(top)
        sub = nx.MultiDiGraph()
        for n in keep:
            sub.add_node(n, **self.g.nodes[n])
        for d in doc_ids:
            for k in top:
                if d in self.node_docs(k):
                    sub.add_edge(f"doc:{d}", k, key="MENTIONS_DOC", type="MENTIONS_DOC")
        for u, v, k, a in self.g.edges(keys=True, data=True):
            if u in keep and v in keep and k in ("RELATED_TO", "CO_OCCURS_WITH"):
                sub.add_edge(u, v, key=k, **a)
        return sub

    # ================================================================== statistiques et persistance
    def stats(self) -> dict:
        labels = Counter(a["label"] for _, a in self.g.nodes(data=True))
        rels = Counter(k for _, _, k in self.g.edges(keys=True))
        orphans = [n for n in self.g if self.g.degree(n) == 0]
        bad_refs = [n for n, a in self.g.nodes(data=True) if a["label"] in ("Chunk", "Page", "Slide", "Section", "Table", "Image")
                    and f"doc:{a.get('document_id')}" not in self.g]
        return {"nodes": self.g.number_of_nodes(), "edges": self.g.number_of_edges(), "nodes_by_label": dict(labels),
                "edges_by_type": dict(rels), "orphan_nodes": len(orphans), "orphan_examples": orphans[:5],
                "nodes_with_invalid_document_ref": len(bad_refs), **{k: v for k, v in self.meta.items() if k != "acronym_pairs"}}

    def fingerprint(self) -> str:
        import hashlib
        h = hashlib.sha256()
        for n in sorted(self.g.nodes):
            h.update(n.encode())
        for u, v, k in sorted(self.g.edges(keys=True)):
            h.update(f"{u}|{v}|{k}".encode())
        return h.hexdigest()

    def save(self, path: Path) -> None:
        data = nx.node_link_data(self.g, edges="edges")
        atomic_write_bytes(Path(path), json.dumps({"meta": self.meta, "alias_index": self._alias_index, "graph": data},
                                                  ensure_ascii=False, default=str).encode("utf-8"))

    @classmethod
    def load(cls, path: Path) -> "KnowledgeGraph":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        kg = cls()
        kg.g = nx.node_link_graph(d["graph"], directed=True, multigraph=True, edges="edges")
        for n in kg.g:                       # node_link_graph consomme l'attribut « id » : on le restaure
            kg.g.nodes[n]["id"] = n
        kg.meta, kg._alias_index = d.get("meta", {}), d.get("alias_index", {})
        return kg


def graph_fingerprint_inputs(store, model_name: str | None) -> dict:
    """Entrées qui déterminent le graphe : s'ils sont inchangés, le graphe sauvegardé peut être rechargé."""
    return {"chunks": store.ordered_ids(), "model": model_name}


def save_graph_with_fingerprint(kg: KnowledgeGraph, path: Path, store, model_name: str | None) -> None:
    from core.io import write_json
    kg.save(path)
    write_json(Path(path).with_suffix(".fingerprint.json"), graph_fingerprint_inputs(store, model_name))
