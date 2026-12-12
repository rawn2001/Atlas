"""M4 — Recherche hybride : BM25 + dense (M3) fusionnés par Reciprocal Rank Fusion, déduplication,
filtres documentaires stricts et récupération des chunks voisins sans sortir du périmètre."""

from __future__ import annotations

from dataclasses import dataclass, field

from embeddings.embedder import BaseEmbedder
from embeddings.faiss_index import VectorIndex
from processing.chunk_store import ChunkStore, Scope

from .bm25 import BM25Index

METHODS = ("bm25", "dense", "hybrid", "hybrid_neighbors")


@dataclass
class Hit:
    chunk_id: str
    score: float
    rank: int = 0
    via: str = "direct"                     # direct | neighbor
    components: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"chunk_id": self.chunk_id, "score": round(self.score, 6), "rank": self.rank, "via": self.via, **self.components}


def rrf_fuse(rankings: dict[str, list[str]], k: int = 60, weights: dict[str, float] | None = None) -> dict[str, float]:
    """RRF : score(d) = Σ_m w_m / (k + rang_m(d)), rangs à partir de 1."""
    fused: dict[str, float] = {}
    for name, ranked in rankings.items():
        w = (weights or {}).get(name, 1.0)
        for r, cid in enumerate(ranked, start=1):
            fused[cid] = fused.get(cid, 0.0) + w / (k + r)
    return fused


class HybridRetriever:
    def __init__(self, store: ChunkStore, bm25: BM25Index, vindex: VectorIndex | None, embedder: BaseEmbedder | None,
                 rrf_k: int = 60, candidate_k: int = 50, neighbor_top_n: int = 3, neighbor_decay: float = 0.85) -> None:
        self.store, self.bm25, self.vindex, self.embedder = store, bm25, vindex, embedder
        self.rrf_k, self.candidate_k = rrf_k, candidate_k
        self.neighbor_top_n, self.neighbor_decay = neighbor_top_n, neighbor_decay
        self.last_debug: dict = {}

    def _dedup(self, ranked: list[str]) -> list[str]:
        """Supprime les doublons exacts signalés par M2 (duplicate_of_chunk_id) si l'original est déjà présent."""
        seen, out = set(), []
        for cid in ranked:
            c = self.store.get(cid) or {}
            orig = c.get("duplicate_of_chunk_id")
            key = orig if orig in ranked else cid
            if key in seen:
                continue
            seen.add(key)
            out.append(cid)
        return out

    def search(self, query: str, scope: Scope | None = None, k: int = 10, method: str = "hybrid") -> list[Hit]:
        if method not in METHODS:
            raise ValueError(f"méthode inconnue : {method}")
        scope = scope or Scope()
        allowed = self.store.allowed_ids(scope)
        if not allowed:
            return []
        ck = max(k, self.candidate_k)
        bm = self.bm25.search(query, ck, allowed=allowed) if method != "dense" else []
        de: list[tuple[str, float]] = []
        if method != "bm25" and self.vindex is not None and self.embedder is not None:
            de = self.vindex.search(self.embedder.encode_query(query), ck, allowed_chunk_ids=allowed)
        self.last_debug = {"bm25": bm[:5], "dense": de[:5]}
        bm_rank = {c: r for r, (c, _) in enumerate(bm, 1)}
        de_rank = {c: r for r, (c, _) in enumerate(de, 1)}
        bm_score, de_score = dict(bm), dict(de)
        if method == "bm25":
            ranked = [c for c, _ in bm]
            scores = bm_score
        elif method == "dense":
            ranked = [c for c, _ in de]
            scores = de_score
        else:
            scores = rrf_fuse({"bm25": [c for c, _ in bm], "dense": [c for c, _ in de]}, self.rrf_k)
            ranked = sorted(scores, key=lambda c: (-scores[c], c))
        ranked = self._dedup(ranked)
        hits = [Hit(c, scores[c], 0, "direct", {"bm25_rank": bm_rank.get(c), "dense_rank": de_rank.get(c),
                                                 "bm25_score": bm_score.get(c), "dense_score": de_score.get(c)}) for c in ranked[:k]]
        if method == "hybrid_neighbors":
            hits = self._add_neighbors(hits, allowed, k)
        for r, h in enumerate(hits, 1):
            h.rank = r
        assert all(h.chunk_id in allowed for h in hits), "violation du périmètre documentaire"
        return hits

    def _add_neighbors(self, hits: list[Hit], allowed: set[str], k: int) -> list[Hit]:
        """Ajoute les voisins (précédent/suivant, même document) des `neighbor_top_n` premiers résultats,
        insérés juste après leur parent, dans la limite de k résultats ; jamais hors périmètre."""
        present = {h.chunk_id for h in hits}
        out: list[Hit] = []
        for i, h in enumerate(hits):
            out.append(h)
            if i < self.neighbor_top_n:
                for n in self.store.neighbors(h.chunk_id):
                    if n in allowed and n not in present:
                        present.add(n)
                        out.append(Hit(n, h.score * self.neighbor_decay, 0, "neighbor", {"neighbor_of": h.chunk_id}))
        return out[:k]   # les voisins déplacent la fin de liste : k résultats au total
