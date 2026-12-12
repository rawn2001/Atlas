"""M3 — Index FAISS (IndexFlatIP exact = similarité cosinus sur vecteurs normalisés) avec correspondance
vecteur ↔ chunk_id, persistance, rechargement, contrôle d'intégrité et filtrage STRICT par IDSelector.

Le filtrage documentaire est appliqué À L'INTÉRIEUR de la recherche FAISS (IDSelectorBatch) : un chunk hors du
périmètre ne peut pas être renvoyé, même si son score est le plus élevé.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import faiss
import numpy as np

from core.io import get_logger, read_json, write_json

log = get_logger("faiss")


class VectorIndex:
    def __init__(self, dim: int) -> None:
        self.dim = dim
        self.index = faiss.IndexIDMap2(faiss.IndexFlatIP(dim))
        self.id_to_chunk: dict[int, str] = {}
        self.chunk_to_id: dict[str, int] = {}
        self._next = 0
        self.model_name: str | None = None

    def __len__(self) -> int:
        return int(self.index.ntotal)

    def add(self, chunk_ids: list[str], vectors: np.ndarray) -> None:
        vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        if vectors.shape != (len(chunk_ids), self.dim):
            raise ValueError(f"forme {vectors.shape} incompatible avec {len(chunk_ids)} ids × dim {self.dim}")
        dup = [c for c in chunk_ids if c in self.chunk_to_id]
        if dup:
            raise ValueError(f"chunk_id déjà indexés : {dup[:5]}")
        ids = np.arange(self._next, self._next + len(chunk_ids), dtype=np.int64)
        self.index.add_with_ids(vectors, ids)
        for i, c in zip(ids.tolist(), chunk_ids):
            self.id_to_chunk[i] = c
            self.chunk_to_id[c] = i
        self._next += len(chunk_ids)

    def remove(self, chunk_ids: list[str]) -> int:
        ids = np.array([self.chunk_to_id[c] for c in chunk_ids if c in self.chunk_to_id], dtype=np.int64)
        if not len(ids):
            return 0
        n = self.index.remove_ids(faiss.IDSelectorBatch(ids))
        for i in ids.tolist():
            self.chunk_to_id.pop(self.id_to_chunk.pop(i), None)
        return int(n)

    def vector(self, chunk_id: str) -> np.ndarray:
        return self.index.reconstruct(self.chunk_to_id[chunk_id])

    def search(self, query: np.ndarray, k: int = 10, allowed_chunk_ids: set[str] | None = None) -> list[tuple[str, float]]:
        """Top-k (chunk_id, cosinus). `allowed_chunk_ids` : périmètre strict (None = tout l'index)."""
        if len(self) == 0 or k <= 0:
            return []
        q = np.ascontiguousarray(np.asarray(query, dtype=np.float32).reshape(1, -1))
        params = None
        if allowed_chunk_ids is not None:
            allowed = np.array(sorted(self.chunk_to_id[c] for c in allowed_chunk_ids if c in self.chunk_to_id), dtype=np.int64)
            if not len(allowed):
                return []
            params = faiss.SearchParameters(sel=faiss.IDSelectorBatch(allowed))
            k = min(k, len(allowed))
        scores, ids = self.index.search(q, min(k, len(self)), params=params)
        return [(self.id_to_chunk[int(i)], float(s)) for s, i in zip(scores[0], ids[0]) if i != -1]

    # ------------------------------------------------------------------ persistance
    def checksum(self) -> str:
        h = hashlib.sha256()
        for i in sorted(self.id_to_chunk):
            h.update(f"{i}:{self.id_to_chunk[i]};".encode())
        return h.hexdigest()

    def save(self, directory: Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        tmp = directory / "index.faiss.tmp"
        faiss.write_index(self.index, str(tmp))
        tmp.replace(directory / "index.faiss")
        write_json(directory / "id_map.json", {"dim": self.dim, "next": self._next, "model": self.model_name,
                                               "ntotal": len(self), "checksum": self.checksum(),
                                               "id_to_chunk": {str(k): v for k, v in self.id_to_chunk.items()}})

    @classmethod
    def load(cls, directory: Path) -> "VectorIndex":
        directory = Path(directory)
        meta = read_json(directory / "id_map.json")
        if meta is None or not (directory / "index.faiss").exists():
            raise FileNotFoundError(f"index FAISS absent dans {directory}")
        vi = cls(meta["dim"])
        vi.index = faiss.read_index(str(directory / "index.faiss"))
        vi.id_to_chunk = {int(k): v for k, v in meta["id_to_chunk"].items()}
        vi.chunk_to_id = {v: k for k, v in vi.id_to_chunk.items()}
        vi._next = meta["next"]
        vi.model_name = meta.get("model")
        problems = vi.integrity_problems(meta)
        if problems:
            raise ValueError(f"index FAISS incohérent : {problems}")
        return vi

    def integrity_problems(self, meta: dict | None = None) -> list[str]:
        p = []
        if self.index.ntotal != len(self.id_to_chunk):
            p.append(f"ntotal={self.index.ntotal} ≠ {len(self.id_to_chunk)} identifiants")
        if self.index.d != self.dim:
            p.append(f"dimension {self.index.d} ≠ {self.dim}")
        if meta and meta.get("checksum") != self.checksum():
            p.append("somme de contrôle de la table d'identifiants différente")
        if len(set(self.id_to_chunk.values())) != len(self.id_to_chunk):
            p.append("chunk_id dupliqués")
        return p
