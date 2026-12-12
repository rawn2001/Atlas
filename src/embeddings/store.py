"""M3 — Calcul des embeddings avec cache, checkpoints, sauvegarde progressive et reprise.

Clé de cache = SHA-256(nom du modèle + texte) : un chunk déjà encodé avec le même texte et le même modèle n'est
jamais recalculé ; un texte modifié est ré-encodé. Les vecteurs sont écrits par fragments (.npz) au fil de l'eau,
donc une interruption ne fait perdre qu'au plus un fragment.
"""

from __future__ import annotations

import re
import time
from pathlib import Path

import numpy as np

from core.io import get_logger, read_json, sha256_text, write_json

from .embedder import BaseEmbedder

log = get_logger("embedding_store")


def _slug(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")


class EmbeddingStore:
    def __init__(self, root: Path, model_name: str) -> None:
        self.dir = Path(root) / _slug(model_name)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.model_name = model_name
        self.manifest_file = self.dir / "manifest.json"
        self.manifest = read_json(self.manifest_file, {"model": model_name, "shards": [], "dim": None})
        self._cache: dict[str, np.ndarray] = {}
        self._load_shards()

    def key(self, text: str) -> str:
        return sha256_text(self.model_name + "\x00" + text)

    def _load_shards(self) -> None:
        for shard in self.manifest["shards"]:
            p = self.dir / shard
            if not p.exists():
                log.warning("fragment manquant ignoré : %s", p.name)
                continue
            try:
                d = np.load(p, allow_pickle=False)
                for k, v in zip(d["keys"], d["vectors"]):
                    self._cache[str(k)] = v
            except Exception as exc:   # fragment tronqué (coupure) → ignoré, sera recalculé
                log.warning("fragment illisible ignoré (%s) : %s", p.name, exc)

    def _write_shard(self, keys: list[str], vecs: np.ndarray) -> None:
        name = f"shard_{len(self.manifest['shards']):05d}.npz"
        tmp = self.dir / (name + ".tmp.npz")
        np.savez(tmp, keys=np.array(keys), vectors=vecs.astype(np.float32))
        tmp.replace(self.dir / name)
        self.manifest["shards"].append(name)
        self.manifest["dim"] = int(vecs.shape[1])
        write_json(self.manifest_file, self.manifest)

    def embed(self, texts: list[str], embedder: BaseEmbedder, batch_size: int = 16, checkpoint_every: int = 64) -> tuple[np.ndarray, dict]:
        """Retourne (matrice alignée sur `texts`, statistiques). Seuls les textes absents du cache sont encodés."""
        keys = [self.key(t) for t in texts]
        todo = [i for i, k in enumerate(keys) if k not in self._cache]
        t0 = time.perf_counter()
        for start in range(0, len(todo), checkpoint_every):
            idx = todo[start:start + checkpoint_every]
            vecs = embedder.encode([texts[i] for i in idx], batch_size=batch_size)
            check_vectors(vecs, expected_dim=embedder.dim)
            for i, v in zip(idx, vecs):
                self._cache[keys[i]] = v
            self._write_shard([keys[i] for i in idx], vecs)
            log.info("embeddings : %d/%d nouveaux vecteurs sauvegardés", min(start + checkpoint_every, len(todo)), len(todo))
        mat = np.vstack([self._cache[k] for k in keys]) if keys else np.zeros((0, embedder.dim), np.float32)
        stats = {"n_texts": len(texts), "computed": len(todo), "from_cache": len(texts) - len(todo),
                 "seconds": round(time.perf_counter() - t0, 3), "dim": int(mat.shape[1]) if len(mat) else embedder.dim}
        return mat.astype(np.float32), stats


def check_vectors(vecs: np.ndarray, expected_dim: int | None = None, tol: float = 1e-3) -> dict:
    """Contrôles : dimension, NaN/Inf, normes unitaires. Lève ValueError si invalide."""
    vecs = np.asarray(vecs)
    if vecs.ndim != 2:
        raise ValueError(f"matrice 2D attendue, reçu {vecs.shape}")
    if expected_dim is not None and vecs.shape[1] != expected_dim:
        raise ValueError(f"dimension {vecs.shape[1]} ≠ {expected_dim}")
    if not np.isfinite(vecs).all():
        raise ValueError(f"{int((~np.isfinite(vecs)).sum())} valeur(s) NaN/Inf")
    norms = np.linalg.norm(vecs, axis=1)
    bad = int((np.abs(norms - 1) > tol).sum())
    if bad:
        raise ValueError(f"{bad} vecteur(s) non normalisé(s)")
    return {"n": int(vecs.shape[0]), "dim": int(vecs.shape[1]), "norm_min": float(norms.min()) if len(norms) else None,
            "norm_max": float(norms.max()) if len(norms) else None}
