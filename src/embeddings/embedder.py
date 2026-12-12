"""M3 — Modèles d'embedding.

- `BGEM3Embedder` : BAAI/bge-m3 (dense, CLS normalisé), GPU FP16 si disponible, batchs, 8192 tokens max (tronqué à
  `max_length`). Multilingue (100+ langues) : adapté au corpus FR/EN mesuré, et à des questions FR sur des cours EN.
- `LSAEmbedder` : REPLI explicite (TF-IDF mots + caractères → SVD). Il n'est PAS sémantique au sens de bge-m3 :
  il n'est utilisé que si bge-m3 ne peut pas être chargé (pas d'Internet / pas de modèle local), et ce repli est
  signalé (`is_fallback=True`, statut WARN) dans tous les rapports.
"""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np

from core.io import get_logger

log = get_logger("embeddings")


def l2_normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    n = np.linalg.norm(x, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return (x / n).astype(np.float32)


class BaseEmbedder(ABC):
    name: str = "base"
    dim: int = 0
    is_fallback: bool = False
    query_prefix: str = ""

    @abstractmethod
    def encode(self, texts: list[str], batch_size: int = 16) -> np.ndarray:
        """Retourne une matrice float32 (n, dim) L2-normalisée."""

    def encode_query(self, text: str) -> np.ndarray:
        return self.encode([self.query_prefix + text])[0]

    def describe(self) -> dict:
        return {"name": self.name, "dim": self.dim, "is_fallback": self.is_fallback}


class BGEM3Embedder(BaseEmbedder):
    """bge-m3 via sentence-transformers si présent, sinon transformers (pooling CLS, comme la référence FlagEmbedding)."""

    def __init__(self, model_name: str = "BAAI/bge-m3", local_dir: str | None = None, device: str | None = None,
                 fp16: bool = True, max_length: int = 512, backend: object | None = None) -> None:
        self.name = model_name
        self.max_length = max_length
        self._st = self._tok = self._model = None
        if backend is not None:            # injection (tests) : objet exposant encode(list[str]) -> array
            self._st = backend
            self.dim = int(np.asarray(backend.encode(["x"])).shape[1])
            self.device = "injected"
            return
        from core.resources import best_device
        self.device = device or best_device()
        source = local_dir or model_name
        try:
            from sentence_transformers import SentenceTransformer
            self._st = SentenceTransformer(source, device=self.device)
            self._st.max_seq_length = max_length
            if fp16 and self.device.startswith("cuda"):
                self._st.half()
            getdim = getattr(self._st, "get_embedding_dimension", None) or self._st.get_sentence_embedding_dimension
            self.dim = getdim()
        except ImportError:
            import torch
            from transformers import AutoModel, AutoTokenizer
            self._tok = AutoTokenizer.from_pretrained(source)
            self._model = AutoModel.from_pretrained(source).to(self.device).eval()
            if fp16 and self.device.startswith("cuda"):
                self._model.half()
            self.dim = self._model.config.hidden_size
            self._torch = torch
        log.info("bge-m3 chargé (%s, dim=%d, device=%s)", source, self.dim, self.device)

    def encode(self, texts: list[str], batch_size: int = 16) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        if self._st is not None:
            kw = {"batch_size": batch_size, "normalize_embeddings": True, "show_progress_bar": False} if hasattr(self._st, "get_sentence_embedding_dimension") else {}
            return l2_normalize(np.asarray(self._st.encode(texts, **kw), dtype=np.float32))
        out = []
        torch = self._torch
        for i in range(0, len(texts), batch_size):
            batch = self._tok(texts[i:i + batch_size], padding=True, truncation=True, max_length=self.max_length, return_tensors="pt").to(self.device)
            with torch.inference_mode():
                cls = self._model(**batch).last_hidden_state[:, 0]
            out.append(cls.float().cpu().numpy())
        return l2_normalize(np.vstack(out))


class LSAEmbedder(BaseEmbedder):
    """Repli CPU déterministe : TF-IDF (mots 1-2 + caractères 3-5, accents repliés) → TruncatedSVD → L2."""

    is_fallback = True

    def __init__(self, dim: int = 256, random_state: int = 0) -> None:
        self.name = f"fallback-lsa-tfidf-svd{dim}"
        self.target_dim = dim
        self.random_state = random_state
        self._word = self._char = self._svd = None
        self.dim = 0

    def fit(self, corpus: list[str]) -> "LSAEmbedder":
        from scipy.sparse import hstack
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer

        from core.text import fold
        self._word = TfidfVectorizer(preprocessor=fold, ngram_range=(1, 2), min_df=1, sublinear_tf=True, max_features=60000)
        self._char = TfidfVectorizer(preprocessor=fold, analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True, max_features=80000)
        x = hstack([self._word.fit_transform(corpus), self._char.fit_transform(corpus)]).tocsr()
        k = max(2, min(self.target_dim, x.shape[0] - 1, x.shape[1] - 1))
        self._svd = TruncatedSVD(n_components=k, random_state=self.random_state).fit(x)
        self.dim = k
        self.name = f"fallback-lsa-tfidf-svd{k}"
        return self

    def encode(self, texts: list[str], batch_size: int = 256) -> np.ndarray:
        if self._svd is None:
            raise RuntimeError("LSAEmbedder non entraîné : appeler fit(corpus)")
        from scipy.sparse import hstack
        x = hstack([self._word.transform(texts), self._char.transform(texts)]).tocsr()
        return l2_normalize(self._svd.transform(x))

    def save(self, path: Path) -> None:
        import joblib
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"word": self._word, "char": self._char, "svd": self._svd, "dim": self.dim, "name": self.name}, path)

    @classmethod
    def load(cls, path: Path) -> "LSAEmbedder":
        import joblib
        d = joblib.load(path)
        e = cls(d["dim"])
        e._word, e._char, e._svd, e.dim, e.name = d["word"], d["char"], d["svd"], d["dim"], d["name"]
        return e


_LOADED: dict = {}      # bge-m3 chargé une seule fois par processus (les plateformes de test le réutilisent)


def load_embedder(cfg: dict, corpus_texts: list[str] | None = None, cache_dir: Path | None = None) -> tuple[BaseEmbedder, dict]:
    key = (cfg.get("model_name"), cfg.get("local_model_dir"))
    if key in _LOADED and os.environ.get("PKA_FORCE_FALLBACK_EMBEDDER") != "1":
        emb, status = _LOADED[key]
        log.info("embedder réutilisé (déjà chargé) : %s", emb.name)
        return emb, dict(status)
    emb, status = _load_embedder(cfg, corpus_texts, cache_dir)
    if not status.get("is_fallback"):
        _LOADED[key] = (emb, status)
    return emb, status


def _load_embedder(cfg: dict, corpus_texts: list[str] | None = None, cache_dir: Path | None = None) -> tuple[BaseEmbedder, dict]:
    """Charge bge-m3 ; sinon, si autorisé, le repli LSA. Retourne (embedder, statut détaillé)."""
    status = {"requested": cfg.get("model_name", "BAAI/bge-m3"), "loaded": None, "is_fallback": False, "error": None}
    if os.environ.get("PKA_FORCE_FALLBACK_EMBEDDER") != "1":
        try:
            dev = cfg.get("device")
            emb = BGEM3Embedder(cfg.get("model_name", "BAAI/bge-m3"), cfg.get("local_model_dir"),
                                device=None if dev in (None, "auto") else dev, fp16=cfg.get("fp16", True),
                                max_length=cfg.get("max_length", 512))
            status.update(loaded=emb.name, device=emb.device, dim=emb.dim)
            return emb, status
        except Exception as exc:
            status["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
            log.warning("bge-m3 indisponible (%s)", status["error"])
    if not cfg.get("allow_fallback", True):
        raise RuntimeError(f"bge-m3 indisponible et repli interdit : {status['error']}")
    path = (cache_dir / "lsa_fallback.joblib") if cache_dir else None
    if path and path.exists():
        emb = LSAEmbedder.load(path)
    else:
        if not corpus_texts:
            raise RuntimeError("Repli LSA : corpus requis pour l'entraînement")
        emb = LSAEmbedder(cfg.get("fallback_dim", 256)).fit(corpus_texts)
        if path:
            emb.save(path)
    status.update(loaded=emb.name, is_fallback=True, dim=emb.dim, device="cpu")
    log.warning("Repli d'embedding ACTIF : %s (ce n'est pas bge-m3)", emb.name)
    return emb, status
