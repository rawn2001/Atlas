"""M5 — Reranking.

- `CrossEncoderReranker` : BAAI/bge-reranker-v2-m3 (cross-encoder multilingue), inférence par batchs, FP16 sur GPU.
- `LexicalReranker` : REPLI signalé quand le cross-encoder ne peut pas être chargé. Score = couverture pondérée
  par l'IDF des termes de la question dans le chunk + bonus de proximité + bonus titre de section. Ce n'est pas un
  modèle neuronal ; les résultats obtenus avec ce repli sont étiquetés comme tels.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod

from core.io import get_logger
from core.text import tokenize

log = get_logger("reranker")


class BaseReranker(ABC):
    name = "base"
    is_fallback = False

    @abstractmethod
    def score(self, query: str, texts: list[str]) -> list[float]:
        ...

    def rerank(self, query: str, items: list[tuple[str, str]], top_k: int | None = None) -> list[tuple[str, float]]:
        """items = [(chunk_id, texte)] → [(chunk_id, score)] triés."""
        if not items:
            return []
        scores = self.score(query, [t for _, t in items])
        ranked = sorted(zip([c for c, _ in items], scores), key=lambda x: (-x[1], x[0]))
        return ranked[:top_k] if top_k else ranked


class CrossEncoderReranker(BaseReranker):
    def __init__(self, model_name: str = "BAAI/bge-reranker-v2-m3", local_dir: str | None = None, batch_size: int = 16,
                 max_length: int = 512, fp16: bool = True, device: str | None = None) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        from core.resources import best_device
        self.name, self.batch_size, self.max_length = model_name, batch_size, max_length
        self.device = device or best_device()
        src = local_dir or model_name
        self.tok = AutoTokenizer.from_pretrained(src)
        self.model = AutoModelForSequenceClassification.from_pretrained(src).to(self.device).eval()
        if fp16 and self.device.startswith("cuda"):
            self.model.half()
        self.torch = torch
        log.info("cross-encoder chargé : %s sur %s", src, self.device)

    def score(self, query: str, texts: list[str]) -> list[float]:
        out: list[float] = []
        for i in range(0, len(texts), self.batch_size):
            pairs = [[query, t] for t in texts[i:i + self.batch_size]]
            enc = self.tok(pairs, padding=True, truncation=True, max_length=self.max_length, return_tensors="pt").to(self.device)
            with self.torch.inference_mode():
                logits = self.model(**enc).logits.view(-1).float()
            out.extend(self.torch.sigmoid(logits).cpu().tolist())
        return out


class LexicalReranker(BaseReranker):
    name = "fallback-lexical-idf-coverage"
    is_fallback = True

    def __init__(self, idf: callable | None = None) -> None:
        self.idf = idf or (lambda t: 1.0)

    def score(self, query: str, texts: list[str]) -> list[float]:
        q = list(dict.fromkeys(tokenize(query)))
        if not q:
            return [0.0] * len(texts)
        w = {t: self.idf(t) for t in q}
        total = sum(w.values()) or 1.0
        out = []
        for text in texts:
            toks = tokenize(text)
            pos: dict[str, list[int]] = {}
            for i, t in enumerate(toks):
                if t in w:
                    pos.setdefault(t, []).append(i)
            coverage = sum(w[t] for t in pos) / total
            head = set(tokenize(text[:160]))                       # titre / début du chunk
            title_bonus = 0.15 * sum(w[t] for t in q if t in head) / total
            prox = 0.0
            if len(pos) >= 2:
                firsts = sorted(p[0] for p in pos.values())
                span = firsts[-1] - firsts[0] + 1
                prox = 0.15 * len(pos) / span if span > 0 else 0.0
            length_pen = 1.0 / (1.0 + math.log1p(max(0, len(toks) - 400) / 400))
            out.append(round((coverage + title_bonus + min(prox, 0.15)) * length_pen, 6))
        return out


_LOADED: dict = {}      # cross-encoder chargé une seule fois par processus


def load_reranker(cfg: dict, idf: callable | None = None) -> tuple[BaseReranker, dict]:
    key = (cfg.get("model_name"), cfg.get("local_model_dir"))
    if key in _LOADED:
        r, status = _LOADED[key]
        log.info("reranker réutilisé (déjà chargé) : %s", r.name)
        return r, dict(status)
    r, status = _load_reranker(cfg, idf)
    if not status.get("is_fallback"):
        _LOADED[key] = (r, status)
    return r, status


def _load_reranker(cfg: dict, idf: callable | None = None) -> tuple[BaseReranker, dict]:
    status = {"requested": cfg.get("model_name"), "loaded": None, "is_fallback": False, "error": None}
    try:
        r = CrossEncoderReranker(cfg.get("model_name", "BAAI/bge-reranker-v2-m3"), cfg.get("local_model_dir"),
                                 cfg.get("batch_size", 16), cfg.get("max_length", 512), cfg.get("fp16", True),
                                 None if cfg.get("device") in (None, "auto") else cfg.get("device"))
        status.update(loaded=r.name, device=r.device)
        return r, status
    except Exception as exc:
        status["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
        log.warning("cross-encoder indisponible (%s)", status["error"])
    if not cfg.get("allow_fallback", True):
        raise RuntimeError(status["error"])
    r = LexicalReranker(idf)
    status.update(loaded=r.name, is_fallback=True)
    return r, status
