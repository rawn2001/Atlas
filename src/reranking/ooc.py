"""M5 — Détection des questions hors corpus (out-of-corpus).

Un score de similarité seul n'est pas une preuve suffisante : la décision combine plusieurs signaux
indépendants extraits de la recherche réelle, et le classifieur (régression logistique) ainsi que son seuil sont
calibrés sur des jeux DISTINCTS du jeu d'évaluation (calibration → apprentissage, validation → seuil).

Signaux :
  vocab_coverage   part des termes de la question présents dans le vocabulaire du corpus
  top_coverage     part (pondérée IDF) des termes de la question présents dans les 3 premiers passages
  bm25_top_norm    score BM25 du 1er passage / nombre de termes de la question
  dense_top        cosinus du 1er passage (bge-m3 ou repli)
  dense_margin     écart entre le 1er et le 5e cosinus
  rerank_top       score du reranker (cross-encoder ou repli) sur le 1er passage
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from core.io import read_json, write_json
from core.text import tokenize

FEATURES = ("vocab_coverage", "top_coverage", "bm25_top_norm", "dense_top", "dense_margin", "rerank_top")


def extract_features(query: str, bm25, top_texts: list[str], bm25_scores: list[float], dense_scores: list[float],
                     rerank_scores: list[float]) -> dict:
    terms = list(dict.fromkeys(tokenize(query)))
    idf = {t: bm25.idf(t) if t in bm25.postings else 0.0 for t in terms}
    top_toks = set(tokenize(" ".join(top_texts[:3])))
    tot = sum(max(idf[t], 1.0) for t in terms) or 1.0
    return {
        "vocab_coverage": bm25.query_coverage(query),
        "top_coverage": sum(max(idf[t], 1.0) for t in terms if t in top_toks) / tot if terms else 0.0,
        "bm25_top_norm": (bm25_scores[0] / max(1, len(terms))) if bm25_scores else 0.0,
        "dense_top": dense_scores[0] if dense_scores else 0.0,
        "dense_margin": (dense_scores[0] - dense_scores[min(4, len(dense_scores) - 1)]) if len(dense_scores) > 1 else 0.0,
        "rerank_top": rerank_scores[0] if rerank_scores else 0.0,
    }


@dataclass
class OOCDetector:
    coef: list[float] | None = None
    intercept: float = 0.0
    mean: list[float] | None = None
    std: list[float] | None = None
    threshold: float = 0.5
    calibrated: bool = False
    info: dict | None = None

    def prob_in_corpus(self, feats: dict) -> float:
        x = np.array([feats[f] for f in FEATURES], dtype=float)
        if not self.calibrated:   # règle prudente non calibrée (signalée) : couverture lexicale
            return float(0.5 * feats["top_coverage"] + 0.5 * feats["vocab_coverage"])
        z = (x - np.array(self.mean)) / np.array(self.std)
        return float(1 / (1 + np.exp(-(z @ np.array(self.coef) + self.intercept))))

    def is_out_of_corpus(self, feats: dict) -> tuple[bool, float]:
        p = self.prob_in_corpus(feats)
        return p < self.threshold, p

    def fit(self, X_cal: list[dict], y_cal: list[int], X_val: list[dict], y_val: list[int]) -> dict:
        """y = 1 si la question est dans le corpus. Apprentissage sur calibration, seuil choisi sur validation."""
        from sklearn.linear_model import LogisticRegression
        A = np.array([[f[k] for k in FEATURES] for f in X_cal], dtype=float)
        self.mean, self.std = A.mean(0).tolist(), (A.std(0) + 1e-6).tolist()
        Z = (A - self.mean) / np.array(self.std)
        clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000).fit(Z, y_cal)
        self.coef, self.intercept, self.calibrated = clf.coef_[0].tolist(), float(clf.intercept_[0]), True
        probs = [self.prob_in_corpus(f) for f in X_val]
        best = (-1.0, 0.5)
        for th in np.linspace(0.05, 0.95, 91):
            pred = [int(p >= th) for p in probs]
            tpr = sum(p == 1 and y == 1 for p, y in zip(pred, y_val)) / max(1, sum(y_val))
            tnr = sum(p == 0 and y == 0 for p, y in zip(pred, y_val)) / max(1, len(y_val) - sum(y_val))
            bal = (tpr + tnr) / 2
            if bal > best[0] + 1e-9:
                best = (bal, float(th))
        self.threshold = best[1]
        self.info = {"n_calibration": len(y_cal), "n_validation": len(y_val), "validation_balanced_accuracy": round(best[0], 4),
                     "threshold": self.threshold, "features": list(FEATURES),
                     "coefficients": dict(zip(FEATURES, [round(c, 4) for c in self.coef]))}
        return self.info

    def save(self, path: Path) -> None:
        write_json(path, self.__dict__)

    @classmethod
    def load(cls, path: Path) -> "OOCDetector":
        d = read_json(path)
        return cls(**d) if d else cls()
