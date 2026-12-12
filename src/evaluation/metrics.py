"""M15 — Métriques de recherche (jugements binaires de pertinence)."""

from __future__ import annotations

import math


def hit_at_k(relevant: set, ranked: list, k: int) -> float:
    return float(any(c in relevant for c in ranked[:k]))


def recall_at_k(relevant: set, ranked: list, k: int) -> float:
    return len(relevant & set(ranked[:k])) / len(relevant) if relevant else 0.0


def precision_at_k(relevant: set, ranked: list, k: int) -> float:
    return len(relevant & set(ranked[:k])) / k if k else 0.0


def reciprocal_rank(relevant: set, ranked: list) -> float:
    for i, c in enumerate(ranked, 1):
        if c in relevant:
            return 1.0 / i
    return 0.0


def ndcg_at_k(relevant: set, ranked: list, k: int) -> float:
    dcg = sum(1.0 / math.log2(i + 1) for i, c in enumerate(ranked[:k], 1) if c in relevant)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(relevant), k) + 1))
    return dcg / idcg if idcg else 0.0


def all_metrics(relevant: set, ranked: list, ks=(1, 3, 5, 10)) -> dict:
    m = {"MRR": reciprocal_rank(relevant, ranked)}
    for k in ks:
        m[f"Recall@{k}"] = recall_at_k(relevant, ranked, k)
        m[f"Hit@{k}"] = hit_at_k(relevant, ranked, k)
        m[f"Precision@{k}"] = precision_at_k(relevant, ranked, k)
        m[f"nDCG@{k}"] = ndcg_at_k(relevant, ranked, k)
    return m
