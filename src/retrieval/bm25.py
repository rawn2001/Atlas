"""M4 — BM25 Okapi (implémentation propre, vérifiée contre rank_bm25 dans les tests).

- tokenisation FR/EN de `core.text.tokenize` : accents repliés, mots vides retirés, termes techniques conservés
  (c++, tcp/ip, 192.168.1.0, 802.1q, gpt-2) ;
- index inversé → recherche restreinte au périmètre sans parcourir les autres documents ;
- recherche d'expressions exactes ("…" dans la requête) sur la forme normalisée du texte ;
- ajout et suppression incrémentaux (statistiques recalculées), persistance JSON.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from pathlib import Path

from core.io import read_json, write_json
from core.text import match_key, tokenize

_PHRASE = re.compile(r"[\"«“]\s*([^\"»”]{2,}?)\s*[\"»”]")


class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.doc_tf: dict[str, Counter] = {}
        self.doc_len: dict[str, int] = {}
        self.postings: dict[str, set[str]] = defaultdict(set)
        self.raw_keys: dict[str, str] = {}

    def __len__(self) -> int:
        return len(self.doc_tf)

    @property
    def avgdl(self) -> float:
        return sum(self.doc_len.values()) / max(1, len(self.doc_len))

    def idf(self, term: str) -> float:
        n, df = len(self.doc_tf), len(self.postings.get(term, ()))
        return math.log((n - df + 0.5) / (df + 0.5) + 1.0)     # variante positive (Lucene)

    def add(self, items: list[tuple[str, str]]) -> None:
        for cid, text in items:
            if cid in self.doc_tf:
                raise ValueError(f"déjà indexé : {cid}")
            toks = tokenize(text)
            self.doc_tf[cid] = Counter(toks)
            self.doc_len[cid] = len(toks)
            self.raw_keys[cid] = match_key(text)
            for t in self.doc_tf[cid]:
                self.postings[t].add(cid)

    def remove(self, chunk_ids: list[str]) -> int:
        n = 0
        for cid in chunk_ids:
            tf = self.doc_tf.pop(cid, None)
            if tf is None:
                continue
            n += 1
            self.doc_len.pop(cid, None)
            self.raw_keys.pop(cid, None)
            for t in tf:
                self.postings[t].discard(cid)
                if not self.postings[t]:
                    del self.postings[t]
        return n

    def score_all(self, query: str, allowed: set[str] | None = None) -> dict[str, float]:
        q_terms = tokenize(query)
        scores: dict[str, float] = defaultdict(float)
        avgdl = self.avgdl or 1.0
        for t in set(q_terms):
            post = self.postings.get(t)
            if not post:
                continue
            idf = self.idf(t)
            qtf = q_terms.count(t)
            for cid in (post if allowed is None else post & allowed):
                tf = self.doc_tf[cid][t]
                denom = tf + self.k1 * (1 - self.b + self.b * self.doc_len[cid] / avgdl)
                scores[cid] += qtf * idf * tf * (self.k1 + 1) / denom
        return dict(scores)

    def search(self, query: str, k: int = 10, allowed: set[str] | None = None) -> list[tuple[str, float]]:
        phrases = [match_key(p) for p in _PHRASE.findall(query)]
        scores = self.score_all(_PHRASE.sub(lambda m: m.group(1), query), allowed)
        if phrases:   # expression exacte : seuls les chunks contenant TOUTES les expressions sont conservés
            pool = allowed if allowed is not None else set(self.doc_tf)
            exact = {c for c in pool if all(p in self.raw_keys.get(c, "") for p in phrases)}
            scores = {c: scores.get(c, 0.0) + 1.0 for c in exact}
        return sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:k]

    def query_coverage(self, query: str) -> float:
        """Part des termes de la requête présents dans le vocabulaire de l'index (signal hors-corpus)."""
        terms = set(tokenize(query))
        return sum(t in self.postings for t in terms) / len(terms) if terms else 0.0

    # ------------------------------------------------------------------ persistance
    def save(self, path: Path) -> None:
        write_json(Path(path), {"k1": self.k1, "b": self.b, "docs": {c: dict(tf) for c, tf in self.doc_tf.items()},
                                "raw_keys": self.raw_keys}, indent=0)

    @classmethod
    def load(cls, path: Path) -> "BM25Index":
        d = read_json(Path(path))
        if d is None:
            raise FileNotFoundError(path)
        idx = cls(d["k1"], d["b"])
        for cid, tf in d["docs"].items():
            idx.doc_tf[cid] = Counter(tf)
            idx.doc_len[cid] = sum(tf.values())
            for t in tf:
                idx.postings[t].add(cid)
        idx.raw_keys = d.get("raw_keys", {})
        return idx
