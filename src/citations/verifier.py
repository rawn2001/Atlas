"""M11 — Moteur de citations et vérification des réponses.

Pour chaque citation [S#] : existence du document, existence du chunk, cohérence page/diapositive, appartenance au
périmètre. Pour chaque affirmation (phrase) : soutien lexical par les sources citées = part des termes de contenu
de l'affirmation présents dans le texte des sources (accents repliés) ; et, si un embedder multilingue (bge-m3) est
disponible, soutien SÉMANTIQUE = cosinus maximal entre l'affirmation et les phrases des sources citées (gère la
reformulation et la traduction FR↔EN par le LLM). Le soutien retenu est le maximum des deux, avec la méthode consignée.
Statuts : supported / partial / unsupported / uncited ; une affirmation sans citation mais soutenue par une preuve du
contexte est « supported » avec la mention `implicit` (la clé de la meilleure source est ajoutée). Les lignes de
structure (titres, « Interprétation : », « Informations manquantes ») ne sont pas des affirmations factuelles.
Si la part d'affirmations soutenues est sous le seuil → refus contrôlé.

Limite : sans embedder neuronal (repli LSA), seul le contrôle lexical s'applique ; une traduction peut alors être
jugée « partial » — elle est signalée, jamais validée silencieusement.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

from core.text import content_terms, fold, split_sentences
from processing.chunk_store import ChunkStore, Scope

_CIT = re.compile(r"\[S(\d+)\]")
_META = re.compile(r"^(_?mode extractif|_?extractive mode|#+\s|\*{0,2}(informations manquantes|missing information|interprétation|interpretation)\b|\|?\s*:?-{3}|\|\s*(objet|item|critère|criterion|aspect)\s*\|)", re.I)
_HEADING = re.compile(r"^\*\*[^*]{1,80}\*\*\s*:?\s*$")


@dataclass
class Citation:
    key: str
    document_id: str
    document_name: str
    chunk_id: str
    page_number: int | None
    slide_number: int | None
    section: str | None
    excerpt: str
    extraction_method: str | None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ClaimCheck:
    claim: str
    cited: list[str]
    support: float
    status: str
    method: str = "lexical"          # lexical | semantic | implicit-lexical | implicit-semantic
    lexical: float = 0.0
    semantic: float | None = None


@dataclass
class VerificationReport:
    citations: list[Citation]
    citation_errors: list[dict]
    claims: list[ClaimCheck]
    supported_ratio: float
    verdict: str                 # verified | partially_supported | insufficient | no_claims
    should_refuse: bool
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def build_citations(evidence: list, store: ChunkStore) -> dict[str, Citation]:
    out = {}
    for e in evidence:
        c = store.chunks.get(e.chunk_id, {})
        out[e.key] = Citation(e.key, e.document_id, e.document_name, e.chunk_id, c.get("page_number"), c.get("slide_number"),
                              c.get("section_title"), (c.get("chunk_text") or "")[:300], c.get("extraction_method"))
    return out


def validate_citation(cit: Citation, store: ChunkStore, scope: Scope | None) -> list[str]:
    errs = []
    doc = store.documents.get(cit.document_id)
    if doc is None or doc.get("deleted"):
        errs.append("document inexistant")
    ch = store.chunks.get(cit.chunk_id)
    if ch is None or ch.get("deleted"):
        errs.append("chunk inexistant")
        return errs
    if ch["document_id"] != cit.document_id:
        errs.append("chunk n'appartenant pas au document cité")
    pages = set(ch.get("page_numbers") or []) | ({ch["page_number"]} if ch.get("page_number") else set())
    slides = set(ch.get("slide_numbers") or []) | ({ch["slide_number"]} if ch.get("slide_number") else set())
    if cit.page_number is not None and cit.page_number not in pages:
        errs.append(f"page {cit.page_number} incorrecte (chunk : {sorted(pages) or 'aucune'})")
    if cit.slide_number is not None and cit.slide_number not in slides:
        errs.append(f"diapositive {cit.slide_number} incorrecte (chunk : {sorted(slides) or 'aucune'})")
    if scope is not None and not scope.allows(ch):
        errs.append("source hors périmètre")
    return errs


def claim_support(claim: str, sources: list[str]) -> float:
    terms = set(content_terms(_CIT.sub("", claim)))
    if not terms:
        return 1.0
    src = set(content_terms(" ".join(sources)))
    src_fold = fold(" ".join(sources))
    hit = sum(1 for t in terms if t in src or (len(t) > 5 and t[:6] in src_fold))
    return round(hit / len(terms), 4)


def split_claims(answer_text: str) -> list[str]:
    claims = []
    for line in answer_text.splitlines():
        if _HEADING.match(line.strip()):
            continue
        line = line.strip(" -*•")
        if not line or _META.match(line):
            continue
        line = re.sub(r"^\d+[.)]\s+", "", line)
        if line.startswith("|"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            claims += [c for c in cells[1:] if len(c) > 15 and c != "—"]
            continue
        claims += split_sentences(line, 15) or ([line] if len(line) >= 15 else [])
    merged = []   # une citation isolée en fin de ligne appartient à la phrase précédente
    for c in claims:
        if merged and re.fullmatch(r"(\[S\d+\]\s*)+\.?", c.strip()):
            merged[-1] += " " + c
        else:
            merged.append(c)
    return merged


class CitationVerifier:
    def __init__(self, store: ChunkStore, support_threshold: float = 0.5, min_supported_ratio: float = 0.5,
                 embedder=None, semantic_threshold: float = 0.72) -> None:
        self.store, self.th, self.min_ratio = store, support_threshold, min_supported_ratio
        self.embedder = embedder if (embedder is not None and not getattr(embedder, "is_fallback", True)) else None
        self.sem_th = semantic_threshold

    def _semantic(self, claims: list[str], sources: dict[str, str]) -> dict:
        """Cosinus max (affirmation, phrase de source) par affirmation et par clé de source."""
        if self.embedder is None or not claims or not sources:
            return {}
        sents = [(k, x) for k, t in sources.items() for x in (split_sentences(t, 15) or [t[:500]])]
        import numpy as np
        C = self.embedder.encode([_CIT.sub("", c) for c in claims])
        S = self.embedder.encode([x for _, x in sents])
        sim = C @ S.T
        out = {}
        for i in range(len(claims)):
            best: dict[str, float] = {}
            for j, (k, _) in enumerate(sents):
                best[k] = max(best.get(k, -1.0), float(sim[i, j]))
            out[i] = best
        return out

    def verify(self, answer_text: str, citations: dict[str, Citation], scope: Scope | None = None) -> VerificationReport:
        errors = []
        for k, c in citations.items():
            for e in validate_citation(c, self.store, scope):
                errors.append({"key": k, "chunk_id": c.chunk_id, "error": e})
        unknown = sorted({f"S{n}" for n in _CIT.findall(answer_text)} - set(citations))
        errors += [{"key": k, "chunk_id": None, "error": "citation inexistante (aucune source avec cette clé)"} for k in unknown]
        bad_keys = {e["key"] for e in errors}
        texts = {k: self.store.chunks[c.chunk_id]["chunk_text"] for k, c in citations.items()
                 if k not in bad_keys and c.chunk_id in self.store.chunks}
        claims = split_claims(answer_text)
        sem = self._semantic(claims, texts)
        checks = []
        for i, cl in enumerate(claims):
            keys = [f"S{n}" for n in _CIT.findall(cl)]
            valid = [k for k in keys if k in texts]
            implicit = not keys
            pool = list(texts) if implicit else valid
            if not pool:
                checks.append(ClaimCheck(cl[:300], keys, 0.0, "unsupported" if keys else "uncited"))
                continue
            lex_by = {k: claim_support(cl, [texts[k]]) for k in pool}
            lex_all = claim_support(cl, [texts[k] for k in pool])
            sem_by = {k: v for k, v in sem.get(i, {}).items() if k in pool}
            sem_best = max(sem_by.values()) if sem_by else None
            lex_ok, sem_ok = lex_all >= self.th, sem_best is not None and sem_best >= self.sem_th
            if lex_ok or sem_ok:
                status = "supported"
            elif lex_all >= self.th / 2 or (sem_best is not None and sem_best >= self.sem_th - 0.1):
                status = "partial"
            else:
                status = "unsupported"
            method = ("semantic" if sem_ok and not lex_ok else "lexical")
            if implicit:
                if status == "supported":
                    best_key = max(pool, key=lambda k: max(lex_by[k], sem_by.get(k, -1)))
                    keys = [best_key]
                    method = "implicit-" + method
                else:
                    status = "uncited"
            checks.append(ClaimCheck(cl[:300], keys, round(max(lex_all, sem_best or 0.0), 4), status, method,
                                     round(lex_all, 4), None if sem_best is None else round(sem_best, 4)))
        n = len(checks)
        ok = sum(c.status == "supported" for c in checks)
        ratio = round(ok / n, 4) if n else 0.0
        if not n:
            verdict = "no_claims"
        elif ratio >= 0.9 and not errors:
            verdict = "verified"
        elif ratio >= self.min_ratio:
            verdict = "partially_supported"
        else:
            verdict = "insufficient"
        notes = []
        if any(c.status == "partial" for c in checks):
            notes.append("affirmation(s) partiellement soutenue(s) : à relire")
        if any(c.method.startswith("implicit") for c in checks):
            notes.append("affirmation(s) sans citation explicite rattachée(s) à la source la plus proche (implicit)")
        if self.embedder is None:
            notes.append("contrôle lexical seul (aucun embedder neuronal) : une traduction peut être jugée partielle")
        return VerificationReport(list(citations.values()), errors, checks, ratio, verdict,
                                  verdict in ("insufficient", "no_claims") or bool([e for e in errors if "hors périmètre" in e["error"]]), notes)
