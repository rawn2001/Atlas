"""M10 — Génération de réponses fondées sur les preuves (RAG).

Règles imposées au LLM (et respectées par construction par le repli extractif) : n'utiliser que les sources,
citer [S#] après chaque affirmation, respecter le périmètre, répondre dans la langue de la question, distinguer
faits et interprétations, signaler les informations manquantes, structurer les réponses multi-documents.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

from context_engineering.context_builder import Context
from core.text import content_terms, fold, split_sentences

from .llm import BaseLLM, ExtractiveBackend

FORMATS = ("short", "detailed", "teaching", "comparison_table", "structured_list", "summary")
DEFAULT_FORMAT = {"fact": "short", "definition": "short", "explanation": "teaching", "comparison": "comparison_table",
                  "relationship": "structured_list", "multi_document": "structured_list", "analytical": "detailed",
                  "summary": "summary"}

SYSTEM = {
    "fr": ("Tu es un assistant d'étude. Réponds UNIQUEMENT à partir des SOURCES fournies. Après chaque affirmation, "
           "cite la ou les sources sous la forme [S1], [S2]. N'invente aucun contenu, aucune page, aucune source. "
           "Si les sources ne permettent pas de répondre (entièrement ou en partie), écris-le explicitement dans une "
           "section « Informations manquantes ». Sépare les faits tirés des sources de tes interprétations (préfixe "
           "« Interprétation : »). Réponds en français, même si les sources sont en anglais. Format des citations : "
           "exactement [S1], [S2] (une paire de crochets par source), placé à la fin de CHAQUE phrase factuelle. "
           "Exemple : « RIP utilise le nombre de sauts comme métrique [S1]. »"),
    "en": ("You are a study assistant. Answer ONLY from the provided SOURCES. After every claim cite the source(s) as "
           "[S1], [S2]. Never invent content, pages or sources. If the sources do not (fully) answer, say so explicitly "
           "in a 'Missing information' section. Separate facts from the sources from your interpretations (prefix "
           "'Interpretation:'). Answer in English. Citation format: exactly [S1], [S2] (one pair of brackets per source), "
           "at the end of EVERY factual sentence. Example: 'Grid computing is a form of distributed computing [S1].'"),
}
FORMAT_HINT = {
    "short": {"fr": "Format : réponse courte (2 à 4 phrases).", "en": "Format: short answer (2-4 sentences)."},
    "detailed": {"fr": "Format : réponse détaillée et structurée.", "en": "Format: detailed, structured answer."},
    "teaching": {"fr": "Format : explication pédagogique, étape par étape, avec un exemple tiré des sources.",
                 "en": "Format: step-by-step teaching explanation with an example taken from the sources."},
    "comparison_table": {"fr": "Format : tableau comparatif markdown (une ligne par critère, une colonne par objet comparé), puis synthèse.",
                         "en": "Format: markdown comparison table (one row per criterion, one column per compared item), then a synthesis."},
    "structured_list": {"fr": "Format : liste structurée, regroupée par document.", "en": "Format: structured list grouped by document."},
    "summary": {"fr": "Format : résumé en points clés.", "en": "Format: bullet-point summary."},
}
LABELS = {"fr": {"missing": "Informations manquantes", "mode": "Mode extractif (aucun LLM disponible) : extraits cités dans leur langue d'origine, sans reformulation.",
                 "nothing": "Les documents autorisés ne contiennent pas d'information permettant de répondre à cette question.",
                 "synth": "Synthèse", "item": "Objet", "sources_say": "Ce que disent les sources"},
          "en": {"missing": "Missing information", "mode": "Extractive mode (no LLM available): excerpts quoted in their original language, not rephrased.",
                 "nothing": "The authorised documents contain no information that answers this question.",
                 "synth": "Synthesis", "item": "Item", "sources_say": "What the sources say"}}

_CIT = re.compile(r"\[S(\d+)\]")
_CIT_GROUP = re.compile(r"[\[(（【]\s*((?:sources?|src)?\s*:?\s*S?\s*\d+(?:\s*(?:,|;|et|and|&|-)\s*S?\s*\d+)*)\s*[\])）】]", re.I)


def normalize_citations(text: str, n_sources: int) -> str:
    """Ramène les variantes produites par les LLM ([S1, S2], (S1), [Source 1], [1]…) au format canonique [S1][S2].
    Un numéro hors de 1..n_sources est laissé tel quel : il sera compté comme citation inexistante par M11."""
    def repl(m: re.Match) -> str:
        inner = m.group(1)
        if not re.search(r"S\s*\d|source|src", inner, re.I) and not re.fullmatch(r"\s*\d+\s*(?:,\s*\d+\s*)*", inner):
            return m.group(0)
        nums = [int(x) for x in re.findall(r"\d+", inner)]
        if re.search(r"\d\s*-\s*S?\s*\d", inner) and len(nums) == 2 and nums[0] < nums[1] <= n_sources:
            nums = list(range(nums[0], nums[1] + 1))           # [S1-S3]
        if not nums or (not re.search(r"S\s*\d|source|src", inner, re.I) and any(x > n_sources for x in nums)):
            return m.group(0)                                    # « [2024] », « (3) » : pas une citation
        return "".join(f"[S{x}]" for x in nums)
    return _CIT_GROUP.sub(repl, text)


@dataclass
class Answer:
    text: str
    language: str
    format: str
    backend: str
    is_fallback: bool
    citations: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    refused: bool = False
    refusal_reason: str | None = None
    raw_text: str | None = None
    draft_withheld: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def _lang(lang: str) -> str:
    return "fr" if lang == "fr" else "en"


class AnswerGenerator:
    def __init__(self, llm: BaseLLM, max_new_tokens: int = 512, temperature: float = 0.0) -> None:
        self.llm, self.max_new_tokens, self.temperature = llm, max_new_tokens, temperature

    def refuse(self, language: str, reason: str) -> Answer:
        L = LABELS[_lang(language)]
        return Answer(L["nothing"], language, "short", self.llm.name, self.llm.is_fallback, [], [reason], True, reason)

    def generate(self, ctx: Context, language: str, intent: str, fmt: str | None = None) -> Answer:
        fmt = fmt or DEFAULT_FORMAT.get(intent, "detailed")
        if fmt not in FORMATS:
            raise ValueError(f"format inconnu : {fmt}")
        if not ctx.evidence:
            return self.refuse(language, "aucune preuve dans le périmètre")
        if isinstance(self.llm, ExtractiveBackend):
            return self._extractive(ctx, language, fmt)
        lg = _lang(language)
        raw = self.llm.chat(SYSTEM[lg] + " " + FORMAT_HINT[fmt][lg], ctx.render(), self.max_new_tokens, self.temperature)
        text = normalize_citations(raw, len(ctx.evidence))
        valid = {e.key for e in ctx.evidence}
        cited = sorted({f"S{n}" for n in _CIT.findall(text)}, key=lambda s: int(s[1:]))
        missing = [m.strip() for m in re.findall(r"(?:Informations manquantes|Missing information)\s*:?\s*(.+)", text)]
        ans = Answer(text, language, fmt, self.llm.name, False, [c for c in cited if c in valid], missing)
        ans.raw_text = raw          # brouillon brut conservé pour l'audit (jamais affiché comme réponse)
        return ans

    # ---------------------------------------------------------------- repli extractif
    @staticmethod
    def _best_sentences(question: str, ctx: Context, n: int, target: str | None = None, exclude: set | None = None) -> list[tuple[str, str, float]]:
        q = set(content_terms(question))
        tq = set(content_terms(target)) if target else set()
        scored = []
        for rank, e in enumerate(ctx.evidence):
            for s in split_sentences(e.text, 20):
                terms = set(content_terms(s))
                ov = len(q & terms) + (2 * len(tq & terms) if tq else 0)
                if tq and not (tq & terms) and not (target and fold(target) in fold(s)):
                    continue
                if not ov or (exclude and fold(s)[:80] in exclude):
                    continue
                n_words = len(s.split())
                title_like = n_words < 6 or not re.search(r"[.!?;:,]|\b(est|sont|is|are|permet|allows?|uses?|utilise|consiste|means?)\b", s, re.I)
                score = ov / (len(q) or 1) + 0.25 * (ov / max(4, len(terms))) - (0.6 if title_like else 0) - 0.04 * rank
                scored.append((s, e.key, score))
        scored.sort(key=lambda x: -x[2])
        seen, out = set(exclude or ()), []
        for s, k, sc in scored:
            key = fold(s)[:80]
            if key not in seen:
                seen.add(key)
                out.append((s, k, sc))
            if len(out) >= n:
                break
        return out

    def _extractive(self, ctx: Context, language: str, fmt: str) -> Answer:
        L = LABELS[_lang(language)]
        lines, missing = [f"_{L['mode']}_", ""], []
        n = {"short": 2, "detailed": 5, "teaching": 5, "summary": 6, "structured_list": 6, "comparison_table": 3}[fmt]
        targets = sorted({e.target for e in ctx.evidence if e.target})
        if fmt == "comparison_table" and len(targets) >= 2:
            lines += [f"| {L['item']} | {L['sources_say']} |", "|---|---|"]
            used: set = set()
            for t in targets:
                sents = self._best_sentences(ctx.question, ctx, n, t, used)
                used |= {fold(x)[:80] for x, _, _ in sents}
                if not sents:
                    missing.append(t)
                    lines.append(f"| {t} | — |")
                else:
                    cell = " ".join(f"{s} [{k}]" for s, k, _ in sents).replace("|", "/")
                    lines.append(f"| {t} | {cell} |")
            if ctx.commonalities:
                lines += ["", f"**{L['synth']}** — concepts communs (graphe) : {', '.join(ctx.commonalities[:8])}"]
        else:
            subs = ctx.sub_questions if len(ctx.sub_questions) > 1 else [ctx.question]
            for sq in subs:
                sents = self._best_sentences(sq, ctx, n)
                if not sents:
                    missing.append(sq)
                    continue
                if len(subs) > 1:
                    lines.append(f"**{sq}**")
                if fmt == "short":
                    lines.append(" ".join(f"{s} [{k}]" for s, k, _ in sents))
                elif fmt == "structured_list":
                    by_doc: dict[str, list] = {}
                    keymap = ctx.evidence_map()
                    for s, k, _ in sents:
                        by_doc.setdefault(keymap[k].document_name, []).append(f"{s} [{k}]")
                    for d, ss in by_doc.items():
                        lines.append(f"- **{d}**")
                        lines += [f"  - {x}" for x in ss]
                else:
                    lines += [f"- {s} [{k}]" for s, k, _ in sents]
        if missing:
            lines += ["", f"**{L['missing']}** : " + " ; ".join(missing)]
        text = "\n".join(lines).strip()
        cited = sorted({f"S{x}" for x in _CIT.findall(text)}, key=lambda s: int(s[1:]))
        if not cited:
            return self.refuse(language, "aucune phrase des preuves ne répond à la question")
        return Answer(text, language, fmt, self.llm.name, True, cited, missing)
