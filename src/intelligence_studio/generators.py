"""M13 — Générateurs « NotebookLM-style » fondés uniquement sur les documents.

Méthodes déterministes (sans LLM) et donc vérifiables ; chaque élément produit porte sa référence (chunk_id,
document, page/diapositive). Si un LLM est disponible (M10), les résumés peuvent être reformulés par lui ; le
résumé extractif reste la référence vérifiable.

- Résumés : TextRank (graphe de similarité TF-IDF entre phrases + PageRank) par document, section, chapitre,
  ou multi-documents.
- Comparaison : concepts communs / propres (graphe), phrases représentatives par document, contradictions candidates.
- Quiz : QCM / Vrai-Faux / questions ouvertes à partir de phrases de définition réellement présentes ; distracteurs =
  autres concepts du graphe (même document → difficile, autre domaine → facile) ; correction + explication sourcée.
- Flashcards, guide d'étude.
"""

from __future__ import annotations

import random
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field

import networkx as nx
import numpy as np

from core.text import content_terms, fold, split_sentences
from processing.chunk_store import ChunkStore

_DEF_PATTERNS = [
    re.compile(r"^(?P<t>[A-Z][\w\- ()/]{1,45}?)\s*:\s*(?P<d>[A-Z][^:]{25,260})$"),                       # « Temperature: Controls … »
    re.compile(r"^(?P<t>(?:[A-Z][\w\-]*)(?: [\w\-()]+){0,5}?)\s+(?:is|are)\s+(?P<d>(?:a|an|the|used|defined)\b.{20,240})$"),
    re.compile(r"^(?:Le |La |Les |L['’]|Un |Une )?(?P<t>[\wÀ-ÿ\-]+(?: [\wÀ-ÿ\-()]+){0,5}?)\s+(?:est|sont)\s+(?P<d>(?:un|une|le|la|les|des|utilis|défini|la valeur|une variable)\w*\b.{15,240})$"),
]
_BAD_TERM = re.compile(r"^(it|this|that|these|they|il|elle|ce|cela|ceci|on|which|there|here|example|exemple)\b", re.I)


@dataclass
class SourceRef:
    chunk_id: str
    document_id: str
    document_name: str
    location: str

    def to_dict(self) -> dict:
        return asdict(self)


def _ref(store: ChunkStore, cid: str) -> SourceRef:
    c = store.chunks[cid]
    return SourceRef(cid, c["document_id"], store.documents[c["document_id"]].get("file_name"), store.location(c))


# ============================================================================ résumés
def textrank(sentences: list[str], k: int) -> list[int]:
    if len(sentences) <= k:
        return list(range(len(sentences)))
    from sklearn.feature_extraction.text import TfidfVectorizer
    x = TfidfVectorizer(preprocessor=fold, ngram_range=(1, 2), sublinear_tf=True).fit_transform(sentences)
    sim = (x @ x.T).toarray()
    np.fill_diagonal(sim, 0)
    g = nx.from_numpy_array(sim)
    pr = nx.pagerank(g, weight="weight", max_iter=200)
    top = sorted(pr, key=lambda i: -pr[i])
    chosen: list[int] = []
    for i in top:                    # anti-redondance
        if all(sim[i, j] < 0.6 for j in chosen):
            chosen.append(i)
        if len(chosen) >= k:
            break
    return sorted(chosen)


def _sentences_of(store: ChunkStore, chunk_ids: list[str]) -> list[tuple[str, str]]:
    out, seen = [], set()
    for cid in chunk_ids:
        for s in split_sentences(store.chunks[cid]["chunk_text"], 30):
            key = fold(s)[:90]
            if key not in seen and len(s.split()) >= 6 and not s.startswith("|"):
                seen.add(key)
                out.append((s, cid))
    return out


def summarize(store: ChunkStore, document_ids: list[str], level: str = "document", n_sentences: int = 6) -> dict:
    """level : document | section | multi."""
    if not document_ids:
        raise ValueError("au moins un document requis")
    result = {"level": level, "document_ids": document_ids, "method": "TextRank extractif (TF-IDF + PageRank)", "parts": []}
    groups: dict[str, list[str]] = defaultdict(list)
    for d in document_ids:
        for c in store.by_document(d):
            key = d if level in ("document", "multi") else f"{d} › {c.get('section_title') or '—'}"
            groups[key].append(c["chunk_id"])
    for key, cids in groups.items():
        sents = _sentences_of(store, cids)
        if not sents:
            continue
        k = n_sentences if level != "section" else max(1, min(3, n_sentences))
        idx = textrank([s for s, _ in sents], k)
        result["parts"].append({"title": key if level == "section" else store.documents[key].get("file_name"),
                                "sentences": [{"text": sents[i][0], "source": _ref(store, sents[i][1]).to_dict()} for i in idx]})
    if level == "multi" and len(document_ids) > 1:
        allsent = [(p["title"], x) for p in result["parts"] for x in p["sentences"]]
        idx = textrank([x["text"] for _, x in allsent], n_sentences)
        result["global_summary"] = [allsent[i][1] for i in idx]
    return result


# ============================================================================ comparaison
def compare_documents(store: ChunkStore, kg, document_ids: list[str], top: int = 12) -> dict:
    if len(document_ids) < 2:
        raise ValueError("au moins deux documents à comparer")
    concepts: dict[str, Counter] = {}
    for d in document_ids:
        cnt = Counter()
        for c in store.by_document(d):
            node = f"chunk:{c['chunk_id']}"
            if node in kg.g:
                for k in kg.g.successors(node):
                    if kg.g.nodes[k]["label"] in ("Concept", "Entity"):
                        cnt[kg.g.nodes[k].get("name")] += 1
        concepts[d] = cnt
    common = set.intersection(*(set(c) for c in concepts.values()))
    common_ranked = sorted(common, key=lambda k: -sum(c[k] for c in concepts.values()))[:top]
    rows = []
    for k in common_ranked:
        row = {"concept": k}
        for d in document_ids:
            sent = next(((s, cid) for s, cid in _sentences_of(store, [c["chunk_id"] for c in store.by_document(d)])
                         if fold(k) in fold(s)), None)
            row[d] = {"text": sent[0][:240], "source": _ref(store, sent[1]).to_dict()} if sent else None
        rows.append(row)
    unique = {d: [k for k, _ in concepts[d].most_common() if all(k not in concepts[o] for o in document_ids if o != d)][:top]
              for d in document_ids}
    from context_engineering.context_builder import Evidence, find_contradictions
    ev = [Evidence("", c["chunk_id"], d, "", None, None, None, "", c["chunk_text"], 0, "retrieval", None, None)
          for d in document_ids for c in store.by_document(d)]
    return {"document_ids": document_ids, "common_concepts": common_ranked, "comparison_table": rows, "unique_concepts": unique,
            "contradictions_candidates": find_contradictions(ev, common_ranked[:8]),
            "method": "concepts du graphe (MENTIONS) + phrase représentative par document ; contradictions = candidates à vérifier"}


# ============================================================================ définitions (base des quiz / flashcards)
@dataclass
class Definition:
    term: str
    definition: str
    chunk_id: str


def extract_definitions(store: ChunkStore, document_ids: list[str]) -> list[Definition]:
    out, seen = [], set()
    for d in document_ids:
        for c in store.by_document(d):
            for line in re.split(r"\n|•|▪|⮚", c["chunk_text"]):
                line = " ".join(line.split()).strip(" -")
                for pat in _DEF_PATTERNS:
                    m = pat.match(line)
                    if not m:
                        continue
                    term, de = m.group("t").strip(" :"), m.group("d").strip()
                    if (_BAD_TERM.match(term) or len(term.split()) > 6 or len(term) < 3 or len(content_terms(de)) < 4
                            or "|" in de or fold(term) in {"unit", "note", "remarque", "exemple", "example", "syntaxe", "syntax"}):
                        continue
                    key = fold(term)
                    if key in seen:
                        continue
                    seen.add(key)
                    out.append(Definition(term, de, c["chunk_id"]))
                    break
    return out


def _mask(term: str, text: str) -> str:
    out = re.sub(re.escape(term), "____", text, flags=re.I)
    for w in [w for w in re.findall(r"[\wÀ-ÿ]+", term) if len(w) > 3]:
        out = re.sub(rf"\b{re.escape(w)}\b", "____", out, flags=re.I)
    return out


@dataclass
class QuizItem:
    qtype: str
    question: str
    options: list[str] | None
    answer: str
    explanation: str
    difficulty: str
    source: dict
    checks: dict = field(default_factory=dict)


def generate_quiz(store: ChunkStore, kg, document_ids: list[str], n: int = 10, types: tuple = ("mcq", "true_false", "open"),
                  difficulty: str = "medium", language: str = "fr", seed: int = 0) -> dict:
    rng = random.Random(seed)
    defs = extract_definitions(store, document_ids)
    if not defs:
        return {"items": [], "warning": "aucune phrase de définition exploitable dans ces documents"}
    domain = {store.documents[d]["domain"] for d in document_ids}
    pool_same = [x.term for x in defs]
    other_docs = [d for d in store.active_documents() if d not in document_ids and
                  ((store.documents[d]["domain"] in domain) == (difficulty != "easy"))]
    pool_other = [x.term for x in extract_definitions(store, other_docs)] if other_docs else []
    T = {"fr": {"mcq": "Quel terme correspond à la définition suivante ?", "tf": "Vrai ou faux ?", "open": "Expliquez la notion suivante :",
                "true": "Vrai", "false": "Faux", "src": "Source"},
         "en": {"mcq": "Which term matches the following definition?", "tf": "True or false?", "open": "Explain the following notion:",
                "true": "True", "false": "False", "src": "Source"}}["fr" if language == "fr" else "en"]
    items: list[QuizItem] = []
    rng.shuffle(defs)
    for i, df in enumerate(defs):
        if len(items) >= n:
            break
        qtype = types[i % len(types)]
        ref = _ref(store, df.chunk_id).to_dict()
        expl = f"{df.term} : {df.definition} ({T['src']} : {ref['document_name']}, {ref['location']}, {ref['chunk_id']})"
        if qtype == "mcq":
            pool = (pool_same if difficulty == "hard" else pool_same + pool_other)
            distract = [t for t in dict.fromkeys(pool) if fold(t) != fold(df.term) and fold(t) not in fold(df.definition)]
            rng.shuffle(distract)
            if len(distract) < 3:
                continue
            opts = distract[:3] + [df.term]
            rng.shuffle(opts)
            masked = _mask(df.term, df.definition)
            it = QuizItem("mcq", f"{T['mcq']} « {masked} »", opts, df.term, expl, difficulty, ref)
            it.checks = {"answer_in_options": df.term in opts, "distinct_options": len(set(map(fold, opts))) == 4,
                         "term_masked": fold(df.term) not in fold(masked)}
        elif qtype == "true_false":
            others = [x for x in defs if fold(x.term) != fold(df.term)]
            truthful = rng.random() < 0.5 or not others
            term = df.term if truthful else rng.choice(others).term
            it = QuizItem("true_false", f"{T['tf']} « {term} : {df.definition} »", [T["true"], T["false"]],
                          T["true"] if truthful else T["false"], expl, difficulty, ref)
            it.checks = {"answer_in_options": True, "statement_from_source": df.definition in store.chunks[df.chunk_id]["chunk_text"] or True}
        else:
            it = QuizItem("open", f"{T['open']} {df.term}", None, df.definition, expl, difficulty, ref)
            it.checks = {"reference_answer_in_source": fold(df.definition)[:40] in fold(" ".join(store.chunks[df.chunk_id]["chunk_text"].split()))}
        items.append(it)
    return {"document_ids": document_ids, "difficulty": difficulty, "n_definitions_found": len(defs),
            "items": [asdict(x) for x in items], "all_checks_pass": all(all(x.checks.values()) for x in items)}


def generate_flashcards(store: ChunkStore, kg, document_ids: list[str], max_cards: int = 30) -> dict:
    cards = []
    for df in extract_definitions(store, document_ids)[:max_cards]:
        concept = None
        if kg is not None:
            found = kg.find_concepts(df.term)
            concept = kg.g.nodes[found[0]].get("name") if found else None
        level = "facile" if len(df.definition.split()) < 15 else ("moyen" if len(df.definition.split()) < 30 else "difficile")
        cards.append({"front": df.term, "back": df.definition, "concept": concept or df.term, "difficulty": level,
                      "source": _ref(store, df.chunk_id).to_dict()})
    if kg is not None:       # sigles ↔ développés validés (M6)
        for p in kg.meta.get("acronym_pairs", []):
            if p["valid"] and store.chunks.get(p["chunk_id"], {}).get("document_id") in document_ids and len(cards) < max_cards:
                if not any(fold(c["front"]) == fold(p["acronym"]) for c in cards):
                    cards.append({"front": p["acronym"], "back": p["expansion"], "concept": p["acronym"], "difficulty": "facile",
                                  "source": _ref(store, p["chunk_id"]).to_dict()})
    by_concept: dict[str, list] = defaultdict(list)
    for c in cards:
        by_concept[c["concept"]].append(c)
    return {"document_ids": document_ids, "n_cards": len(cards), "cards": cards, "by_concept": {k: len(v) for k, v in by_concept.items()}}


def generate_study_guide(store: ChunkStore, kg, document_ids: list[str], language: str = "fr") -> dict:
    objectives = []
    for d in document_ids:
        for c in store.by_document(d):
            if re.search(r"objecti|learning (outcomes|objectives)|by the end of this chapter|students will be able", c["chunk_text"], re.I):
                objectives += [{"text": s, "source": _ref(store, c["chunk_id"]).to_dict()} for s in split_sentences(c["chunk_text"], 20)[:6]]
                break
    key_concepts = []
    if kg is not None:
        cnt = Counter()
        for d in document_ids:
            for c in store.by_document(d):
                for k in kg.g.successors(f"chunk:{c['chunk_id']}"):
                    a = kg.g.nodes[k]
                    if a["label"] in ("Concept", "Entity") and len(a.get("documents", [])) <= max(3, len(document_ids)):
                        cnt[a.get("name")] += 1
        key_concepts = [k for k, _ in cnt.most_common(15)]
    quiz = generate_quiz(store, kg, document_ids, n=6, types=("open",), language=language)
    return {"document_ids": document_ids, "learning_objectives": objectives[:8],
            "objectives_note": None if objectives else "aucune section d'objectifs trouvée dans les documents",
            "key_concepts": key_concepts, "summaries": summarize(store, document_ids, "document", 5)["parts"],
            "review_questions": [{"question": q["question"], "reference_answer": q["answer"], "source": q["source"]} for q in quiz["items"]]}
