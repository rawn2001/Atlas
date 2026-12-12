"""Services de la démo construits sur la plateforme (aucune logique de RAG dupliquée) :
- `explain_unit` : mode TUTEUR — explication pédagogique d'une page / diapositive, citée ;
- `llm_quiz` : quiz QCM rédigé par le LLM local À PARTIR de passages précis, validé automatiquement ;
- helpers documents / citations / rapports Kaggle.
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

from intelligence_studio.generators import textrank
from core.text import split_sentences


# ------------------------------------------------------------------------------------------------- documents
def doc_card(store, doc_id: str, kg=None) -> dict:
    m = store.documents[doc_id]
    chunks = store.by_document(doc_id)
    k = m.get("kaggle_summary") or {}
    langs: dict[str, int] = {}
    for c in chunks:
        langs[c.get("detected_language") or "?"] = langs.get(c.get("detected_language") or "?", 0) + 1
    return {"document_id": doc_id, "title": m.get("title"), "file_name": m.get("file_name"), "file_type": m.get("file_type"),
            "domain": m.get("domain"), "source": m.get("source"), "pages": m.get("total_pages"), "slides": m.get("total_slides"),
            "paragraphs": m.get("total_paragraphs"), "chunks": len(chunks),
            "ocr_chunks": sum("ocr" in (c.get("extraction_methods") or [c.get("extraction_method")]) for c in chunks),
            "ocr_engine": m.get("ocr_engine") or ("DeepSeek-OCR (Kaggle)" if m.get("source") == "dataset" else None),
            "native_characters": m.get("native_characters") or k.get("native_characters"),
            "ocr_characters": m.get("ocr_characters") or k.get("ocr_characters"),
            "tables": m.get("total_tables"), "images": m.get("total_images"), "languages": langs,
            "language_main": max(langs, key=langs.get) if langs else None}


def unit_index(store, doc_id: str) -> list[dict]:
    """Pages / diapositives du document avec leurs chunks (navigation « diapo par diapo »)."""
    units: dict[tuple, dict] = {}
    for c in store.by_document(doc_id):
        nums = c.get("page_numbers") or ([c["page_number"]] if c.get("page_number") else [])
        kind = "page"
        if not nums:
            nums, kind = (c.get("slide_numbers") or ([c["slide_number"]] if c.get("slide_number") else [])), "slide"
        if not nums:
            nums, kind = [c["chunk_index"]], "section"
        for n in nums:
            u = units.setdefault((kind, n), {"kind": kind, "number": n, "chunk_ids": [], "title": None, "preview": ""})
            u["chunk_ids"].append(c["chunk_id"])
            u["title"] = u["title"] or c.get("section_title")
            if not u["preview"]:
                u["preview"] = " ".join(c["chunk_text"].split())[:160]
    return [units[k] for k in sorted(units, key=lambda k: (k[0], k[1]))]


def enrich_citation(store, cit: dict) -> dict:
    ch = store.chunks.get(cit.get("chunk_id"), {})
    doc = store.documents.get(cit.get("document_id"), {})
    return {**cit, "location": store.location(ch) if ch else None, "document_title": doc.get("title"), "domain": doc.get("domain"),
            "file_type": doc.get("file_type"), "excerpt_full": (ch.get("chunk_text") or "")[:900],
                        "extraction_methods": ch.get("extraction_methods"), "ocr_model": ch.get("ocr_model"), "unit": chunk_unit(ch)}


def chunk_unit(ch: dict) -> str | None:
    """Clé de navigation « page-6 » / « slide-3 » / « section-2 » vers la page exacte du document."""
    if not ch:
        return None
    for kind, many, one in (("page", "page_numbers", "page_number"), ("slide", "slide_numbers", "slide_number")):
        nums = ch.get(many) or ([ch[one]] if ch.get(one) else [])
        if nums:
            return f"{kind}-{nums[0]}"
    return f"section-{ch['chunk_index']}" if ch.get("chunk_index") is not None else None


# ------------------------------------------------------------------------------------------------- mode tuteur
TUTOR_SYSTEM = {
    "fr": ("Tu es un tuteur pédagogique. Explique le contenu fourni à un étudiant, clairement et simplement, en français. "
           "Utilise UNIQUEMENT les extraits fournis. Après chaque phrase qui reprend une information, ajoute la référence "
           "de l'extrait entre crochets, par exemple [S1]. Structure : 1) idée principale, 2) explication des notions, "
           "3) un exemple ou une analogie si les extraits le permettent, 4) « À retenir » en 3 puces. N'invente aucun fait."),
    "en": ("You are a teaching tutor. Explain the provided content to a student clearly and simply, in English. Use ONLY the "
           "provided excerpts. After each sentence that uses information, add the excerpt reference in brackets, e.g. [S1]. "
           "Structure: 1) main idea, 2) explanation of the notions, 3) an example if the excerpts allow it, 4) 'Key takeaways' "
           "as 3 bullets. Do not invent facts."),
}


def explain_unit(platform, doc_id: str, kind: str, number: int, language: str = "fr") -> dict:
    from rag.generator import normalize_citations
    store = platform.store
    unit = next((u for u in unit_index(store, doc_id) if u["kind"] == kind and int(u["number"]) == int(number)), None)
    if unit is None:
        raise KeyError(f"{kind} {number} introuvable dans {doc_id}")
    chunks = [store.chunks[c] for c in unit["chunk_ids"]][:4]
    sources = [{"key": f"S{i}", "chunk_id": c["chunk_id"], "location": store.location(c), "text": c["chunk_text"]}
               for i, c in enumerate(chunks, 1)]
    llm = platform.llm
    if getattr(llm, "is_fallback", False):          # pas de LLM : explication extractive honnête (phrases-clés citées)
        sents = [(s, src["key"]) for src in sources for s in split_sentences(src["text"], 25)]
        idx = textrank([s for s, _ in sents], 5) if sents else []
        text = "\n".join(f"- {sents[i][0]} [{sents[i][1]}]" for i in sorted(idx))
        return {"text": text or "_Aucune phrase exploitable._", "backend": llm.name, "is_fallback": True, "sources": sources, "unit": unit}
    ctx = "\n\n".join(f"[{s['key']}] ({s['location']})\n{s['text'][:1800]}" for s in sources)
    lang = "fr" if language == "fr" else "en"
    user = (f"Extraits ({'diapositive' if kind == 'slide' else kind} {number} du document « {store.documents[doc_id].get('title')} ») :\n\n"
            f"{ctx}\n\nExplique ce contenu.")
    raw = llm.chat(TUTOR_SYSTEM[lang], user, max_new_tokens=700, temperature=0.0)
    return {"text": normalize_citations(raw, len(sources)), "backend": llm.name, "is_fallback": False, "sources": sources, "unit": unit}


# ------------------------------------------------------------------------------------------------- quiz LLM
QUIZ_SYSTEM = ("You write ONE multiple-choice question for students, strictly from the given excerpt. Reply with JSON only: "
               '{"question": str, "options": [4 short distinct strings], "answer_index": 0-3, "explanation": str}. '
               "The correct answer must be stated in the excerpt; distractors must be plausible but wrong according to the excerpt. "
               "Write in the language requested.")


def _pick_chunks(store, document_ids: list[str], n: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    pool = [c for d in document_ids for c in store.by_document(d)
            if len(c["chunk_text"]) > 350 and c.get("content_type") != "table" and not c.get("duplicate_of_chunk_id")]
    pool.sort(key=lambda c: -len(set(re.findall(r"\w{5,}", c["chunk_text"].lower()))))       # passages les plus riches d'abord
    head = pool[: max(n * 3, 12)]
    rng.shuffle(head)
    return head[:n]


def llm_quiz(platform, document_ids: list[str], n: int = 5, language: str = "fr", seed: int = 0) -> dict:
    llm = platform.llm
    if getattr(llm, "is_fallback", False):
        return {"items": [], "warning": "aucun LLM chargé : utiliser le quiz extractif", "backend": llm.name}
    store, items, rejected = platform.store, [], []
    for c in _pick_chunks(store, document_ids, n + 2, seed):
        if len(items) >= n:
            break
        prompt = (f"Language: {'French' if language == 'fr' else 'English'}\nExcerpt ({store.location(c)}):\n"
                  f"{c['chunk_text'][:2200]}\n\nWrite the JSON now.")
        try:
            raw = llm.chat(QUIZ_SYSTEM, prompt, max_new_tokens=400, temperature=0.0, json_mode=True) if hasattr(llm, "num_ctx") \
                else llm.chat(QUIZ_SYSTEM, prompt, max_new_tokens=400, temperature=0.0)
            m = re.search(r"\{.*\}", raw, re.S)
            q = json.loads(m.group(0) if m else raw)
            opts = [str(o).strip() for o in q.get("options", [])]
            ai = int(q.get("answer_index", -1))
            checks = {"four_options": len(opts) == 4, "distinct_options": len({o.lower() for o in opts}) == len(opts),
                      "answer_index_valid": 0 <= ai < len(opts), "question_present": len(str(q.get("question", ""))) > 10}
            if not all(checks.values()):
                rejected.append({"chunk_id": c["chunk_id"], "checks": checks})
                continue
            items.append({"qtype": "mcq", "question": q["question"], "options": opts, "answer": opts[ai],
                          "explanation": q.get("explanation") or "", "difficulty": "llm", "checks": checks,
                          "source": {"chunk_id": c["chunk_id"], "document_id": c["document_id"],
                                     "document_name": store.documents[c["document_id"]].get("title"), "location": store.location(c),
                                     "excerpt": c["chunk_text"][:400]}})
        except Exception as exc:
            rejected.append({"chunk_id": c["chunk_id"], "error": f"{type(exc).__name__}: {str(exc)[:120]}"})
    return {"items": items, "rejected": rejected, "backend": llm.name, "document_ids": document_ids,
            "note": "questions rédigées par le LLM à partir d'un passage précis (cité) ; contrôles automatiques de format appliqués"}


# ------------------------------------------------------------------------------------------------- rapports Kaggle
def kaggle_reports(root: Path) -> dict:
    rep = root / "data" / "kaggle" / "reports"

    def j(name, default=None):
        f = rep / name
        return json.loads(f.read_text(encoding="utf-8")) if f.exists() else default
    summary = j("evaluation_summary.json", {})
    tests = j("module_test_results.json", {})
    traces = j("agent_traces.json", [])
    proc = j("processing_report.json", {})
    return {"summary": summary, "tests": {"totals": tests.get("totals"), "summary_by_module": tests.get("summary_by_module"),
                                          "failed": [t for t in tests.get("tests", []) if t.get("status") == "FAIL"]},
            "e2e": j("e2e_results.json", []), "agent_traces": traces[:12], "manifest": j("run_manifest.json", {}),
            "corpus": (proc or {}).get("corpus_inspection"), "graph": j("knowledge_graph_report.json", {})}
