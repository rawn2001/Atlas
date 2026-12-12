# Extrait VERBATIM de la cellule 103 du notebook (M2 — Cellule 11). Ne pas modifier ici : modifier le notebook puis ré-extraire.
# =====================================================================
# M2 — Cellule 11 : Fixed-size chunking (+ infrastructure commune aux 3 stratégies)
# =====================================================================
CHUNK_SIZE, CHUNK_OVERLAP, MIN_CHUNK_SIZE, MAX_CHUNK_SIZE = 500, 80, 100, 800   # valeurs de départ (tokens)
EMBED_MAX_TOKENS = 512           # limite courante des modèles d'embedding multilingues (e5, MiniLM…)

ELIGIBLE = [r for r in RECORDS if not r["exclusion_reason"]]
REC_BY_ID = {r["segment_id"]: r for r in RECORDS}
DOC_IDS = sorted({r["document_id"] for r in ELIGIBLE})
INLINE_TABLES = {t for t, p in PROCESSED_TABLES.items() if not p["also_in_page_text"]}   # DOCX, PPTX, OCR

def render_table_md(tid: str) -> str:
    p = PROCESSED_TABLES.get(tid)
    return p["markdown"] if p else f"[tableau {tid} introuvable]"

# --- Flux textuel par document (stratégies A et B) : mêmes contenus que la stratégie C ---------------
def build_stream(doc_id: str) -> tuple[str, list[dict]]:
    pieces, spans, pos = [], [], 0
    for r in [r for r in ELIGIBLE if r["document_id"] == doc_id]:
        txt = r["cleaned_text"]
        if r["element_subtype"] == "speaker_notes":
            txt = "Notes de l'orateur : " + txt
        txt = re.sub(r"\[\[TABLE:([^\]]+)\]\]", lambda m: render_table_md(m.group(1)), txt)   # tableaux OCR
        extra = [t for t in r["table_ids"] if t in INLINE_TABLES and f"[[TABLE:{t}]]" not in r["cleaned_text"]
                 and r["extraction_method"] == "native"]
        if extra:
            txt += "\n\n" + "\n\n".join(render_table_md(t) for t in extra)
        if pieces:
            pos += 2
        spans.append({"start": pos, "end": pos + len(txt), "segment_id": r["segment_id"]})
        pieces.append(txt); pos += len(txt)
    return "\n\n".join(pieces), spans

class TokenIndex:
    """Positions des tokens d'un texte : nombre de tokens d'un intervalle de caractères en O(log n)."""
    def __init__(self, text: str):
        offs = TOK.offsets(text)
        self.starts = [o[0] for o in offs]; self.ends = [o[1] for o in offs]; self.offsets = offs
    def count(self, s: int, e: int) -> int:
        return max(0, bisect.bisect_right(self.ends, e) - bisect.bisect_left(self.starts, s))

SENT_END = set(".!?؟…:;)]»\"|")
def boundary_flags(stream: str, s: int, e: int) -> dict:
    """Le chunk commence-t-il / finit-il sur une frontière (paragraphe, ligne ou phrase) ? Coupe-t-il un mot ?"""
    raw = stream[s:e]
    lead, tail = raw[:len(raw) - len(raw.lstrip())], raw[len(raw.rstrip()):]
    before = stream[:s].rstrip(" ")
    starts_ok = s == 0 or "\n" in lead or before.endswith("\n") or before[-1:] in SENT_END
    last = raw.rstrip()[-1:]
    ends_ok = e >= len(stream) or "\n" in tail or stream[e:].lstrip(" ").startswith("\n") or last in SENT_END
    mid_word = (s > 0 and stream[s - 1].isalnum() and stream[s:s + 1].isalnum()) or \
               (e < len(stream) and stream[e - 1:e].isalnum() and stream[e:e + 1].isalnum())
    return {"starts_at_boundary": bool(starts_ok), "ends_at_boundary": bool(ends_ok), "cuts_mid_word": bool(mid_word)}

def first_not_none(vals):
    return next((v for v in vals if v not in (None, "", [])), None)

def chunk_record(doc_id: str, text: str, strategy: str, seg_ids: list[str], extra: dict | None = None) -> dict:
    """Schéma unique d'un chunk (les trois stratégies produisent exactement les mêmes champs)."""
    extra = extra or {}
    recs = [REC_BY_ID[i] for i in seg_ids if i in REC_BY_ID]
    methods = sorted({r["extraction_method"] for r in recs})
    pages = sorted({r["page_number"] for r in recs if r["page_number"]})
    slides = sorted({r["slide_number"] for r in recs if r["slide_number"]})
    subtypes = {r["element_subtype"] for r in recs}
    content_type = extra.pop("content_type", None) or (
        "ocr_text" if methods == ["ocr"] else "speaker_notes" if subtypes == {"speaker_notes"}
        else "mixed" if len(methods) > 1 else "text")
    title = extra.pop("section_title", None) or first_not_none([r.get("structural_title") for r in recs])
    title_src = extra.pop("section_title_source", None) or first_not_none([r.get("structural_title_source") for r in recs if r.get("structural_title") == title])
    d = DOCS.get(doc_id, {})
    loc = (f"page {pages[0]}" if pages else f"diapositive {slides[0]}" if slides else None)
    header = " > ".join(x for x in [doc_title(doc_id), first_not_none([r.get("section_path") for r in recs]) or title, loc] if x)
    images = sorted({i for r in recs for i in ([r["image_id"]] if r["image_id"] else []) + r["image_ids"]})
    rec = {
        "chunk_id": None, "document_id": doc_id, "source_file": d.get("file_name") or (recs[0]["source_file"] if recs else None),
        "file_type": d.get("file_extension"), "document_title": doc_title(doc_id), "content_type": content_type,
        "extraction_method": methods[0] if len(methods) == 1 else ("mixed" if methods else extra.get("extraction_method")),
        "extraction_methods": methods, "ocr_model": "DeepSeek-OCR" if "ocr" in methods else None,
        "section_title": title, "section_title_source": title_src,
        "section_path": first_not_none([r.get("section_path") for r in recs]),
        "page_number": pages[0] if pages else None, "page_numbers": pages,
        "slide_number": slides[0] if slides else None, "slide_numbers": slides,
        "table_id": extra.pop("table_id", None),
        "image_id": first_not_none([r["image_id"] for r in recs if r["extraction_method"] == "ocr"]) if methods == ["ocr"] else None,
        "related_image_ids": images,
        "related_table_ids": sorted({t for r in recs for t in r["table_ids"]}),
        "ocr_ids": sorted({r["ocr_id"] for r in recs if r["ocr_id"]}),
        "original_segment_ids": list(dict.fromkeys(seg_ids)),
        "chunk_index": None, "chunk_text": text,
        "context_header": header, "text_for_embedding": f"{header}\n{text}",
        "character_count": len(text), "token_count": TOK.count(text), "tokenizer": f"{TOK.name} ({TOK.kind})",
        "chunking_strategy": strategy, "overlap_information": extra.pop("overlap_information", None),
    }
    rec.update(extra)
    return rec

def finalize(chunks: list[dict], code: str) -> list[dict]:
    """Numérote par document, relie précédent/suivant, ajoute langue et forme normalisée."""
    by_doc = defaultdict(list)
    for c in chunks:
        by_doc[c["document_id"]].append(c)
    out = []
    for doc_id in sorted(by_doc):
        lst = by_doc[doc_id]
        for i, c in enumerate(lst):
            c["chunk_index"] = i
            c["chunk_id"] = f"{doc_id}_{code}_{i + 1:04d}"
        for i, c in enumerate(lst):
            ov = c["overlap_information"] or {}
            ov.update({"previous_chunk_id": lst[i - 1]["chunk_id"] if i else None,
                       "next_chunk_id": lst[i + 1]["chunk_id"] if i + 1 < len(lst) else None})
            ov.setdefault("overlap_tokens_with_previous", 0)
            c["overlap_information"] = ov
            c["normalized_text"] = normalize_text(c["chunk_text"])
            c.update(detect_language(c["chunk_text"]))
        out += lst
    return out

STREAMS = {d: build_stream(d) for d in DOC_IDS}

def spans_overlapping(spans, s, e):
    return [sp["segment_id"] for sp in spans if sp["start"] < e and sp["end"] > s]

def fixed_size_chunks(size=CHUNK_SIZE, overlap=CHUNK_OVERLAP) -> list[dict]:
    chunks = []
    for doc_id in DOC_IDS:
        stream, spans = STREAMS[doc_id]
        offs = TOK.offsets(stream)
        if not offs:
            continue
        step, i = max(1, size - overlap), 0
        while i < len(offs):
            j = min(i + size, len(offs))
            s, e = offs[i][0], offs[j - 1][1]
            text = stream[s:e].strip()
            if text:
                chunks.append(chunk_record(doc_id, text, "fixed_size", spans_overlapping(spans, s, e), {
                    "char_span_in_document_stream": [s, e], "overlap_information": {"overlap_tokens_with_previous": min(overlap, i) if i else 0, "method": "fenêtre glissante"},
                    **boundary_flags(stream, s, e)}))
            if j == len(offs):
                break
            i += step
    return finalize(chunks, "fix")

t0 = time.perf_counter()
CHUNKS_FIXED = fixed_size_chunks()
TIME_FIXED = time.perf_counter() - t0
print(f"Fixed-size : {len(CHUNKS_FIXED)} chunks en {TIME_FIXED:.1f} s (taille {CHUNK_SIZE}, chevauchement {CHUNK_OVERLAP} tokens)")
c = next((c for c in CHUNKS_FIXED if c["chunk_index"] == 1), CHUNKS_FIXED[0] if CHUNKS_FIXED else None)  # document court : 1 seul chunk
if c: print(f"\nExemple {c['chunk_id']} ({c['token_count']} tokens, segments {c['original_segment_ids'][:4]}…) :\n{c['chunk_text'][:500]}")