# Extrait VERBATIM de la cellule 105 du notebook (M2 — Cellule 12). Ne pas modifier ici : modifier le notebook puis ré-extraire.
# =====================================================================
# M2 — Cellule 12 : Recursive chunking
# =====================================================================
SENT_SPLIT = re.compile(r"(?<=[.!?؟…])\s+(?=[A-ZÀ-ÖØ-Þ0-9«\"'(\[•؀-ۿ])")
SEPARATORS = ["\n\n", "\n", "SENTENCE", " "]

def split_span(stream: str, s: int, e: int, sep: str) -> list[tuple[int, int]]:
    """Coupe [s, e) après chaque séparateur (le séparateur reste attaché au morceau précédent)."""
    text = stream[s:e]
    cuts = [m.end() for m in (SENT_SPLIT.finditer(text) if sep == "SENTENCE" else re.finditer(re.escape(sep), text))]
    bounds = [0] + [c for c in cuts if 0 < c < len(text)] + [len(text)]
    return [(s + a, s + b) for a, b in zip(bounds, bounds[1:]) if stream[s + a:s + b].strip()]

def atomic_pieces(stream, idx: TokenIndex, s, e, size, level=0):
    if idx.count(s, e) <= size:
        return [(s, e)]
    if level >= len(SEPARATORS):                                   # dernier recours : coupe aux tokens
        toks = [(a, b) for a, b in idx.offsets if a >= s and b <= e]
        return [(toks[k][0], toks[min(k + size, len(toks)) - 1][1]) for k in range(0, len(toks), size)]
    parts = split_span(stream, s, e, SEPARATORS[level])
    if len(parts) <= 1:
        return atomic_pieces(stream, idx, s, e, size, level + 1)
    out = []
    for a, b in parts:
        out += atomic_pieces(stream, idx, a, b, size, level + 1) if idx.count(a, b) > size else [(a, b)]
    return out

def recursive_chunks(size=CHUNK_SIZE, overlap=CHUNK_OVERLAP) -> list[dict]:
    chunks = []
    for doc_id in DOC_IDS:
        stream, spans = STREAMS[doc_id]
        if not stream.strip():
            continue
        idx = TokenIndex(stream)
        pieces = atomic_pieces(stream, idx, 0, len(stream), size)
        k, prev_overlap = 0, 0
        while k < len(pieces):
            j = k
            while j + 1 < len(pieces) and idx.count(pieces[k][0], pieces[j + 1][1]) <= size:
                j += 1
            s, e = pieces[k][0], pieces[j][1]
            text = stream[s:e].strip()
            if text:
                chunks.append(chunk_record(doc_id, text, "recursive", spans_overlapping(spans, s, e), {
                    "char_span_in_document_stream": [s, e], "overlap_information": {"overlap_tokens_with_previous": prev_overlap,
                                            "method": "morceaux entiers (paragraphe/ligne/phrase)"},
                    **boundary_flags(stream, s, e)}))
            if j + 1 >= len(pieces):
                break
            # début du chunk suivant : morceaux de fin entiers totalisant ≤ overlap tokens,
            # à condition que le morceau nouveau (j+1) tienne encore dans la taille cible
            nk = j + 1
            while nk - 1 > k and idx.count(pieces[nk - 1][0], e) <= overlap:
                nk -= 1
            while nk <= j and idx.count(pieces[nk][0], pieces[j + 1][1]) > size:
                nk += 1
            prev_overlap = idx.count(pieces[nk][0], e) if nk <= j else 0
            k = nk
    return finalize(chunks, "rec")

t0 = time.perf_counter()
CHUNKS_RECURSIVE = recursive_chunks()
TIME_RECURSIVE = time.perf_counter() - t0
print(f"Recursive : {len(CHUNKS_RECURSIVE)} chunks en {TIME_RECURSIVE:.1f} s (séparateurs : {SEPARATORS})")
c = next((c for c in CHUNKS_RECURSIVE if c["chunk_index"] == 1), CHUNKS_RECURSIVE[0] if CHUNKS_RECURSIVE else None)
if c: print(f"\nExemple {c['chunk_id']} ({c['token_count']} tokens) :\n{c['chunk_text'][:500]}")