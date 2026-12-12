"""Import des résultats RÉELS du run Kaggle (Modules 1 et 2, DeepSeek-OCR inclus) dans le format attendu par M3 → M15.

Entrée : `data/kaggle/resultats_par_document/<doc>/{document.json, chunks.jsonl, …}` (zip « résultats par document »
exporté du notebook Kaggle). Sortie :
- `data/knowledge_base/documents/documents.json` (métadonnées M1) ;
- `data/module2_output/chunks/final_chunks.jsonl` (chunks finaux M2, inchangés).

Aucune donnée n'est recalculée ni modifiée : les chunks sont copiés tels quels (texte natif + texte DeepSeek-OCR).
Ensuite, au premier lancement, la plateforme calcule localement les embeddings bge-m3, les index FAISS/BM25 et le graphe.
"""

from __future__ import annotations

import json
from pathlib import Path


def import_kaggle_results(project_root: Path, force: bool = False) -> dict:
    src = project_root / "data" / "kaggle" / "resultats_par_document"
    out_docs = project_root / "data" / "knowledge_base" / "documents" / "documents.json"
    out_chunks = project_root / "data" / "module2_output" / "chunks" / "final_chunks.jsonl"
    if out_chunks.exists() and out_docs.exists() and not force:
        return {"status": "already_imported", "chunks_file": str(out_chunks)}
    if not src.exists():
        raise FileNotFoundError(f"Résultats Kaggle introuvables : {src}")
    docs, n_chunks = [], 0
    out_chunks.parent.mkdir(parents=True, exist_ok=True)
    out_docs.parent.mkdir(parents=True, exist_ok=True)
    with open(out_chunks, "w", encoding="utf-8") as fc:
        for d in sorted(p for p in src.iterdir() if p.is_dir()):
            meta = json.loads((d / "document.json").read_text(encoding="utf-8"))
            m1 = meta.get("module1_metadata") or {}
            m1 = {k: v for k, v in m1.items() if k not in ("file_path", "source_path")}     # chemins Kaggle : inutiles en local
            m1.setdefault("document_id", meta["document_id"])
            m1.setdefault("file_name", meta.get("file_name"))
            m1.setdefault("file_extension", meta.get("format"))
            m1["kaggle_summary"] = {k: meta.get(k) for k in ("chunks_by_type", "chunks_by_language", "native_characters",
                                                             "ocr_characters", "chunking_strategy", "chunk_parameters")}
            docs.append(m1)
            for line in (d / "chunks.jsonl").read_text(encoding="utf-8").splitlines():
                if line.strip():
                    fc.write(line.rstrip() + "\n")
                    n_chunks += 1
    out_docs.write_text(json.dumps(docs, ensure_ascii=False, indent=1), encoding="utf-8")
    return {"status": "imported", "documents": len(docs), "chunks": n_chunks}


def kaggle_document_details(project_root: Path, document_id: str) -> dict:
    """Tableaux et résultats OCR (DeepSeek-OCR) d'un document du run Kaggle, pour l'écran « détail du document »."""
    base = project_root / "data" / "kaggle" / "resultats_par_document"
    d = next((p for p in base.glob(f"{document_id}__*") if p.is_dir()), None)
    if d is None:
        return {"tables": [], "ocr": []}

    def jl(name: str) -> list[dict]:
        f = d / name
        return [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines() if x.strip()] if f.exists() else []

    tables = [{"table_id": t.get("table_id"), "page": t.get("page_number"), "slide": t.get("slide_number"),
               "method": t.get("extraction_method"), "rows": (t.get("rows_cleaned") or t.get("rows_original") or t.get("rows") or [])[:12]}
              for t in jl("processed_tables.jsonl")]
    ocr = [{"ocr_id": o.get("ocr_id"), "page": o.get("page_number"), "slide": o.get("slide_number"), "model": o.get("ocr_model_name"),
            "status": o.get("inference_status"), "text": (o.get("recognized_text") or "")[:1200],
            "seconds": o.get("processing_time_s"), "duplicate_of_native": o.get("duplicate_of_native")}
           for o in jl("ocr_results.jsonl")]
    return {"tables": tables, "ocr": ocr}
