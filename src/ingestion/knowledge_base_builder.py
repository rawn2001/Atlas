"""Construction de la base de connaissances documentaire structurée et traçable.

Relie documents, segments de texte, tableaux, images et résultats OCR par des identifiants
stables, préfixés par le document_id (ajouter un document ne renumérote pas les autres) :

    doc_001                       document
    doc_001_seg_0001              segment de texte (natif ou OCR)
    doc_001_tbl_001               tableau natif          doc_001_tbl_ocr_001  tableau issu de l'OCR
    doc_001_img_001               image intégrée         doc_001_page005_render  rendu de page
    doc_001_ocr_001               résultat OCR relié à une image ou à une page
"""

from __future__ import annotations


import pandas as pd

from . import KB_SCHEMA_VERSION
from .config import PipelineConfig, ProjectPaths
from .metadata_extractor import build_document_metadata
from .table_extractor import make_table_record, parse_ocr_tables
from .text_cleaner import clean_text, containment
from .utils import get_logger, now_iso, read_jsonl, write_json, write_jsonl

log = get_logger("kb")

METHOD_ORDER = {"native": 0, "ocr": 1}


class KnowledgeBaseBuilder:
    def __init__(self, paths: ProjectPaths, config: PipelineConfig):
        self.paths = paths
        self.config = config

    # ------------------------------------------------------------------ images
    def _build_images(self, doc_id: str, native: dict, plan: dict, raw: dict) -> list[dict]:
        decisions = plan.get("image_decisions", {})
        images = []
        for img in native.get("images", []):
            rec = dict(img)
            rec.update(decisions.get(img["image_id"], {"OCR_required": False, "OCR_status": "not_routed"}))
            images.append(rec)
        images += [dict(r) for r in plan.get("page_renders", []) if r["document_id"] == doc_id]
        for rec in images:
            tid = rec.get("ocr_task_id")
            if not tid or rec.get("OCR_status") == "skipped_budget":
                continue
            r = raw.get(tid)
            if r is None:
                rec["OCR_status"] = "pending"
            else:
                rec["OCR_status"] = {"success": "done", "empty_output": "done_empty"}.get(r["inference_status"], "failed")
        return images

    # ------------------------------------------------------------------ position
    @staticmethod
    def _section_for_paragraph(native: dict, paragraph_index: int | None) -> int | None:
        if paragraph_index is None:
            return None
        for u in native.get("units", []):
            a, b = u.get("paragraph_index_start"), u.get("paragraph_index_end")
            if a is not None and b is not None and a <= paragraph_index <= b:
                return u.get("section_index")
        return None

    def _reference_text(self, native: dict, image: dict) -> str:
        """Texte natif des unités où l'image apparaît (référence pour la détection de doublons)."""
        units = native.get("units", [])
        ft = native.get("file_type")
        texts = []
        for occ in image.get("occurrences", []):
            if ft == "pdf" and occ.get("page_number"):
                texts.append(units[occ["page_number"] - 1].get("text_raw", ""))
            elif ft == "pptx" and occ.get("slide_number"):
                u = units[occ["slide_number"] - 1]
                texts.append((u.get("text_raw") or "") + "\n" + (u.get("notes_raw") or ""))
            elif ft == "docx":
                sec = self._section_for_paragraph(native, occ.get("paragraph_index"))
                if sec:
                    texts.append(units[sec - 1].get("text_raw", ""))
        return "\n".join(texts)

    # ------------------------------------------------------------------ document
    def build_document(self, entry: dict, native: dict, plan: dict, raw: dict) -> dict:
        doc_id, src = entry["document_id"], entry["classified_file_name"]
        ft = native.get("file_type")
        images = self._build_images(doc_id, native, plan, raw)

        # --- résultats OCR (un par image/page reliée ; inférence partagée si même SHA-256) ---
        ocr_results, ocr_tables = [], []
        first_link_of_task: dict[str, str] = {}
        for img in sorted(images, key=lambda i: i["image_id"]):
            tid = img.get("ocr_task_id")
            r = raw.get(tid) if tid else None
            if r is None or img.get("OCR_status") == "skipped_budget":
                continue
            ocr_id = f"{doc_id}_ocr_{len(ocr_results) + 1:03d}"
            text = r.get("recognized_text") or ""
            ref = self._reference_text(native, img)
            overlap = containment(text, ref, self.config.duplicate_ngram) if text and ref else 0.0
            shared = first_link_of_task.setdefault(tid, ocr_id) != ocr_id
            rec = {
                "ocr_id": ocr_id, "document_id": doc_id, "source_file": src,
                "image_id": img["image_id"], "image_kind": img["image_kind"], "image_path": img["image_path"],
                "page_number": img.get("page_number"), "slide_number": img.get("slide_number"),
                "paragraph_index": img.get("paragraph_index"),
                "section_index": self._section_for_paragraph(native, img.get("paragraph_index")) if ft == "docx" else None,
                "ocr_model_name": r.get("ocr_model_name"), "model_repo": r.get("model_repo"),
                "model_version": r.get("model_revision"), "task_id": tid, "mode": r.get("mode"),
                "prompt": r.get("prompt"), "dtype": r.get("dtype"),
                "recognized_text": text, "recognized_text_clean": clean_text(text),
                "raw_output": r.get("raw_output"), "layout_blocks": r.get("layout_blocks", []),
                "inference_status": r.get("inference_status"), "error_message": r.get("error_message"),
                "processing_time": r.get("processing_time_s"), "confidence": r.get("confidence"),
                "inference_reused_from_same_image": shared,
                "native_text_overlap": overlap,
                "duplicate_of_native": overlap >= self.config.duplicate_threshold,
            }
            ocr_results.append(rec)
            img["ocr_id"] = ocr_id
            for rows in parse_ocr_tables(text):
                t_id = f"{doc_id}_tbl_ocr_{len(ocr_tables) + 1:03d}"
                ocr_tables.append(make_table_record(
                    t_id, doc_id, src, rows, "ocr", page_number=img.get("page_number"),
                    slide_number=img.get("slide_number"), ocr_id=ocr_id, image_id=img["image_id"],
                    structure_note="Structure issue de l'OCR : à valider (cellules fusionnées = null)"))

        # --- segments natifs puis OCR, ordonnés par position dans le document ---
        segs = []
        for u in native.get("units", []):
            pos = u.get("page_number") or u.get("slide_number") or u.get("section_index") or 0
            base = {"document_id": doc_id, "source_file": src, "file_type": ft,
                    "page_number": u.get("page_number"), "slide_number": u.get("slide_number"),
                    "section_index": u.get("section_index"), "section_title": u.get("title") if ft == "docx" else None,
                    "section_path": u.get("section_path"),
                    "paragraph_index_start": u.get("paragraph_index_start"),
                    "paragraph_index_end": u.get("paragraph_index_end"),
                    "slide_title": u.get("title") if ft == "pptx" else None,
                    "unit_id": u["unit_id"], "image_ids": u.get("image_ids", []),
                    "table_ids": u.get("table_ids", []), "ocr_id": None, "image_id": None,
                    "_pos": pos, "_ord": 0}
            if (u.get("text_raw") or "").strip():
                segs.append({**base, "extraction_method": "native", "element_subtype": u["unit_type"] + "_text",
                             "text_raw": u["text_raw"], "text": clean_text(u["text_raw"])})
            if (u.get("notes_raw") or "").strip():
                segs.append({**base, "extraction_method": "native", "element_subtype": "speaker_notes",
                             "text_raw": u["notes_raw"], "text": clean_text(u["notes_raw"]), "_ord": 1})
        for o in ocr_results:
            if not o["recognized_text"].strip():
                continue
            pos = o.get("page_number") or o.get("slide_number") or o.get("section_index") or 0
            segs.append({"document_id": doc_id, "source_file": src, "file_type": ft,
                         "page_number": o.get("page_number"), "slide_number": o.get("slide_number"),
                         "section_index": o.get("section_index"), "unit_id": None,
                         "extraction_method": "ocr", "element_subtype": f"ocr_{o['image_kind']}",
                         "image_id": o["image_id"], "ocr_id": o["ocr_id"], "image_ids": [o["image_id"]],
                         "table_ids": [t["table_id"] for t in ocr_tables if t["ocr_id"] == o["ocr_id"]],
                         "duplicate_of_native": o["duplicate_of_native"],
                         "native_text_overlap": o["native_text_overlap"],
                         "text_raw": o["recognized_text"], "text": o["recognized_text_clean"],
                         "_pos": pos, "_ord": 2})
        segs.sort(key=lambda s: (s["_pos"], s["_ord"], s.get("image_id") or ""))
        for k, s in enumerate(segs, start=1):
            s["segment_id"] = f"{doc_id}_seg_{k:04d}"
            s["n_chars"] = len(s["text"])
            s.pop("_pos"), s.pop("_ord")
            s.setdefault("duplicate_of_native", False)

        tables = list(native.get("tables", [])) + ocr_tables
        metadata = build_document_metadata(entry, native, segs, tables, images, ocr_results)
        structure = {
            "document_id": doc_id, "metadata": metadata,
            "units": [{k: v for k, v in u.items() if k not in ("text_raw", "notes_raw")} |
                      {"segment_ids": [s["segment_id"] for s in segs if s.get("unit_id") == u["unit_id"]]}
                      for u in native.get("units", [])],
            "blocks": native.get("blocks"),
            "limitations": native.get("limitations", []),
        }
        return {"metadata": metadata, "segments": segs, "tables": tables, "images": images,
                "ocr_results": ocr_results, "structure": structure,
                "rejected_table_candidates": native.get("rejected_table_candidates", 0)}

    # ------------------------------------------------------------------ provenance
    @staticmethod
    def _provenance(doc: dict) -> list[dict]:
        rows = []
        for s in doc["segments"]:
            rows.append({"element_id": s["segment_id"], "element_type": "text", "document_id": s["document_id"],
                         "source_file": s["source_file"], "page_number": s["page_number"],
                         "slide_number": s["slide_number"], "section_index": s.get("section_index"),
                         "extraction_method": s["extraction_method"], "element_subtype": s["element_subtype"],
                         "image_id": s.get("image_id"), "ocr_id": s.get("ocr_id"),
                         "related_table_ids": s.get("table_ids", []), "related_image_ids": s.get("image_ids", [])})
        for t in doc["tables"]:
            rows.append({"element_id": t["table_id"], "element_type": "table", "document_id": t["document_id"],
                         "source_file": t["source_file"], "page_number": t.get("page_number"),
                         "slide_number": t.get("slide_number"), "section_index": None,
                         "extraction_method": t["extraction_method"], "element_subtype": "table",
                         "image_id": t.get("image_id"), "ocr_id": t.get("ocr_id"),
                         "related_table_ids": [], "related_image_ids": []})
        for i in doc["images"]:
            rows.append({"element_id": i["image_id"], "element_type": "image", "document_id": i["document_id"],
                         "source_file": i["source_file"], "page_number": i.get("page_number"),
                         "slide_number": i.get("slide_number"), "section_index": None,
                         "extraction_method": "native" if i["image_kind"] == "embedded" else "page_render",
                         "element_subtype": i["image_kind"], "image_id": i["image_id"], "ocr_id": i.get("ocr_id"),
                         "image_path": i["image_path"], "related_table_ids": [], "related_image_ids": []})
        for o in doc["ocr_results"]:
            rows.append({"element_id": o["ocr_id"], "element_type": "ocr_result", "document_id": o["document_id"],
                         "source_file": o["source_file"], "page_number": o.get("page_number"),
                         "slide_number": o.get("slide_number"), "section_index": o.get("section_index"),
                         "extraction_method": "ocr", "element_subtype": o["image_kind"],
                         "image_id": o["image_id"], "ocr_id": o["ocr_id"],
                         "related_table_ids": [], "related_image_ids": [o["image_id"]]})
        return rows

    # ------------------------------------------------------------------ build all
    def build(self, registry: list[dict], natives: dict[str, dict], plan: dict, raw: dict) -> dict:
        p = self.paths
        docs = []
        for entry in registry:
            if entry.get("status") != "supported":
                continue
            native = natives.get(entry["document_id"]) or {"units": [], "images": [], "tables": [],
                                                          "extraction_status": "not_extracted",
                                                          "file_type": entry["detected_format"]}
            d = self.build_document(entry, native, plan, raw)
            docs.append(d)
            write_json(p.kb_documents / f"{entry['document_id']}.json", d["structure"])

        all_meta = [d["metadata"] for d in docs]
        segments = [s for d in docs for s in d["segments"]]
        tables = [t for d in docs for t in d["tables"]]
        images = [i for d in docs for i in d["images"]]
        ocr = [o for d in docs for o in d["ocr_results"]]
        prov = [r for d in docs for r in self._provenance(d)]

        write_json(p.kb_documents / "documents.json", all_meta)
        write_jsonl(p.kb_text / "segments.jsonl", segments)
        write_jsonl(p.kb_text / "segments_native.jsonl", (s for s in segments if s["extraction_method"] == "native"))
        write_jsonl(p.kb_text / "segments_ocr.jsonl", (s for s in segments if s["extraction_method"] == "ocr"))
        write_json(p.kb_tables / "tables_native.json", [t for t in tables if t["extraction_method"] == "native"])
        write_json(p.kb_tables / "tables_ocr.json", [t for t in tables if t["extraction_method"] == "ocr"])
        write_jsonl(p.kb_tables / "tables.jsonl", tables)
        write_json(p.kb_images / "images_index.json", images)
        write_jsonl(p.kb_ocr / "ocr_results.jsonl", ocr)
        write_json(p.kb_metadata / "documents_metadata.json", all_meta)
        pd.DataFrame(all_meta).drop(columns=["document_properties"], errors="ignore") \
          .to_csv(p.kb_metadata / "documents_metadata.csv", index=False, encoding="utf-8-sig")
        write_jsonl(p.kb_metadata / "provenance.jsonl", prov)

        ids = [s["segment_id"] for s in segments] + [t["table_id"] for t in tables] + \
              [i["image_id"] for i in images] + [o["ocr_id"] for o in ocr]
        manifest = {
            "schema_version": KB_SCHEMA_VERSION, "created_at": now_iso(),
            "n_documents": len(docs), "n_segments": len(segments),
            "n_segments_native": sum(s["extraction_method"] == "native" for s in segments),
            "n_segments_ocr": sum(s["extraction_method"] == "ocr" for s in segments),
            "n_tables_native": sum(t["extraction_method"] == "native" for t in tables),
            "n_tables_ocr": sum(t["extraction_method"] == "ocr" for t in tables),
            "n_images": len(images), "n_ocr_results": len(ocr), "n_provenance_records": len(prov),
            "ids_unique": len(ids) == len(set(ids)),
            "rejected_native_table_candidates": sum(d["rejected_table_candidates"] for d in docs),
            "files": {
                "documents": "documents/documents.json", "document_structures": "documents/doc_XXX.json",
                "segments": "text/segments.jsonl", "segments_native": "text/segments_native.jsonl",
                "segments_ocr": "text/segments_ocr.jsonl", "tables": "tables/tables.jsonl",
                "tables_native": "tables/tables_native.json", "tables_ocr": "tables/tables_ocr.json",
                "images_index": "images/images_index.json", "ocr_results": "ocr/ocr_results.jsonl",
                "ocr_raw_results": "ocr/ocr_raw_results_w*.jsonl", "metadata": "metadata/documents_metadata.json",
                "provenance": "metadata/provenance.jsonl", "file_registry": "metadata/file_registry.json",
            },
            "id_conventions": {
                "document": "doc_NNN", "segment": "doc_NNN_seg_NNNN", "native_table": "doc_NNN_tbl_NNN",
                "ocr_table": "doc_NNN_tbl_ocr_NNN", "image": "doc_NNN_img_NNN",
                "page_render": "doc_NNN_pageNNN_render", "ocr_result": "doc_NNN_ocr_NNN",
            },
            "config": self.config.to_dict(),
        }
        write_json(p.kb_metadata / "kb_manifest.json", manifest)
        log.info("Base de connaissances : %d documents, %d segments, %d tableaux, %d images, %d résultats OCR",
                 len(docs), len(segments), len(tables), len(images), len(ocr))
        return {"manifest": manifest, "documents": docs}


def load_kb(paths: ProjectPaths) -> dict:
    """Recharge la base construite (utile pour les modules suivants et les tests)."""
    from .utils import read_json
    return {
        "documents": read_json(paths.kb_documents / "documents.json", []),
        "segments": read_jsonl(paths.kb_text / "segments.jsonl"),
        "tables": read_jsonl(paths.kb_tables / "tables.jsonl"),
        "images": read_json(paths.kb_images / "images_index.json", []),
        "ocr_results": read_jsonl(paths.kb_ocr / "ocr_results.jsonl"),
        "provenance": read_jsonl(paths.kb_metadata / "provenance.jsonl"),
        "manifest": read_json(paths.kb_metadata / "kb_manifest.json", {}),
    }
