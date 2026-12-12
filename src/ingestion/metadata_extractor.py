"""Métadonnées documentaires : un enregistrement complet par document, champs non applicables à null."""

from __future__ import annotations

from .utils import now_iso


def build_document_metadata(entry: dict, native: dict | None, segments: list[dict], tables: list[dict],
                            images: list[dict], ocr_results: list[dict]) -> dict:
    """Assemble les métadonnées d'un document classé.

    Règle : un champ qui ne s'applique pas au format (ex. total_slides pour un PDF) vaut None,
    il n'est jamais estimé ni inventé.
    """
    fmt = entry.get("detected_format")
    native = native or {}
    nat_segs = [s for s in segments if s["extraction_method"] == "native"]
    ocr_segs = [s for s in segments if s["extraction_method"] == "ocr"]
    native_chars = sum(len(s["text"]) for s in nat_segs)
    ocr_chars = sum(len(s["text"]) for s in ocr_segs)
    ocr_failed = [o for o in ocr_results if o["inference_status"] not in ("success", "empty_output")]
    native_status = native.get("extraction_status") if entry.get("validation_status") == "valid" else "not_extracted"
    status = native_status
    if status == "success" and ocr_failed:
        status = "partial"
    errors = list(native.get("errors", []) or [])
    if entry.get("validation_status") not in (None, "valid"):
        errors.insert(0, entry.get("validation_error") or entry.get("validation_status"))
    errors += [f"OCR {o['ocr_id']}: {o['inference_status']}" for o in ocr_failed]
    return {
        "document_id": entry.get("document_id"),
        "file_name": entry.get("classified_file_name"),
        "original_file_name": entry.get("original_name"),
        "original_relative_path": entry.get("relative_path"),
        "file_extension": fmt,
        "declared_extension": entry.get("extension"),
        "file_path": entry.get("classified_path"),
        "source_path": entry.get("source_path"),
        "file_size": entry.get("size_bytes"),
        "sha256": entry.get("sha256"),
        "mime_type": entry.get("mime_type"),
        "ingestion_date": now_iso(),
        "validation_status": entry.get("validation_status"),
        "extraction_status": status,
        "total_pages": native.get("page_count") if fmt == "pdf" else None,
        "total_slides": native.get("slide_count") if fmt == "pptx" else None,
        "total_paragraphs": native.get("paragraph_count") if fmt == "docx" else None,
        "total_sections": len(native.get("units", [])) if fmt == "docx" else None,
        "total_tables": len(tables),
        "total_native_tables": sum(t["extraction_method"] == "native" for t in tables),
        "total_ocr_tables": sum(t["extraction_method"] == "ocr" for t in tables),
        "total_images": sum(i["image_kind"] == "embedded" for i in images),
        "total_page_renders": sum(i["image_kind"] == "page_render" for i in images),
        "total_text_segments": len(segments),
        "total_native_segments": len(nat_segs),
        "total_ocr_segments": len(ocr_segs),
        "total_ocr_results": len(ocr_results),
        "total_characters": native_chars + ocr_chars,
        "native_characters": native_chars,
        "ocr_characters": ocr_chars,
        "requires_ocr": any(i.get("OCR_required") for i in images),
        "document_properties": native.get("doc_properties") or None,
        "error_message": " | ".join(e for e in errors if e) or None,
    }
