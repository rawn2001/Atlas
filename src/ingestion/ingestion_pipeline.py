"""Orchestrateur du Module 1 : découverte → classification → validation → extraction native →
routage OCR → DeepSeek-OCR → base de connaissances → rapports.

Chaque étape écrit ses résultats sur disque : une session Kaggle interrompue reprend sans
refaire le travail déjà fait (cache natif par document, résultats OCR ajoutés ligne par ligne).
"""

from __future__ import annotations

import time
from pathlib import Path

import pandas as pd

from .config import PipelineConfig, ProjectPaths
from .file_classifier import classify_files
from .file_scanner import scan_directory
from .file_validator import validate_document
from .knowledge_base_builder import KnowledgeBaseBuilder
from .native_extractor import extract_native_batch, load_all_native
from .ocr_router import plan_ocr
from .utils import get_logger, now_iso, read_json, write_json

log = get_logger("pipeline")


class IngestionPipeline:
    def __init__(self, dataset_dir: Path, paths: ProjectPaths, config: PipelineConfig | None = None):
        self.dataset_dir = Path(dataset_dir)
        self.paths = paths
        self.config = config or PipelineConfig()
        self.timings: dict[str, float] = {}

    def _timed(self, name: str, fn, *a, **kw):
        t0 = time.perf_counter()
        out = fn(*a, **kw)
        self.timings[name] = round(time.perf_counter() - t0, 2)
        return out

    # 1-3 -------------------------------------------------------------------------------
    def discover_and_classify(self) -> list[dict]:
        records = scan_directory(self.dataset_dir)
        registry = classify_files(records, self.paths, self.config.supported_formats)
        write_json(self.paths.registry_file, registry)
        return registry

    def validate(self, registry: list[dict]) -> list[dict]:
        for e in registry:
            if e["status"] != "supported":
                continue
            v = validate_document(Path(e["classified_path"]), e["detected_format"])
            e["validation_status"] = v.pop("validation_status")
            e["validation_error"] = v.pop("error_message", None)
            e["validation_details"] = v
            if e["validation_status"] == "corrupted":
                e["status_note"] = "fichier corrompu : exclu de l'extraction"
        write_json(self.paths.registry_file, registry)
        write_json(self.paths.validation_file,
                   [{k: e.get(k) for k in ("document_id", "classified_file_name", "detected_format",
                                           "validation_status", "validation_error", "validation_details")}
                    for e in registry if e["status"] == "supported"])
        return registry

    # 4-5 -------------------------------------------------------------------------------
    def extract_native(self, registry: list[dict], force: bool = False) -> dict[str, dict]:
        return extract_native_batch(registry, self.paths, self.config, force=force)

    # 6 ---------------------------------------------------------------------------------
    def route_ocr(self, natives: dict[str, dict]) -> dict:
        return plan_ocr(natives, self.paths, self.config)

    # 7 ---------------------------------------------------------------------------------
    def run_ocr(self, model_dir: Path, ocr_libs_dir: Path, gpu_indices: list[int],
                model_revision: str | None, run_tag: str = "full", tasks_file: Path | None = None) -> list[int]:
        from .deepseek_ocr import launch_workers

        tasks_file = tasks_file or self.paths.ocr_tasks_file
        return launch_workers(tasks_file, self.paths.kb_dir, model_dir, self.paths.src_dir, ocr_libs_dir,
                              gpu_indices, self.paths.logs_dir, run_tag=run_tag, dtype=self.config.ocr_dtype,
                              attn=self.config.ocr_attn_implementation, model_repo=self.config.ocr_model_repo,
                              model_revision=model_revision, min_free_vram_gb=self.config.min_free_vram_gb)

    # 8 ---------------------------------------------------------------------------------
    def build_knowledge_base(self, registry: list[dict] | None = None) -> dict:
        from .deepseek_ocr import load_raw_results

        registry = registry or read_json(self.paths.registry_file, [])
        natives = load_all_native(self.paths)
        plan = read_json(self.paths.routing_file, {})
        raw = load_raw_results(self.paths.kb_ocr)
        return KnowledgeBaseBuilder(self.paths, self.config).build(registry, natives, plan, raw)

    # 9 ---------------------------------------------------------------------------------
    def write_reports(self, registry: list[dict], kb: dict) -> dict:
        """Rapport de traitement (CSV par document + JSON de synthèse)."""
        docs = kb["documents"]
        meta = pd.DataFrame([d["metadata"] for d in docs])
        plan = read_json(self.paths.routing_file, {})
        from .deepseek_ocr import load_raw_results
        raw = load_raw_results(self.paths.kb_ocr)
        plan_task_ids = {img.get("ocr_task_id") for d in docs for img in d["images"] if img.get("ocr_task_id")}
        ocr_ops = [r for tid, r in raw.items() if tid in plan_task_ids]
        status_counts = pd.Series([e["status"] for e in registry]).value_counts().to_dict()
        fmt_counts = pd.Series([e["detected_format"] for e in registry if e["status"] == "supported"]).value_counts().to_dict()
        summary = {
            "generated_at": now_iso(),
            "dataset_dir": str(self.dataset_dir),
            "total_files_found": len(registry),
            "files_by_status": status_counts,
            "total_documents": int((pd.Series([e["status"] for e in registry]) == "supported").sum()),
            "pdf_documents": int(fmt_counts.get("pdf", 0)),
            "docx_documents": int(fmt_counts.get("docx", 0)),
            "pptx_documents": int(fmt_counts.get("pptx", 0)),
            "successfully_processed": int((meta["extraction_status"] == "success").sum()) if len(meta) else 0,
            "partially_processed": int((meta["extraction_status"] == "partial").sum()) if len(meta) else 0,
            "failed_documents": int(meta["extraction_status"].isin(["failed", "not_extracted"]).sum()) if len(meta) else 0,
            "pages_processed": int(meta["total_pages"].fillna(0).sum()) if len(meta) else 0,
            "slides_processed": int(meta["total_slides"].fillna(0).sum()) if len(meta) else 0,
            "docx_paragraphs_processed": int(meta["total_paragraphs"].fillna(0).sum()) if len(meta) else 0,
            "images_extracted": int(meta["total_images"].sum()) if len(meta) else 0,
            "pdf_pages_rendered_for_ocr": len(plan.get("page_renders", [])),
            "native_tables_extracted": int(meta["total_native_tables"].sum()) if len(meta) else 0,
            "ocr_tables_detected": int(meta["total_ocr_tables"].sum()) if len(meta) else 0,
            "rejected_native_table_candidates": kb["manifest"].get("rejected_native_table_candidates"),
            "ocr_tasks_planned": plan.get("n_tasks"),
            "ocr_operations_executed": len(ocr_ops),
            "ocr_operations_success": sum(r["inference_status"] == "success" for r in ocr_ops),
            "ocr_operations_failed": sum(r["inference_status"] not in ("success", "empty_output") for r in ocr_ops),
            "ocr_results": int(meta["total_ocr_results"].sum()) if len(meta) else 0,
            "ocr_results_flagged_duplicate_of_native": sum(o["duplicate_of_native"] for d in docs for o in d["ocr_results"]),
            "documents_requiring_ocr": int(meta["requires_ocr"].sum()) if len(meta) else 0,
            "characters_native": int(meta["native_characters"].sum()) if len(meta) else 0,
            "characters_ocr": int(meta["ocr_characters"].sum()) if len(meta) else 0,
            "total_ocr_gpu_seconds": round(sum(r.get("processing_time_s") or 0 for r in ocr_ops), 1),
            "timings_seconds": self.timings,
            "unsupported_files": [{"file": e["relative_path"], "format": e["detected_format"], "reason": e["reason"]}
                                  for e in registry if e["status"] == "unsupported"],
            "temporary_files_ignored": [e["relative_path"] for e in registry if e["status"] == "temporary_ignored"],
            "corrupted_files": [{"file": e["relative_path"], "reason": e.get("reason") or e.get("validation_error")}
                                for e in registry if e["status"] == "corrupted" or e.get("validation_status") == "corrupted"],
        }
        self.paths.reports_dir.mkdir(parents=True, exist_ok=True)
        write_json(self.paths.reports_dir / "processing_report.json", summary)
        cols = ["document_id", "file_name", "file_extension", "extraction_status", "total_pages", "total_slides",
                "total_paragraphs", "total_images", "total_page_renders", "total_native_tables", "total_ocr_tables",
                "total_text_segments", "total_ocr_results", "native_characters", "ocr_characters",
                "requires_ocr", "error_message"]
        if len(meta):
            meta[cols].to_csv(self.paths.reports_dir / "processing_report.csv", index=False, encoding="utf-8-sig")
        pd.DataFrame(registry)[["relative_path", "display_name", "extension", "detected_format", "status",
                                "document_id", "size_bytes", "reason"]] \
            .to_csv(self.paths.reports_dir / "file_classification_report.csv", index=False, encoding="utf-8-sig")
        return summary

    # -----------------------------------------------------------------------------------
    def run_all(self, run_ocr: bool = True, model_dir: Path | None = None, ocr_libs_dir: Path | None = None,
                gpu_indices: list[int] | None = None, model_revision: str | None = None,
                force_native: bool = False) -> dict:
        """Exécute (ou reprend) l'ensemble du pipeline."""
        registry = self._timed("discover_classify", self.discover_and_classify)
        registry = self._timed("validate", self.validate, registry)
        natives = self._timed("native_extraction", self.extract_native, registry, force_native)
        self._timed("ocr_routing", self.route_ocr, natives)
        if run_ocr:
            if not (model_dir and ocr_libs_dir and gpu_indices):
                raise ValueError("run_ocr=True exige model_dir, ocr_libs_dir et gpu_indices")
            codes = self._timed("ocr_inference", self.run_ocr, model_dir, ocr_libs_dir, gpu_indices, model_revision)
            log.info("Codes de sortie des workers OCR : %s", codes)
        kb = self._timed("knowledge_base", self.build_knowledge_base, registry)
        return self.write_reports(registry, kb)
