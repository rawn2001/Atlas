"""Configuration centrale : arborescence du projet et paramètres du pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class ProjectPaths:
    """Toutes les chaînes de chemins du projet sont dérivées d'une seule racine."""

    root: Path

    def __post_init__(self) -> None:
        self.root = Path(self.root)

    # --- données -----------------------------------------------------------
    @property
    def data_dir(self) -> Path: return self.root / "data"
    @property
    def raw_dir(self) -> Path: return self.data_dir / "raw" / "documents_melanges"
    @property
    def classified_dir(self) -> Path: return self.data_dir / "classified"
    @property
    def kb_dir(self) -> Path: return self.data_dir / "knowledge_base"
    @property
    def kb_documents(self) -> Path: return self.kb_dir / "documents"
    @property
    def kb_text(self) -> Path: return self.kb_dir / "text"
    @property
    def kb_tables(self) -> Path: return self.kb_dir / "tables"
    @property
    def kb_images(self) -> Path: return self.kb_dir / "images"
    @property
    def kb_ocr(self) -> Path: return self.kb_dir / "ocr"
    @property
    def kb_metadata(self) -> Path: return self.kb_dir / "metadata"
    @property
    def cache_dir(self) -> Path: return self.kb_dir / "_cache"
    @property
    def native_cache_dir(self) -> Path: return self.cache_dir / "native"
    # --- code, rapports, tests ------------------------------------------------
    @property
    def src_dir(self) -> Path: return self.root / "src"
    @property
    def ingestion_dir(self) -> Path: return self.src_dir / "ingestion"
    @property
    def notebooks_dir(self) -> Path: return self.root / "notebooks"
    @property
    def reports_dir(self) -> Path: return self.root / "reports"
    @property
    def tests_dir(self) -> Path: return self.root / "tests"
    @property
    def logs_dir(self) -> Path: return self.root / "logs"
    # --- fichiers clés ------------------------------------------------------
    @property
    def registry_file(self) -> Path: return self.kb_metadata / "file_registry.json"
    @property
    def validation_file(self) -> Path: return self.kb_metadata / "validation_report.json"
    @property
    def ocr_tasks_file(self) -> Path: return self.kb_ocr / "ocr_tasks.jsonl"
    @property
    def ocr_experiment_tasks_file(self) -> Path: return self.kb_ocr / "ocr_experiment_tasks.jsonl"
    @property
    def ocr_raw_results_file(self) -> Path: return self.kb_ocr / "ocr_raw_results.jsonl"
    @property
    def ocr_inputs_dir(self) -> Path: return self.kb_ocr / "inputs"
    @property
    def routing_file(self) -> Path: return self.kb_ocr / "ocr_routing_decisions.json"

    def create_all(self) -> list[Path]:
        """Crée l'arborescence complète demandée (idempotent)."""
        dirs = [
            self.raw_dir,
            self.classified_dir / "pdf", self.classified_dir / "docx", self.classified_dir / "pptx",
            self.kb_documents, self.kb_text, self.kb_tables, self.kb_images, self.kb_ocr,
            self.kb_metadata, self.native_cache_dir, self.ocr_inputs_dir,
            self.ingestion_dir, self.notebooks_dir, self.reports_dir, self.tests_dir, self.logs_dir,
        ]
        for d in dirs:
            d.mkdir(parents=True, exist_ok=True)
        return dirs


# Modes officiels DeepSeek-OCR : (base_size, image_size, crop_mode)
OCR_MODES: dict[str, tuple[int, int, bool]] = {
    "tiny": (512, 512, False),
    "small": (640, 640, False),
    "base": (1024, 1024, False),
    "large": (1280, 1280, False),
    "gundam": (1024, 640, True),
}

# Prompts officiels (README GitHub deepseek-ai/DeepSeek-OCR)
PROMPT_DOCUMENT = "<image>\n<|grounding|>Convert the document to markdown. "
PROMPT_OTHER_IMAGE = "<image>\n<|grounding|>OCR this image. "
PROMPT_FREE_OCR = "<image>\nFree OCR. "


@dataclass
class PipelineConfig:
    """Seuils et paramètres du pipeline (tous modifiables depuis le notebook)."""

    supported_formats: tuple[str, ...] = ("pdf", "docx", "pptx")
    # --- routage OCR des pages PDF ---------------------------------------------
    min_page_chars: int = 80                  # en dessous : texte natif jugé insuffisant
    min_page_image_coverage: float = 0.5      # part de la page couverte par des images
    min_page_drawings_for_ocr: int = 200      # pages vectorielles sans texte (texte vectorisé)
    page_render_dpi: int = 144
    # --- routage OCR des images intégrées -------------------------------------
    min_image_width: int = 150
    min_image_height: int = 60
    min_image_area: int = 30_000
    min_image_gray_std: float = 8.0           # image quasi uniforme → aucune information textuelle
    max_ocr_tasks: int | None = None          # budget (None = toutes les images candidates)
    # --- DeepSeek-OCR -----------------------------------------------------------
    ocr_model_repo: str = "deepseek-ai/DeepSeek-OCR"
    ocr_model_revision: str | None = None     # None → révision « main » résolue en hash de commit
    ocr_prompt_page: str = PROMPT_DOCUMENT
    ocr_prompt_image: str = PROMPT_DOCUMENT   # markdown : conserve la structure des tableaux
    ocr_mode_page: str = "gundam"
    ocr_mode_image_small: str = "small"
    ocr_mode_image_large: str = "base"
    small_image_max_side: int = 800
    ocr_max_new_tokens: int = 2048
    ocr_dtype: str = "float16"                # T4 (Turing) : pas de BF16 matériel
    ocr_attn_implementation: str = "eager"    # FlashAttention 2 exige Ampere (sm80+)
    min_free_vram_gb: float = 9.0
    # --- doublons natif / OCR ----------------------------------------------------
    duplicate_ngram: int = 3
    duplicate_threshold: float = 0.8
    # --- tableaux natifs ----------------------------------------------------------
    min_table_rows: int = 2
    min_table_cols: int = 2
    min_table_fill_ratio: float = 0.5

    def to_dict(self) -> dict:
        return asdict(self)
