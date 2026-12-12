"""OCR léger pour PC portable (démo locale) — remplace DeepSeek-OCR quand la carte graphique est trop petite.

DeepSeek-OCR demande ≈ 7 Go de VRAM (Kaggle T4) : impossible sur une RTX 2050 (4 Go). Pour les NOUVEAUX documents
importés en local, les tâches OCR planifiées par le routeur M1 (mêmes règles, mêmes images) sont exécutées par :
  1. RapidOCR (onnxruntime, CPU, `pip install rapidocr_onnxruntime`) — aucun logiciel externe ;
  2. sinon Tesseract (`pytesseract` + binaire Tesseract installé) ;
  3. sinon aucun OCR : les tâches sont marquées `skipped` (statut honnête, jamais de texte inventé).

Les résultats sont écrits au MÊME format que les workers DeepSeek-OCR (`ocr_raw_results_w0.jsonl`) afin que la
construction de la base de connaissances (M1) et le chunking (M2) restent strictement identiques.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from .utils import get_logger

log = get_logger("light_ocr")


class _RapidEngine:
    name = "RapidOCR"

    def __init__(self) -> None:
        from rapidocr_onnxruntime import RapidOCR
        self.engine = RapidOCR()

    def __call__(self, image_path: Path) -> tuple[str, float | None]:
        result, _ = self.engine(str(image_path))
        if not result:
            return "", None
        # result : [[box, text, score], …] — on reconstitue les lignes dans l'ordre de lecture (haut → bas, gauche → droite)
        rows = sorted(result, key=lambda r: (round(min(p[1] for p in r[0]) / 12), min(p[0] for p in r[0])))
        text = "\n".join(r[1] for r in rows if r[1].strip())
        conf = sum(float(r[2]) for r in rows) / len(rows)
        return text, round(conf, 4)


class _TesseractEngine:
    name = "Tesseract"

    def __init__(self, langs: str = "fra+eng") -> None:
        import pytesseract
        from PIL import Image
        pytesseract.get_tesseract_version()          # lève une erreur si le binaire est absent
        self.pt, self.Image = pytesseract, Image
        available = set(pytesseract.get_languages(config=""))
        self.langs = "+".join(lang for lang in langs.split("+") if lang in available) or "eng"

    def __call__(self, image_path: Path) -> tuple[str, float | None]:
        with self.Image.open(image_path) as im:
            return self.pt.image_to_string(im, lang=self.langs).strip(), None


def load_engine(preferred: str = "auto"):
    """Retourne (moteur | None, description). `preferred` : auto | rapidocr | tesseract | none."""
    errors = []
    order = {"auto": ["rapidocr", "tesseract"], "rapidocr": ["rapidocr"], "tesseract": ["tesseract"], "none": []}[preferred]
    for name in order:
        try:
            return (_RapidEngine() if name == "rapidocr" else _TesseractEngine()), name
        except Exception as exc:
            errors.append(f"{name}: {type(exc).__name__}: {str(exc)[:120]}")
    return None, "aucun moteur OCR léger disponible (" + "; ".join(errors) + ")" if errors else "OCR désactivé"


def run_light_ocr(tasks_file: Path, kb_dir: Path, preferred: str = "auto", progress=None) -> dict:
    """Exécute les tâches OCR planifiées par le routeur M1. Retourne un résumé honnête."""
    tasks_file, kb_dir = Path(tasks_file), Path(kb_dir)
    tasks = [json.loads(x) for x in tasks_file.read_text(encoding="utf-8").splitlines() if x.strip()] if tasks_file.exists() else []
    summary = {"tasks": len(tasks), "engine": None, "success": 0, "empty": 0, "error": 0, "skipped": 0, "seconds": 0.0}
    if not tasks:
        summary["engine"] = "aucune tâche OCR (texte natif suffisant)"
        return summary
    engine, desc = load_engine(preferred)
    summary["engine"] = engine.name if engine else desc
    if engine is None:
        summary["skipped"] = len(tasks)
        log.warning("OCR léger indisponible : %d tâche(s) non traitée(s) — %s", len(tasks), desc)
        return summary
    out = kb_dir / "ocr" / "ocr_raw_results_w0.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()
    with open(out, "a", encoding="utf-8") as f:
        for i, t in enumerate(tasks, 1):
            t0 = time.perf_counter()
            status, text, conf, err = "success", "", None, None
            try:
                text, conf = engine(kb_dir / t["input_image_path"])
                if not text.strip():
                    status = "empty_output"
            except Exception as exc:
                status, err = "error", f"{type(exc).__name__}: {exc}"[:500]
            summary[{"success": "success", "empty_output": "empty", "error": "error"}[status]] += 1
            rec = {"task_id": t["task_id"], "sha256": t.get("sha256"), "run_tag": "light", "input_image_path": t["input_image_path"],
                   "mode": t.get("mode"), "prompt": None, "ocr_model_name": engine.name, "model_repo": engine.name,
                   "model_revision": None, "dtype": None, "attn_implementation": None, "gpu_name": None, "worker_id": 0,
                   "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"), "confidence": conf, "raw_output": text,
                   "inference_status": status, "error_message": err, "processing_time_s": round(time.perf_counter() - t0, 2),
                   "peak_vram_gb": None, "recognized_text": text, "layout_blocks": []}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if progress:
                progress(i, len(tasks))
    summary["seconds"] = round(time.perf_counter() - t_all, 2)
    return summary
