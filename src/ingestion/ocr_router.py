"""Routeur OCR : décide quelles pages et quelles images doivent passer par DeepSeek-OCR.

Principes :
  1. Le texte natif est toujours prioritaire : une page PDF ayant assez de texte natif n'est
     jamais OCRisée en entier (pas de consommation GPU inutile, pas de texte en double).
  2. Une page PDF n'est OCRisée en entier que si son texte natif est insuffisant ET qu'elle est
     dominée par des images (ou par du texte vectorisé). Ses images ne sont alors pas OCRisées
     une seconde fois séparément.
  3. Une image intégrée est candidate si elle est lisible, assez grande et non uniforme.
  4. Une même image (même SHA-256), même présente dans plusieurs documents, n'est inférée
     qu'une fois ; le résultat est ensuite relié à chaque image_id concerné.
"""

from __future__ import annotations

import math
from pathlib import Path

from .config import PipelineConfig, ProjectPaths
from .image_extractor import prepare_ocr_input, render_pdf_page
from .utils import get_logger, sha256_file, write_json, write_jsonl

log = get_logger("router")


def _mode_for_image(width: int | None, height: int | None, config: PipelineConfig) -> str:
    side = max(width or 0, height or 0)
    return config.ocr_mode_image_small if side <= config.small_image_max_side else config.ocr_mode_image_large


def page_ocr_decision(unit: dict, config: PipelineConfig) -> tuple[bool, str]:
    """Décision OCR pour une page PDF (retourne (requis, justification))."""
    n = unit.get("n_chars", 0)
    if n >= config.min_page_chars:
        return False, f"texte natif suffisant ({n} caractères)"
    if unit.get("image_coverage", 0) >= config.min_page_image_coverage:
        return True, (f"texte natif insuffisant ({n} car.) et page couverte à "
                      f"{unit['image_coverage']:.0%} par des images")
    if unit.get("n_drawings", 0) >= config.min_page_drawings_for_ocr:
        return True, f"texte natif insuffisant ({n} car.) et contenu vectoriel dense"
    if n == 0 and unit.get("n_image_placements", 0) == 0:
        return False, "page vide (ni texte, ni image)"
    return False, f"peu de texte ({n} car.) mais pas de contenu visuel dominant (titre/séparateur)"


def image_ocr_decision(img: dict, covered: bool, config: PipelineConfig) -> tuple[bool, str]:
    """Décision OCR pour une image intégrée (retourne (requis, justification))."""
    if covered:
        return False, "couverte par l'OCR pleine page"
    if not img.get("pil_readable"):
        return False, f"format {img.get('image_format')} non lisible par Pillow (vectoriel WMF/EMF…)"
    w, h = img.get("image_width") or 0, img.get("image_height") or 0
    if w < config.min_image_width or h < config.min_image_height or w * h < config.min_image_area:
        return False, f"trop petite ({w}×{h}) : icône/puce/fragment"
    if (img.get("gray_std") or 0) < config.min_image_gray_std:
        return False, f"quasi uniforme (écart-type {img.get('gray_std')})"
    return True, "image candidate (taille et contraste suffisants)"


def plan_ocr(natives: dict[str, dict], paths: ProjectPaths, config: PipelineConfig) -> dict:
    """Construit le plan OCR complet et l'écrit sur disque (tâches + décisions)."""
    page_decisions: list[dict] = []
    page_renders: list[dict] = []
    image_decisions: dict[str, dict] = {}
    tasks: dict[str, dict] = {}

    def add_task(sha: str, src: Path, mode: str, prompt: str, kind: str, link: dict, priority: float) -> str:
        task_id = f"t_{sha[:16]}_{mode}"
        if task_id not in tasks:
            inp = paths.ocr_inputs_dir / f"{sha[:16]}.png"
            dims = prepare_ocr_input(src, inp)
            tasks[task_id] = {"task_id": task_id, "sha256": sha, "input_image_path": str(inp.relative_to(paths.kb_dir)),
                              "input_width": dims["width"], "input_height": dims["height"],
                              "mode": mode, "prompt": prompt, "source_kind": kind,
                              "priority": priority, "links": []}
        tasks[task_id]["links"].append(link)
        tasks[task_id]["priority"] = max(tasks[task_id]["priority"], priority)
        return task_id

    for doc_id, nat in sorted(natives.items()):
        if nat.get("extraction_status") == "failed":
            continue
        covered_pages: set[int] = set()
        if nat["file_type"] == "pdf":
            for unit in nat["units"]:
                required, reason = page_ocr_decision(unit, config)
                page_decisions.append({"document_id": doc_id, "source_file": nat["source_file"],
                                       "page_number": unit["page_number"], "ocr_required": required,
                                       "reason": reason, "n_chars": unit.get("n_chars"),
                                       "image_coverage": unit.get("image_coverage")})
                if not required:
                    continue
                pno = unit["page_number"]
                covered_pages.add(pno)
                out = paths.kb_images / doc_id / f"page_{pno:03d}_render.png"
                if not out.exists():
                    render_pdf_page(Path(nat["classified_path"]), pno, out, config.page_render_dpi)
                sha = sha256_file(out)
                image_id = f"{doc_id}_page{pno:03d}_render"
                rec = {"image_id": image_id, "document_id": doc_id, "source_file": nat["source_file"],
                       "image_kind": "page_render", "image_path": str(out.relative_to(paths.kb_dir)),
                       "image_format": "png", "sha256": sha, "page_number": pno, "slide_number": None,
                       "paragraph_index": None, "occurrences": [{"page_number": pno}],
                       "render_dpi": config.page_render_dpi, "OCR_required": True, "ocr_route_reason": reason}
                from PIL import Image
                with Image.open(out) as im:
                    rec.update(image_width=im.width, image_height=im.height, pil_readable=True)
                rec["ocr_task_id"] = add_task(sha, out, config.ocr_mode_page, config.ocr_prompt_page, "page_render",
                                              {"image_id": image_id, "document_id": doc_id}, priority=100.0)
                rec["OCR_status"] = "queued"
                page_renders.append(rec)

        for img in nat.get("images", []):
            pages = {o.get("page_number") for o in img["occurrences"] if o.get("page_number")}
            covered = bool(pages) and pages <= covered_pages
            required, reason = image_ocr_decision(img, covered, config)
            dec = {"image_id": img["image_id"], "document_id": doc_id, "OCR_required": required,
                   "ocr_route_reason": reason, "OCR_status": "not_required", "ocr_task_id": None}
            if required:
                area = (img["image_width"] or 0) * (img["image_height"] or 0)
                priority = round((img.get("edge_density") or 0.0) * math.log10(max(area, 10)), 4)
                src = paths.kb_dir / img["image_path"]
                dec["ocr_task_id"] = add_task(img["sha256"], src,
                                              _mode_for_image(img["image_width"], img["image_height"], config),
                                              config.ocr_prompt_image, "embedded_image",
                                              {"image_id": img["image_id"], "document_id": doc_id}, priority)
                dec["OCR_status"] = "queued"
            image_decisions[img["image_id"]] = dec

    ordered = sorted(tasks.values(), key=lambda t: (-t["priority"], t["task_id"]))
    skipped = []
    if config.max_ocr_tasks is not None and len(ordered) > config.max_ocr_tasks:
        ordered, skipped = ordered[: config.max_ocr_tasks], ordered[config.max_ocr_tasks:]
        for t in skipped:
            for link in t["links"]:
                if link["image_id"] in image_decisions:
                    image_decisions[link["image_id"]].update(OCR_status="skipped_budget")
    write_jsonl(paths.ocr_tasks_file, ordered)
    plan = {"config": config.to_dict(), "page_decisions": page_decisions, "page_renders": page_renders,
            "image_decisions": image_decisions, "n_tasks": len(ordered),
            "n_tasks_skipped_budget": len(skipped),
            "n_images_linked": sum(len(t["links"]) for t in ordered)}
    write_json(paths.routing_file, plan)
    log.info("Plan OCR : %d pages à OCRiser, %d images candidates → %d inférences uniques",
             len(page_renders), sum(d["OCR_required"] for d in image_decisions.values()), len(ordered))
    return plan


def select_experiment_tasks(plan: dict, natives: dict[str, dict], paths: ProjectPaths,
                            config: PipelineConfig) -> list[dict]:
    """Choisit un petit échantillon RÉEL et représentatif pour valider DeepSeek-OCR :

      1. une page PDF dominée par une image (pas de PDF entièrement scanné dans ce dataset) ;
      2. l'image intégrée la plus « textuelle » (densité de contours maximale, sans grille) ;
      3. l'image ayant le meilleur score de grille (tableau probable) ;
      4. une page PDF riche en texte natif, rendue en image : son texte natif sert de référence
         pour un CER « proxy » (référence issue du document lui-même, rien n'est inventé).
    """
    from .utils import read_jsonl

    tasks = read_jsonl(paths.ocr_tasks_file)
    images = {i["image_id"]: i for n in natives.values() for i in n.get("images", [])}
    selected: list[dict] = []

    page_tasks = [t for t in tasks if t["source_kind"] == "page_render"]
    if page_tasks:
        selected.append({**page_tasks[0], "experiment_purpose": "page_image_dominante"})

    def feats(t):
        return images.get(t["links"][0]["image_id"], {})

    img_tasks = [t for t in tasks if t["source_kind"] == "embedded_image"]
    textish = sorted((t for t in img_tasks if (feats(t).get("grid_score") or 0) < 0.05),
                     key=lambda t: -(feats(t).get("edge_density") or 0))
    if textish:
        selected.append({**textish[0], "experiment_purpose": "image_contenant_du_texte"})
    gridish = sorted((t for t in img_tasks if (feats(t).get("grid_score") or 0) > 0),
                     key=lambda t: -(feats(t).get("grid_score") or 0))
    gridish = [t for t in gridish if t["task_id"] not in {s["task_id"] for s in selected}]
    if gridish:
        selected.append({**gridish[0], "experiment_purpose": "image_tableau_probable"})

    # Page native riche en texte et sans image → CER proxy
    best = None
    for doc_id, nat in sorted(natives.items()):
        if nat.get("file_type") != "pdf":
            continue
        for u in nat["units"]:
            if u.get("n_image_placements", 0) == 0 and 400 <= u.get("n_chars", 0) <= 2500:
                if best is None or u["n_chars"] > best[1]["n_chars"]:
                    best = (nat, u)
    if best:
        nat, u = best
        out = paths.kb_ocr / "experiment" / f"{nat['document_id']}_page{u['page_number']:03d}_cer_proxy.png"
        if not out.exists():
            render_pdf_page(Path(nat["classified_path"]), u["page_number"], out, config.page_render_dpi)
        sha = sha256_file(out)
        inp = paths.ocr_inputs_dir / f"{sha[:16]}.png"
        dims = prepare_ocr_input(out, inp)
        selected.append({"task_id": f"t_{sha[:16]}_{config.ocr_mode_page}", "sha256": sha,
                         "input_image_path": str(inp.relative_to(paths.kb_dir)),
                         "input_width": dims["width"], "input_height": dims["height"],
                         "mode": config.ocr_mode_page, "prompt": config.ocr_prompt_page,
                         "source_kind": "page_render_cer_proxy", "priority": 0,
                         "links": [{"document_id": nat["document_id"], "page_number": u["page_number"]}],
                         "experiment_purpose": "cer_proxy_page_native",
                         "reference_text": u["text_raw"],
                         "reference_origin": "couche texte native du PDF (PyMuPDF)"})
    write_jsonl(paths.ocr_experiment_tasks_file, selected)
    return selected
