"""Stockage des images extraites (PDF, DOCX, PPTX) et rendu des pages PDF pour l'OCR.

Chaque image est enregistrée une seule fois par document (déduplication SHA-256) ; ses
différentes occurrences (pages, diapositives, paragraphes) sont conservées dans
`occurrences`, ce qui préserve la traçabilité sans dupliquer les fichiers.
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter, ImageStat

from .utils import get_logger, import_pymupdf, sha256_bytes

log = get_logger("images")

Image.MAX_IMAGE_PIXELS = 200_000_000  # évite les faux positifs « decompression bomb » sur les grands scans

EXT_ALIASES = {"jpeg": "jpeg", "jpg": "jpg", "png": "png", "gif": "gif", "bmp": "bmp",
               "tif": "tiff", "tiff": "tiff", "wmf": "wmf", "emf": "emf", "jpx": "jpx",
               "jp2": "jp2", "jxr": "jxr", "svg": "svg", "webp": "webp"}


def image_features(blob: bytes) -> dict:
    """Mesures légères calculées sur une miniature (aucune inférence) :

    - dimensions, mode couleur, lisibilité par Pillow ;
    - écart-type des niveaux de gris (image uniforme ⇒ pas de texte) ;
    - densité de contours (indice grossier de présence de texte/schéma) ;
    - score de grille (lignes horizontales ET verticales longues ⇒ tableau probable).
    """
    feats = {"pil_readable": False, "image_width": None, "image_height": None, "color_mode": None,
             "gray_std": None, "edge_density": None, "grid_score": None}
    try:
        with Image.open(io.BytesIO(blob)) as im:
            im.load()
            feats.update(pil_readable=True, image_width=im.width, image_height=im.height,
                         color_mode=im.mode)
            gray = flatten_to_rgb(im).convert("L")
    except Exception:
        return feats
    thumb = gray.copy()
    thumb.thumbnail((384, 384))
    feats["gray_std"] = round(ImageStat.Stat(thumb).stddev[0], 2)
    edges = thumb.filter(ImageFilter.FIND_EDGES)
    hist = edges.histogram()
    total = max(1, sum(hist))
    feats["edge_density"] = round(sum(hist[40:]) / total, 4)
    feats["grid_score"] = round(_grid_score(thumb), 4)
    return feats


def _grid_score(gray: Image.Image) -> float:
    """Proportion de lignes ET de colonnes « longues et sombres » (heuristique de tableau)."""
    w, h = gray.size
    if w < 20 or h < 20:
        return 0.0
    dark = np.asarray(gray) < 128
    rows = int((dark.mean(axis=1) > 0.6).sum())
    cols = int((dark.mean(axis=0) > 0.6).sum())
    # fond majoritairement sombre (capture de terminal…) : le critère n'a plus de sens
    if rows > 0.5 * h or cols > 0.5 * w:
        return 0.0
    return min(rows, 30) / 30 * min(cols, 30) / 30


def flatten_to_rgb(im: Image.Image) -> Image.Image:
    """Convertit en RGB en aplatissant la transparence sur fond blanc.

    Sans cela, une capture PNG transparente devient noire et illisible pour l'OCR.
    """
    if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
        rgba = im.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.split()[-1])
        return bg
    if im.mode == "CMYK":
        return im.convert("RGB")
    return im.convert("RGB") if im.mode != "RGB" else im


class DocumentImageStore:
    """Registre des images d'un document (un registre par document → cache indépendant)."""

    def __init__(self, document_id: str, source_file: str, images_root: Path, kb_root: Path):
        self.document_id = document_id
        self.source_file = source_file
        self.doc_dir = Path(images_root) / document_id
        self.kb_root = Path(kb_root)
        self._by_sha: dict[str, str] = {}
        self.records: dict[str, dict] = {}
        self._counter = 0
        self.skipped: list[dict] = []

    def _rel(self, path: Path) -> str:
        return str(path.relative_to(self.kb_root))

    def add(self, blob: bytes, ext: str, location: dict, image_kind: str = "embedded") -> str | None:
        """Enregistre une image (ou ajoute une occurrence si elle existe déjà) ; retourne image_id."""
        if not blob:
            self.skipped.append({"reason": "image vide", **location})
            return None
        sha = sha256_bytes(blob)
        if sha in self._by_sha:
            image_id = self._by_sha[sha]
            self.records[image_id]["occurrences"].append(location)
            return image_id
        self._counter += 1
        ext = EXT_ALIASES.get(ext.lower().lstrip("."), ext.lower().lstrip(".") or "bin")
        image_id = f"{self.document_id}_img_{self._counter:03d}"
        path = self.doc_dir / f"image_{self._counter:03d}.{ext}"
        self.doc_dir.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            path.write_bytes(blob)
        rec = {
            "image_id": image_id, "document_id": self.document_id, "source_file": self.source_file,
            "image_kind": image_kind, "image_path": self._rel(path), "image_format": ext,
            "file_size": len(blob), "sha256": sha,
            "page_number": location.get("page_number"), "slide_number": location.get("slide_number"),
            "paragraph_index": location.get("paragraph_index"),
            "occurrences": [location],
            "OCR_required": None, "OCR_status": "pending_routing", "ocr_route_reason": None,
            "ocr_task_id": None,
        }
        rec.update(image_features(blob))
        self.records[image_id] = rec
        self._by_sha[sha] = image_id
        return image_id

    def to_list(self) -> list[dict]:
        return list(self.records.values())


def render_pdf_page(pdf_path: Path, page_number: int, out_path: Path, dpi: int = 144) -> dict:
    """Rend une page PDF (numérotée à partir de 1) en PNG pour l'OCR pleine page."""
    fitz = import_pymupdf()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with fitz.open(pdf_path) as doc:
        page = doc[page_number - 1]
        pix = page.get_pixmap(dpi=dpi, alpha=False)
        pix.save(str(out_path))
        return {"image_width": pix.width, "image_height": pix.height}


def prepare_ocr_input(src: Path, dst: Path) -> dict:
    """Crée une copie RGB (PNG) prête pour DeepSeek-OCR sans toucher l'image extraite d'origine."""
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        with Image.open(src) as im:
            im.load()
            flatten_to_rgb(im).save(dst, format="PNG")
    with Image.open(dst) as im:
        return {"width": im.width, "height": im.height}
