"""Fonctions utilitaires partagées : logging, hachage, noms de fichiers sûrs, E/S JSON/JSONL."""

from __future__ import annotations

import hashlib
import json
import logging
import re
import shutil
import sys
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator

LOGGER_NAME = "pka.ingestion"


def setup_logging(log_file: Path | None = None, level: int = logging.INFO) -> logging.Logger:
    """Configure un logger unique (console + fichier optionnel), sans doublons de handlers."""
    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(level)
    logger.propagate = False
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s", "%H:%M:%S")
    if not any(isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler)
               for h in logger.handlers):
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(fmt)
        logger.addHandler(sh)
    if log_file is not None:
        log_file = Path(log_file)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        already = any(isinstance(h, logging.FileHandler) and Path(h.baseFilename) == log_file.resolve()
                      for h in logger.handlers)
        if not already:
            fh = logging.FileHandler(log_file, encoding="utf-8")
            fh.setFormatter(fmt)
            logger.addHandler(fh)
    return logger


def get_logger(name: str | None = None) -> logging.Logger:
    """Retourne un logger enfant du logger du projet."""
    return logging.getLogger(LOGGER_NAME if name is None else f"{LOGGER_NAME}.{name}")


def now_iso() -> str:
    """Horodatage ISO 8601 en UTC."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    """SHA-256 d'un fichier, lu par blocs pour limiter la mémoire."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


_HEX_ESCAPE = re.compile(r"#U([0-9a-fA-F]{4})")


def decode_hex_escapes(name: str) -> str:
    """Décode les séquences « #U00e9 » produites par certains outils d'archivage (→ « é »)."""
    return _HEX_ESCAPE.sub(lambda m: chr(int(m.group(1), 16)), name)


_FORBIDDEN = re.compile(r'[\\/:*?"<>|\x00-\x1f]')


def safe_filename(name: str, max_len: int = 150) -> str:
    """Nom de fichier sûr : conserve les lettres accentuées/arabes, remplace les caractères interdits."""
    name = unicodedata.normalize("NFC", decode_hex_escapes(name))
    name = _FORBIDDEN.sub("_", name).strip().strip(".")
    name = re.sub(r"\s+", " ", name)
    if len(name) > max_len:
        stem, dot, ext = name.rpartition(".")
        if dot and len(ext) <= 6:
            name = stem[: max_len - len(ext) - 1] + "." + ext
        else:
            name = name[:max_len]
    return name or "fichier_sans_nom"


def unique_copy(src: Path, dst_dir: Path, file_name: str, src_hash: str | None = None) -> Path:
    """Copie `src` dans `dst_dir` sans jamais écraser un fichier différent.

    - Si un fichier de même nom ET de même contenu existe déjà → réutilisé (ré-exécution idempotente).
    - Si le nom existe avec un contenu différent → suffixe « _2 », « _3 »…
    """
    dst_dir.mkdir(parents=True, exist_ok=True)
    src_hash = src_hash or sha256_file(src)
    stem, ext = Path(file_name).stem, Path(file_name).suffix
    candidate = dst_dir / file_name
    k = 1
    while candidate.exists():
        if sha256_file(candidate) == src_hash:
            return candidate
        k += 1
        candidate = dst_dir / f"{stem}_{k}{ext}"
    shutil.copy2(src, candidate)
    return candidate


def _json_default(o: Any) -> Any:
    if isinstance(o, Path):
        return str(o)
    if isinstance(o, (set, tuple)):
        return list(o)
    if hasattr(o, "item"):  # scalaires numpy
        return o.item()
    raise TypeError(f"Type non sérialisable : {type(o)}")


def write_json(path: Path, obj: Any) -> Path:
    """Écriture JSON atomique (fichier temporaire puis renommage)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=_json_default)
    tmp.replace(path)
    return path


def read_json(path: Path, default: Any = None) -> Any:
    path = Path(path)
    if not path.exists():
        return default
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_jsonl(path: Path, rows: Iterable[dict]) -> int:
    """Écrit un fichier JSONL complet (atomique) ; retourne le nombre de lignes."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    n = 0
    with open(tmp, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, default=_json_default) + "\n")
            n += 1
    tmp.replace(path)
    return n


def append_jsonl(path: Path, row: dict) -> None:
    """Ajoute une ligne et force l'écriture disque (reprise possible après coupure)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False, default=_json_default) + "\n")
        f.flush()


def read_jsonl(path: Path) -> list[dict]:
    """Lit un JSONL en ignorant une éventuelle dernière ligne tronquée (coupure de session)."""
    path = Path(path)
    if not path.exists():
        return []
    rows: list[dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                get_logger("utils").warning("Ligne JSONL illisible ignorée dans %s", path.name)
    return rows


def iter_chunks(seq: list, size: int) -> Iterator[list]:
    for i in range(0, len(seq), size):
        yield seq[i: i + size]


def import_pymupdf():
    """Importe PyMuPDF sous son nom moderne (« pymupdf ») ou historique (« fitz »)."""
    try:
        import pymupdf  # PyMuPDF >= 1.24.3
        return pymupdf
    except ImportError:  # pragma: no cover - anciennes versions
        import fitz
        return fitz
