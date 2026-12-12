"""Découverte récursive des fichiers du dataset (lecture seule)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

from .utils import decode_hex_escapes, get_logger, sha256_file

log = get_logger("scanner")

# Fichiers temporaires / système produits par Office, macOS ou Windows
TEMP_PREFIXES = ("~$", "~WRL", ".~lock", "._")
SYSTEM_NAMES = {".DS_Store", "Thumbs.db", "desktop.ini"}


@dataclass
class FileRecord:
    """Description brute d'un fichier découvert, avant toute classification."""

    source_path: str          # chemin absolu d'origine (jamais modifié)
    relative_path: str        # chemin relatif au dossier du dataset
    original_name: str        # nom tel que présent sur le disque
    display_name: str         # nom décodé (« #U00e9 » → « é »)
    extension: str            # extension déclarée, en minuscules, sans le point
    size_bytes: int
    sha256: str
    is_temporary: bool        # fichier verrou/temporaire d'Office ou fichier système

    def to_dict(self) -> dict:
        return asdict(self)


def is_temporary_name(name: str) -> bool:
    """Vrai pour « ~$doc.docx », « ~WRL0003.tmp », « .DS_Store », « *.tmp »…"""
    return (name.startswith(TEMP_PREFIXES) or name in SYSTEM_NAMES
            or name.lower().endswith(".tmp"))


def scan_directory(root: Path) -> list[FileRecord]:
    """Parcourt `root` récursivement et retourne un enregistrement par fichier.

    Le tri par chemin relatif (insensible à la casse) rend l'ordre — et donc les
    identifiants attribués ensuite — stables d'une exécution à l'autre.
    """
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"Dossier du dataset introuvable : {root}")
    records: list[FileRecord] = []
    for path in root.rglob("*"):
        if not path.is_file() or "__MACOSX" in path.parts:
            continue
        name = path.name
        records.append(FileRecord(
            source_path=str(path.resolve()),
            relative_path=str(path.relative_to(root)),
            original_name=name,
            display_name=decode_hex_escapes(name),
            extension=path.suffix.lower().lstrip("."),
            size_bytes=path.stat().st_size,
            sha256=sha256_file(path),
            is_temporary=is_temporary_name(name),
        ))
    records.sort(key=lambda r: r.relative_path.casefold())
    log.info("%d fichiers découverts dans %s", len(records), root)
    return records
