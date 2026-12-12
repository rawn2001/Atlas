"""Identification du format réel (signatures binaires) et classification par copie."""

from __future__ import annotations

import mimetypes
import zipfile
from pathlib import Path

from .config import ProjectPaths
from .file_scanner import FileRecord
from .utils import get_logger, now_iso, safe_filename, unique_copy

log = get_logger("classifier")

SIG_PDF = b"%PDF-"
SIG_ZIP = b"PK\x03\x04"
SIG_OLE = b"\xD0\xCF\x11\xE0\xA1\xB1\x1A\xE1"   # anciens .doc/.ppt/.xls

OFFICIAL_MIME = {
    "pdf": "application/pdf",
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
}


def detect_format(path: Path) -> dict:
    """Détermine le format réel d'un fichier à partir de son contenu, pas de son extension.

    - PDF : signature « %PDF- » dans le premier kilo-octet.
    - DOCX/PPTX : archive ZIP (Office Open XML) contenant respectivement
      « word/document.xml » ou « ppt/presentation.xml ».
    - OLE2 : anciens formats binaires Office (non supportés ici).
    """
    path = Path(path)
    result = {"detected_format": "unknown", "signature": None, "detection_method": "signature",
              "mime_type": None, "details": None}
    try:
        with open(path, "rb") as f:
            head = f.read(1024)
    except OSError as exc:
        result.update(detected_format="unreadable", details=str(exc))
        return result

    result["signature"] = head[:8].hex()
    if not head:
        result.update(detected_format="empty_file", details="Fichier de 0 octet")
    elif SIG_PDF in head:
        result["detected_format"] = "pdf"
    elif head.startswith(SIG_ZIP):
        try:
            with zipfile.ZipFile(path) as zf:
                names = set(zf.namelist())
            if "word/document.xml" in names:
                result["detected_format"] = "docx"
            elif "ppt/presentation.xml" in names:
                result["detected_format"] = "pptx"
            elif "xl/workbook.xml" in names:
                result["detected_format"] = "xlsx"
            else:
                result.update(detected_format="zip", details="Archive ZIP non Office")
        except zipfile.BadZipFile as exc:
            result.update(detected_format="corrupted_zip", details=f"ZIP corrompu : {exc}")
    elif head.startswith(SIG_OLE):
        result.update(detected_format="ole_legacy_office",
                      details="Ancien format binaire Office (.doc/.ppt/.xls)")
    guessed, _ = mimetypes.guess_type(str(path))
    result["mime_type"] = OFFICIAL_MIME.get(result["detected_format"], guessed)
    return result


def classify_files(records: list[FileRecord], paths: ProjectPaths,
                   supported: tuple[str, ...] = ("pdf", "docx", "pptx")) -> list[dict]:
    """Classe chaque fichier et copie les documents supportés.

    Statuts possibles :
      - « supported »          : copié dans raw/ et classified/<format>/, reçoit un document_id ;
      - « temporary_ignored »  : fichier verrou/temporaire Office ou système ;
      - « unsupported »        : format reconnu mais hors périmètre (xlsx, .doc, zip, inconnu…) ;
      - « corrupted »          : signature attendue mais structure illisible.
    Les fichiers d'origine (/kaggle/input) ne sont jamais modifiés : seules des copies sont créées.
    """
    entries: list[dict] = []
    doc_counter = 0
    for rec in records:
        det = detect_format(Path(rec.source_path))
        fmt = det["detected_format"]
        entry = {**rec.to_dict(), **det, "status": None, "document_id": None,
                 "raw_copy_path": None, "classified_path": None, "classified_file_name": None,
                 "extension_mismatch": None, "classification_date": now_iso(), "reason": None}
        if fmt in supported:
            entry["extension_mismatch"] = rec.extension != fmt

        if rec.is_temporary:
            entry.update(status="temporary_ignored",
                         reason="Fichier temporaire/verrou Office ou fichier système (non documentaire)")
        elif fmt in ("corrupted_zip", "unreadable", "empty_file"):
            entry.update(status="corrupted", reason=det["details"])
        elif fmt not in supported:
            entry.update(status="unsupported", reason=det["details"] or f"Format non supporté : {fmt}")
        else:
            doc_counter += 1
            doc_id = f"doc_{doc_counter:03d}"
            # Nom de copie : nom décodé + extension correspondant au format réel
            clean_name = safe_filename(Path(rec.display_name).stem + "." + fmt)
            raw_copy = unique_copy(Path(rec.source_path), paths.raw_dir, clean_name, rec.sha256)
            cls_copy = unique_copy(Path(rec.source_path), paths.classified_dir / fmt, clean_name, rec.sha256)
            entry.update(status="supported", document_id=doc_id,
                         raw_copy_path=str(raw_copy), classified_path=str(cls_copy),
                         classified_file_name=cls_copy.name)
        entries.append(entry)
        log.debug("%s → %s (%s)", rec.relative_path, entry["status"], fmt)

    n_ok = sum(e["status"] == "supported" for e in entries)
    log.info("Classification : %d supportés, %d ignorés/non supportés/corrompus",
             n_ok, len(entries) - n_ok)
    return entries
