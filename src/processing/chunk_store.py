"""Contrat de données M2 → M3…M15 : chargement, validation et état persistant du corpus.

Le corpus « vivant » (documents + chunks + notebooks) est conservé dans artifacts/corpus/ :
- initialisé une seule fois à partir des sorties réelles des Modules 1 et 2 (jamais modifiées) ;
- enrichi par le mode NEW DOCUMENT (les anciens documents sont conservés) ;
- rechargé tel quel après un redémarrage.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

from core.config import Settings
from core.io import get_logger, read_json, read_jsonl, sha256_file, write_json, write_jsonl

log = get_logger("chunk_store")

REQUIRED_CHUNK_FIELDS = ("chunk_id", "document_id", "source_file", "file_type", "chunk_text", "chunk_index",
                         "content_type", "detected_language")


def domain_from_path(rel_path: str | None) -> str:
    if not rel_path:
        return "uploads"
    first = Path(rel_path).parts[0] if len(Path(rel_path).parts) > 1 else "uploads"
    return re.sub(r"[^a-z0-9]+", "_", first.lower()).strip("_") or "uploads"


@dataclass(frozen=True)
class Scope:
    """Périmètre documentaire d'une requête. `document_ids=None` signifie « tous les documents autorisés »."""

    mode: str = "GLOBAL"                       # GLOBAL | DOCUMENT | SELECTED_DOCUMENTS | NOTEBOOK | NEW_DOCUMENT
    document_ids: frozenset | None = None
    languages: frozenset | None = None
    content_types: frozenset | None = None
    notebook_id: str | None = None

    @staticmethod
    def of(mode: str = "GLOBAL", document_ids: Iterable[str] | None = None, languages: Iterable[str] | None = None,
           content_types: Iterable[str] | None = None, notebook_id: str | None = None) -> "Scope":
        f = lambda x: frozenset(x) if x is not None else None  # noqa: E731
        return Scope(mode, f(document_ids), f(languages), f(content_types), notebook_id)

    def allows_document(self, doc_id: str) -> bool:
        return self.document_ids is None or doc_id in self.document_ids

    def allows(self, chunk: dict) -> bool:
        if not self.allows_document(chunk["document_id"]):
            return False
        if self.languages is not None and chunk.get("detected_language") not in self.languages:
            return False
        if self.content_types is not None and chunk.get("content_type") not in self.content_types:
            return False
        return not chunk.get("deleted", False)

    @property
    def is_restricted(self) -> bool:
        return any(x is not None for x in (self.document_ids, self.languages, self.content_types))

    def to_dict(self) -> dict:
        s = lambda x: sorted(x) if x is not None else None  # noqa: E731
        return {"mode": self.mode, "document_ids": s(self.document_ids), "languages": s(self.languages),
                "content_types": s(self.content_types), "notebook_id": self.notebook_id}


@dataclass
class ChunkStore:
    chunks: dict[str, dict] = field(default_factory=dict)
    documents: dict[str, dict] = field(default_factory=dict)
    notebooks: dict[str, dict] = field(default_factory=dict)
    corpus_dir: Path | None = None

    # ------------------------------------------------------------------ chargement
    @classmethod
    def from_module_outputs(cls, settings: Settings) -> "ChunkStore":
        """Construit le corpus à partir des fichiers réels des Modules 1 et 2."""
        chunks = read_jsonl(settings.final_chunks_file)
        if not chunks:
            raise FileNotFoundError(f"Aucun chunk dans {settings.final_chunks_file} : exécuter d'abord M1 et M2.")
        docs_raw = read_json(settings.m1_kb_dir / "documents" / "documents.json", [])
        documents = {}
        for d in docs_raw:
            documents[d["document_id"]] = {
                "document_id": d["document_id"], "file_name": d.get("file_name"), "file_type": d.get("file_extension"),
                "title": Path(d.get("file_name") or d["document_id"]).stem,
                "original_relative_path": d.get("original_relative_path"),
                "domain": domain_from_path(d.get("original_relative_path")), "sha256": d.get("sha256"),
                "total_pages": d.get("total_pages"), "total_slides": d.get("total_slides"),
                "total_paragraphs": d.get("total_paragraphs"), "source": "dataset", "deleted": False,
                "native_characters": d.get("native_characters"), "ocr_characters": d.get("ocr_characters"),
                "total_tables": d.get("total_tables"), "total_images": d.get("total_images"),
                "requires_ocr": d.get("requires_ocr"), "kaggle_summary": d.get("kaggle_summary")}
        store = cls({c["chunk_id"]: c for c in chunks}, documents)
        store.notebooks = store.default_notebooks()
        return store

    @classmethod
    def load_or_init(cls, settings: Settings) -> "ChunkStore":
        corpus_dir = settings.artifacts_dir / "corpus"
        m2_sha = sha256_file(settings.final_chunks_file) if settings.final_chunks_file.exists() else None
        src = read_json(corpus_dir / "source.json", {})
        if (corpus_dir / "chunks.jsonl").exists() and m2_sha and src.get("m2_final_chunks_sha256") not in (None, m2_sha):
            log.warning("Sorties M2 modifiées depuis la création du corpus : corpus ré-initialisé (documents importés à ré-importer)")
            for f in ("chunks.jsonl", "documents.json", "notebooks.json"):
                (corpus_dir / f).unlink(missing_ok=True)
        if (corpus_dir / "chunks.jsonl").exists():
            store = cls({c["chunk_id"]: c for c in read_jsonl(corpus_dir / "chunks.jsonl")},
                        {d["document_id"]: d for d in read_json(corpus_dir / "documents.json", [])},
                        read_json(corpus_dir / "notebooks.json", {}), corpus_dir)
            log.info("Corpus rechargé depuis %s : %d documents, %d chunks", corpus_dir, len(store.documents), len(store.chunks))
            return store
        store = cls.from_module_outputs(settings)
        store.corpus_dir = corpus_dir
        store.save()
        write_json(corpus_dir / "source.json", {"m2_final_chunks_sha256": m2_sha, "final_chunks_file": str(settings.final_chunks_file)})
        log.info("Corpus initialisé depuis M1/M2 : %d documents, %d chunks", len(store.documents), len(store.chunks))
        return store

    def save(self) -> None:
        if self.corpus_dir is None:
            return
        write_jsonl(self.corpus_dir / "chunks.jsonl", (self.chunks[c] for c in self.ordered_ids(include_deleted=True)))
        write_json(self.corpus_dir / "documents.json", list(self.documents.values()))
        write_json(self.corpus_dir / "notebooks.json", self.notebooks)

    # ------------------------------------------------------------------ accès
    def default_notebooks(self) -> dict[str, dict]:
        nbs: dict[str, dict] = {}
        for d in self.documents.values():
            nid = f"nb_{d['domain']}"
            nbs.setdefault(nid, {"notebook_id": nid, "name": d["domain"], "document_ids": []})
            nbs[nid]["document_ids"].append(d["document_id"])
        return nbs

    def active_documents(self) -> list[str]:
        return sorted(d for d, m in self.documents.items() if not m.get("deleted"))

    def ordered_ids(self, include_deleted: bool = False) -> list[str]:
        ids = [c for c, ch in self.chunks.items() if include_deleted or not ch.get("deleted")]
        return sorted(ids, key=lambda c: (self.chunks[c]["document_id"], self.chunks[c]["chunk_index"]))

    def get(self, chunk_id: str) -> dict | None:
        return self.chunks.get(chunk_id)

    def by_document(self, doc_id: str) -> list[dict]:
        return sorted((c for c in self.chunks.values() if c["document_id"] == doc_id and not c.get("deleted")),
                      key=lambda c: c["chunk_index"])

    def text_of(self, chunk_id: str, field_name: str = "text_for_embedding") -> str:
        c = self.chunks[chunk_id]
        return c.get(field_name) or c.get("chunk_text") or ""

    def neighbors(self, chunk_id: str) -> list[str]:
        ov = (self.chunks.get(chunk_id) or {}).get("overlap_information") or {}
        return [n for n in (ov.get("previous_chunk_id"), ov.get("next_chunk_id")) if n and n in self.chunks]

    def allowed_ids(self, scope: Scope) -> set[str]:
        return {cid for cid, c in self.chunks.items() if scope.allows(c)}

    def notebook_documents(self, notebook_id: str) -> list[str]:
        nb = self.notebooks.get(notebook_id)
        if nb is None:
            raise KeyError(f"notebook inconnu : {notebook_id}")
        return [d for d in nb["document_ids"] if not self.documents.get(d, {}).get("deleted")]

    def location(self, chunk: dict) -> str:
        if chunk.get("page_number"):
            return f"p. {chunk['page_number']}"
        if chunk.get("slide_number"):
            return f"diapo {chunk['slide_number']}"
        if chunk.get("page_numbers"):
            return "p. " + ",".join(map(str, chunk["page_numbers"]))
        if chunk.get("slide_numbers"):
            return "diapos " + ",".join(map(str, chunk["slide_numbers"]))
        return f"section « {chunk.get('section_title') or '—'} »"

    # ------------------------------------------------------------------ mise à jour
    def next_document_id(self) -> str:
        nums = [int(m.group(1)) for d in self.documents if (m := re.match(r"doc_(\d+)$", d))]
        return f"doc_{(max(nums) + 1 if nums else 1):03d}"

    def find_by_sha(self, sha: str) -> str | None:
        return next((d for d, m in self.documents.items() if m.get("sha256") == sha and not m.get("deleted")), None)

    def add_document(self, doc_meta: dict, chunks: list[dict], notebook_id: str | None = None) -> None:
        did = doc_meta["document_id"]
        if did in self.documents and not self.documents[did].get("deleted"):
            raise ValueError(f"document déjà présent : {did}")
        for c in chunks:
            if c["chunk_id"] in self.chunks:
                raise ValueError(f"chunk_id en collision : {c['chunk_id']}")
        self.documents[did] = doc_meta
        for c in chunks:
            self.chunks[c["chunk_id"]] = c
        nid = notebook_id or "nb_uploads"
        self.notebooks.setdefault(nid, {"notebook_id": nid, "name": nid.removeprefix("nb_"), "document_ids": []})
        if did not in self.notebooks[nid]["document_ids"]:
            self.notebooks[nid]["document_ids"].append(did)
        self.save()

    def remove_document(self, doc_id: str) -> list[str]:
        """Suppression logique (traçable) : le document et ses chunks deviennent invisibles pour toutes les recherches."""
        if doc_id not in self.documents:
            raise KeyError(doc_id)
        self.documents[doc_id]["deleted"] = True
        removed = []
        for c in self.chunks.values():
            if c["document_id"] == doc_id:
                c["deleted"] = True
                removed.append(c["chunk_id"])
        self.save()
        return removed

    # ------------------------------------------------------------------ validation
    def validate(self) -> list[str]:
        issues = []
        for cid, c in self.chunks.items():
            for f in REQUIRED_CHUNK_FIELDS:
                if f not in c:
                    issues.append(f"{cid}: champ manquant {f}")
            if c.get("document_id") not in self.documents:
                issues.append(f"{cid}: document inconnu {c.get('document_id')}")
            if not str(cid).startswith(str(c.get("document_id"))):
                issues.append(f"{cid}: préfixe d'identifiant incohérent")
            if c.get("file_type") == "pdf" and not (c.get("page_number") or c.get("page_numbers")):
                issues.append(f"{cid}: chunk PDF sans page")
            if c.get("file_type") == "pptx" and not (c.get("slide_number") or c.get("slide_numbers")):
                issues.append(f"{cid}: chunk PPTX sans diapositive")
            if not (c.get("chunk_text") or "").strip():
                issues.append(f"{cid}: texte vide")
        per_doc = defaultdict(list)
        for c in self.chunks.values():
            per_doc[c["document_id"]].append(c["chunk_index"])
        for d, idx in per_doc.items():
            if len(idx) != len(set(idx)):
                issues.append(f"{d}: chunk_index dupliqués")
        return issues
