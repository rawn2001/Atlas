"""M6 — Schéma du Knowledge Graph : types de nœuds, propriétés, identifiants stables, relations et contraintes.

Identifiants (stables, dérivés des identifiants M1/M2 ou d'une forme normalisée) :
  Document  doc:<document_id>                 Section  sec:<document_id>:<hash8(titre normalisé)>
  Page      page:<document_id>:<n>            Slide    slide:<document_id>:<n>
  Chunk     chunk:<chunk_id>                  Table    table:<table_id>          Image  image:<image_id>
  Concept   concept:<forme canonique>         Entity   entity:<type>:<forme canonique>
"""

from __future__ import annotations

import hashlib

from core.text import match_key

NODE_TYPES = {
    "Document": {"key": "id", "props": ["document_id", "title", "file_name", "file_type", "domain"]},
    "Section": {"key": "id", "props": ["document_id", "title"]},
    "Page": {"key": "id", "props": ["document_id", "number"]},
    "Slide": {"key": "id", "props": ["document_id", "number"]},
    "Chunk": {"key": "id", "props": ["chunk_id", "document_id", "chunk_index", "language", "content_type", "page", "slide", "section"]},
    "Concept": {"key": "id", "props": ["name", "aliases", "df", "documents", "source_methods"]},
    "Entity": {"key": "id", "props": ["name", "entity_type", "aliases", "df", "documents"]},
    "Table": {"key": "id", "props": ["table_id", "document_id"]},
    "Image": {"key": "id", "props": ["image_id", "document_id"]},
}

# relation → (types source, types cible, méthode de construction documentée)
RELATIONS = {
    "HAS_SECTION": ({"Document"}, {"Section"}, "titre de section des chunks M2 (styles DOCX, titre de diapo, heuristique PDF signalée par M2)"),
    "HAS_PAGE": ({"Document"}, {"Page"}, "page_number / page_numbers des chunks (PDF)"),
    "HAS_SLIDE": ({"Document"}, {"Slide"}, "slide_number / slide_numbers des chunks (PPTX)"),
    "HAS_CHUNK": ({"Document"}, {"Chunk"}, "document_id du chunk"),
    "CONTAINS": ({"Section", "Page", "Slide"}, {"Chunk"}, "localisation du chunk"),
    "NEXT": ({"Chunk"}, {"Chunk"}, "ordre chunk_index dans le document (overlap_information.next_chunk_id)"),
    "MENTIONS": ({"Chunk"}, {"Concept", "Entity"}, "occurrence lexicale normalisée de la forme ou d'un alias dans le chunk"),
    "RELATED_TO": ({"Concept", "Entity"}, {"Concept", "Entity"}, "patrons explicites uniquement (sigle↔développé, « X is a Y », « X est un Y ») avec chunk de preuve"),
    "CO_OCCURS_WITH": ({"Concept", "Entity"}, {"Concept", "Entity"}, "co-occurrence dans un même chunk, count ≥ seuil et NPMI ≥ seuil ; relation STATISTIQUE, pas sémantique"),
    "SIMILAR_TO": ({"Chunk"}, {"Chunk"}, "cosinus des embeddings ≥ seuil, top-k par chunk, documents différents (modèle consigné)"),
    "REFERENCES": ({"Chunk"}, {"Table", "Image"}, "table_id / related_table_ids / image_id / related_image_ids des chunks M2"),
    "DUPLICATE_OF": ({"Chunk"}, {"Chunk"}, "duplicate_of_chunk_id calculé par M2 (texte identique)"),
}

CONSTRAINTS_CYPHER = [f"CREATE CONSTRAINT {lbl.lower()}_id IF NOT EXISTS FOR (n:{lbl}) REQUIRE n.id IS UNIQUE" for lbl in NODE_TYPES]
INDEXES_CYPHER = [
    "CREATE INDEX chunk_doc IF NOT EXISTS FOR (n:Chunk) ON (n.document_id)",
    "CREATE INDEX concept_name IF NOT EXISTS FOR (n:Concept) ON (n.name)",
    "CREATE INDEX entity_name IF NOT EXISTS FOR (n:Entity) ON (n.name)",
    "CREATE INDEX document_domain IF NOT EXISTS FOR (n:Document) ON (n.domain)",
]


def _h(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()[:8]


def doc_node(doc_id: str) -> str: return f"doc:{doc_id}"
def chunk_node(chunk_id: str) -> str: return f"chunk:{chunk_id}"
def page_node(doc_id: str, n: int) -> str: return f"page:{doc_id}:{n}"
def slide_node(doc_id: str, n: int) -> str: return f"slide:{doc_id}:{n}"
def section_node(doc_id: str, title: str) -> str: return f"sec:{doc_id}:{_h(match_key(title))}"
def table_node(table_id: str) -> str: return f"table:{table_id}"
def image_node(image_id: str) -> str: return f"image:{image_id}"
def concept_node(canonical: str) -> str: return f"concept:{canonical}"
def entity_node(etype: str, canonical: str) -> str: return f"entity:{etype}:{canonical}"
