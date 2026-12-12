"""Module 1 — Ingestion documentaire du projet « Personal Knowledge and Reasoning Agent ».

Ce paquet est volontairement léger à l'import : aucun module lourd (PyMuPDF,
torch, transformers…) n'est chargé ici, afin que le worker DeepSeek-OCR puisse
importer `ingestion.deepseek_ocr` dans un environnement isolé.
"""

__version__ = "1.0.0"
KB_SCHEMA_VERSION = "1.0"
