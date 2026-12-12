"""Tests unitaires du Module 1.

Deux familles de tests :
  * SYNTHÉTIQUES — petits fichiers générés dans un dossier temporaire pour couvrir les cas
    absents du dataset réel (PDF scanné, document vide, fichier corrompu, format non supporté,
    image de tableau…). Ils sont explicitement marqués « synthetic » et ne touchent jamais
    au dataset.
  * DATASET RÉEL — vérifient la base construite sur les vrais documents (ignorés si les
    variables d'environnement PKA_PROJECT_ROOT / PKA_DATASET_DIR ne sont pas définies).
"""

from __future__ import annotations

import io
import json
import os
import sys
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]  # tests/ est à la racine du projet
sys.path.insert(0, str(ROOT / "src"))

from ingestion.config import PipelineConfig, ProjectPaths  # noqa: E402
from ingestion.deepseek_ocr import patch_model_code, postprocess_ocr_output  # noqa: E402
from ingestion.file_classifier import classify_files, detect_format  # noqa: E402
from ingestion.file_scanner import is_temporary_name, scan_directory  # noqa: E402
from ingestion.file_validator import validate_document  # noqa: E402
from ingestion.image_extractor import image_features  # noqa: E402
from ingestion.native_extractor import extract_native_document  # noqa: E402
from ingestion.ocr_router import image_ocr_decision, page_ocr_decision  # noqa: E402
from ingestion.table_extractor import parse_ocr_tables  # noqa: E402
from ingestion.text_cleaner import cer, clean_text, containment  # noqa: E402
from ingestion.utils import decode_hex_escapes, import_pymupdf, safe_filename  # noqa: E402

fitz = import_pymupdf()
synthetic = pytest.mark.synthetic


# ============================================================================ fixtures synthétiques
def _png(text: str = "Bonjour OCR 2026", size=(600, 160), table: bool = False) -> bytes:
    im = Image.new("RGB", size, "white")
    d = ImageDraw.Draw(im)
    if table:
        for x in range(20, size[0], 140):
            d.line([(x, 10), (x, size[1] - 10)], fill="black", width=2)
        for y in range(10, size[1], 35):
            d.line([(20, y), (size[0] - 20, y)], fill="black", width=2)
    try:
        from PIL import ImageFont
        font = ImageFont.load_default(size=36)  # Pillow >= 10.1
    except TypeError:
        font = None
    for k in range(3):
        d.text((30, 20 + 45 * k), text, fill="black", font=font)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture()
def fx(tmp_path: Path) -> dict:
    """Crée un mini-dataset SYNTHÉTIQUE couvrant tous les cas de test."""
    import docx
    from docx.shared import Inches
    from pptx import Presentation
    from pptx.util import Inches as PInches

    ds = tmp_path / "dataset"
    ds.mkdir()
    # PDF valide (texte natif)
    pdf = fitz.open()
    page = pdf.new_page()
    page.insert_text((72, 72), "Machine Learning est une branche de l'Intelligence Artificielle. " * 3)
    pdf.save(ds / "valide.pdf")
    # PDF « scanné » : une page = une seule image, aucun texte
    pdf = fitz.open()
    page = pdf.new_page()
    page.insert_image(page.rect, stream=_png("Page scannee : texte dans une image", (1200, 1600)))
    pdf.save(ds / "scanne.pdf")
    # PDF vide (page blanche)
    pdf = fitz.open()
    pdf.new_page()
    pdf.save(ds / "vide.pdf")
    # DOCX valide : titre, paragraphe, tableau avec fusion, image
    d = docx.Document()
    d.add_heading("Introduction", level=1)
    d.add_paragraph("Texte en français, English text et نص عربي.")
    t = d.add_table(rows=2, cols=3)
    t.cell(0, 0).merge(t.cell(0, 1)).text = "Fusion"
    t.cell(0, 2).text = "C"
    t.cell(1, 0).text, t.cell(1, 1).text, t.cell(1, 2).text = "1", "2", "3"
    d.add_picture(io.BytesIO(_png()), width=Inches(3))
    d.save(ds / "valide.docx")
    # DOCX vide
    docx.Document().save(ds / "vide.docx")
    # PPTX valide : titre, texte, tableau, image
    prs = Presentation()
    s = prs.slides.add_slide(prs.slide_layouts[5])
    s.shapes.title.text = "Diapositive test"
    tb = s.shapes.add_table(2, 2, PInches(1), PInches(2), PInches(4), PInches(1)).table
    tb.cell(0, 0).text, tb.cell(0, 1).text, tb.cell(1, 0).text, tb.cell(1, 1).text = "A", "B", "1", "2"
    s.shapes.add_picture(io.BytesIO(_png(table=True)), PInches(1), PInches(4))
    prs.save(ds / "valide.pptx")
    # Fichiers corrompus / non supportés / temporaires
    (ds / "corrompu.pdf").write_bytes(b"%PDF-1.7\n" + os.urandom(300))
    (ds / "corrompu.docx").write_bytes(b"PK\x03\x04" + os.urandom(200))
    (ds / "notes.txt").write_text("format non supporté", encoding="utf-8")
    (ds / "ancien.doc").write_bytes(b"\xD0\xCF\x11\xE0\xA1\xB1\x1A\xE1" + b"\0" * 100)
    (ds / "~$verrou.docx").write_bytes(b"\x0efel" + b"\0" * 150)
    paths = ProjectPaths(tmp_path / "project")
    paths.create_all()
    return {"ds": ds, "paths": paths, "config": PipelineConfig()}


def _registry(fx) -> list[dict]:
    reg = classify_files(scan_directory(fx["ds"]), fx["paths"])
    for e in reg:
        if e["status"] == "supported":
            v = validate_document(Path(e["classified_path"]), e["detected_format"])
            e["validation_status"] = v["validation_status"]
    return reg


def _by_name(reg, name):
    return next(e for e in reg if e["original_name"] == name)


# ============================================================================ découverte / classification
@synthetic
def test_format_detection_by_signature(fx):
    assert detect_format(fx["ds"] / "valide.pdf")["detected_format"] == "pdf"
    assert detect_format(fx["ds"] / "valide.docx")["detected_format"] == "docx"
    assert detect_format(fx["ds"] / "valide.pptx")["detected_format"] == "pptx"
    assert detect_format(fx["ds"] / "ancien.doc")["detected_format"] == "ole_legacy_office"
    assert detect_format(fx["ds"] / "corrompu.docx")["detected_format"] == "corrupted_zip"


@synthetic
def test_classification_statuses_and_copies(fx):
    reg = _registry(fx)
    assert _by_name(reg, "notes.txt")["status"] == "unsupported"
    assert _by_name(reg, "ancien.doc")["status"] == "unsupported"
    assert _by_name(reg, "~$verrou.docx")["status"] == "temporary_ignored"
    assert _by_name(reg, "corrompu.docx")["status"] == "corrupted"
    ok = [e for e in reg if e["status"] == "supported"]
    assert len({e["document_id"] for e in ok}) == len(ok)
    for e in ok:
        assert Path(e["classified_path"]).parent.name == e["detected_format"]
        assert Path(e["classified_path"]).exists()


@synthetic
def test_originals_preserved_and_no_overwrite(fx):
    before = {p.name: p.read_bytes() for p in fx["ds"].iterdir()}
    _registry(fx)
    _registry(fx)  # ré-exécution : idempotente, aucun doublon « _2 » pour un contenu identique
    assert {p.name: p.read_bytes() for p in fx["ds"].iterdir()} == before
    assert not list((fx["paths"].classified_dir / "pdf").glob("*_2.pdf"))


@synthetic
def test_validation_cases(fx):
    reg = _registry(fx)
    assert _by_name(reg, "valide.pdf")["validation_status"] == "valid"
    assert _by_name(reg, "vide.pdf")["validation_status"] == "empty"
    assert _by_name(reg, "vide.docx")["validation_status"] == "empty"
    assert _by_name(reg, "corrompu.pdf")["validation_status"] == "corrupted"


# ============================================================================ extraction native
@synthetic
def test_valid_pdf_native_text(fx):
    e = _by_name(_registry(fx), "valide.pdf")
    r = extract_native_document(e, fx["paths"], fx["config"])
    assert r["extraction_status"] == "success"
    assert r["units"][0]["page_number"] == 1
    assert "Machine Learning" in r["units"][0]["text_raw"]
    ok, _ = page_ocr_decision(r["units"][0], fx["config"])
    assert ok is False  # texte natif suffisant → pas d'OCR


@synthetic
def test_scanned_pdf_routed_to_ocr(fx):
    e = _by_name(_registry(fx), "scanne.pdf")
    r = extract_native_document(e, fx["paths"], fx["config"])
    u = r["units"][0]
    assert u["n_chars"] == 0 and u["image_coverage"] >= 0.9
    ok, reason = page_ocr_decision(u, fx["config"])
    assert ok is True and "insuffisant" in reason


@synthetic
def test_valid_docx_structure_tables_images(fx):
    e = _by_name(_registry(fx), "valide.docx")
    r = extract_native_document(e, fx["paths"], fx["config"])
    assert r["units"][0]["title"] == "Introduction"
    assert "نص عربي" in r["units"][0]["text_raw"]
    rows = r["tables"][0]["rows"]
    assert rows[0] == ["Fusion", None, "C"]          # cellule fusionnée → null, rien d'inventé
    assert rows[1] == ["1", "2", "3"]
    assert len(r["images"]) == 1 and r["images"][0]["paragraph_index"] is not None


@synthetic
def test_valid_pptx_slide_references(fx):
    e = _by_name(_registry(fx), "valide.pptx")
    r = extract_native_document(e, fx["paths"], fx["config"])
    s = r["units"][0]
    assert s["slide_number"] == 1 and s["title"] == "Diapositive test"
    assert r["tables"][0]["slide_number"] == 1 and r["tables"][0]["rows"] == [["A", "B"], ["1", "2"]]
    assert r["images"][0]["slide_number"] == 1


# ============================================================================ routage OCR des images
@synthetic
def test_image_with_text_is_ocr_candidate(fx):
    feats = image_features(_png())
    ok, _ = image_ocr_decision({**feats, "image_format": "png"}, False, fx["config"])
    assert ok is True


@synthetic
def test_table_image_grid_detected_and_candidate(fx):
    feats = image_features(_png(table=True))
    assert feats["grid_score"] > 0
    ok, _ = image_ocr_decision({**feats, "image_format": "png"}, False, fx["config"])
    assert ok is True


@synthetic
def test_small_or_uniform_images_rejected(fx):
    tiny = image_features(_png(size=(40, 40)))
    assert image_ocr_decision({**tiny, "image_format": "png"}, False, fx["config"])[0] is False
    buf = io.BytesIO()
    Image.new("RGB", (800, 600), "white").save(buf, format="PNG")
    blank = image_features(buf.getvalue())
    assert image_ocr_decision({**blank, "image_format": "png"}, False, fx["config"])[0] is False


# ============================================================================ OCR : post-traitement
@synthetic
def test_ocr_postprocess_and_table_parsing():
    raw = ("<|ref|>title<|/ref|><|det|>[[1, 2, 3, 4]]<|/det|>\n# Titre\n"
           "<|ref|>table<|/ref|><|det|>[[5, 6, 7, 8]]<|/det|>\n"
           "<table><tr><td>Nom</td><td colspan=\"2\">Ville</td></tr><tr><td>Ali</td><td>22</td><td>Monastir</td></tr></table>")
    out = postprocess_ocr_output(raw)
    assert "<|ref|>" not in out["recognized_text"] and len(out["layout_blocks"]) == 2
    tables = parse_ocr_tables(out["recognized_text"])
    assert tables[0] == [["Nom", "Ville", None], ["Ali", "22", "Monastir"]]
    md = parse_ocr_tables("| a | b |\n|---|---|\n| 1 | 2 |")
    assert md[0] == [["a", "b"], ["1", "2"]]
    assert postprocess_ocr_output(None)["recognized_text"] == ""


@synthetic
def test_model_code_patch_for_t4(tmp_path):
    (tmp_path / "modeling_x.py").write_text(
        "with torch.autocast('cuda', dtype=torch.bfloat16):\n    x.to(torch.bfloat16)\n"
        "out = generate(max_new_tokens = 8192)\n", encoding="utf-8")
    rep = patch_model_code(tmp_path, "float16", 2048)
    code = (tmp_path / "modeling_x.py").read_text()
    assert "bfloat16" not in code and code.count("torch.float16") == 2 and "max_new_tokens=2048" in code
    assert (tmp_path / "_original_code" / "modeling_x.py").read_text().count("bfloat16") == 2
    assert rep["patched_files"]["modeling_x.py"]["torch.bfloat16"] == 2
    patch_model_code(tmp_path, "float16", 2048)  # idempotent
    assert (tmp_path / "modeling_x.py").read_text() == code


# ============================================================================ texte
def test_text_cleaner_preserves_languages_numbers_symbols():
    raw = "Coût : 1 250,50 € — m²\r\n\r\n\r\nﬁchier​  ok\n puce\nالذكاء الاصطناعي 2026\n| a | b |"
    out = clean_text(raw)
    assert "1 250,50 €" in out and "m²" in out and "fichier ok" in out
    assert "• puce" in out and "الذكاء الاصطناعي 2026" in out and "| a | b |" in out
    assert "\n\n\n" not in out


def test_duplicate_detection_and_cer():
    assert containment("le chat dort sur le canapé", "aujourd'hui le chat dort sur le canapé rouge") == 1.0
    assert containment("texte totalement différent ici", "le chat dort sur le canapé") == 0.0
    assert cer("bonjour", "bonjour") == 0.0
    assert cer("bonjuor", "bonjour") == pytest.approx(2 / 7, abs=1e-3)
    assert cer("x", "") is None


def test_filename_helpers():
    assert decode_hex_escapes("S#U00e9ance") == "Séance"
    assert is_temporary_name("~WRL0003.tmp") and is_temporary_name("~$doc.docx")
    assert "/" not in safe_filename("a/b:c.pdf")


# ============================================================================ dataset réel
REAL_ROOT = os.environ.get("PKA_PROJECT_ROOT")
real = pytest.mark.skipif(not (REAL_ROOT and (Path(REAL_ROOT) / "data/knowledge_base/metadata/kb_manifest.json").exists()),
                          reason="base de connaissances réelle non construite")


@real
def test_real_kb_ids_unique_and_provenance_resolvable():
    from ingestion.knowledge_base_builder import load_kb
    kb = load_kb(ProjectPaths(Path(REAL_ROOT)))
    ids = ([s["segment_id"] for s in kb["segments"]] + [t["table_id"] for t in kb["tables"]]
           + [i["image_id"] for i in kb["images"]] + [o["ocr_id"] for o in kb["ocr_results"]])
    assert len(ids) == len(set(ids))
    assert all(p["element_id"] in set(ids) for p in kb["provenance"])
    docs = {d["document_id"] for d in kb["documents"]}
    assert all(s["document_id"] in docs for s in kb["segments"])


@real
def test_real_every_element_has_location():
    from ingestion.knowledge_base_builder import load_kb
    kb = load_kb(ProjectPaths(Path(REAL_ROOT)))
    fmt = {d["document_id"]: d["file_extension"] for d in kb["documents"]}
    for s in kb["segments"]:
        if fmt[s["document_id"]] == "pdf":
            assert s["page_number"]
        elif fmt[s["document_id"]] == "pptx":
            assert s["slide_number"]
        assert s["extraction_method"] in ("native", "ocr")


@real
def test_real_originals_untouched():
    reg = json.loads((Path(REAL_ROOT) / "data/knowledge_base/metadata/file_registry.json").read_text())
    from ingestion.utils import sha256_file
    for e in reg:
        if Path(e["source_path"]).exists():
            assert sha256_file(Path(e["source_path"])) == e["sha256"]
