# Extrait VERBATIM de la cellule 89 du notebook (M2 — Cellule 4). Ne pas modifier ici : modifier le notebook puis ré-extraire.
# =====================================================================
# M2 — Cellule 4 : Chargement des données et des outils
# =====================================================================
import subprocess, warnings

# 1) Données : réutiliser `kb` du Module 1 s'il est en mémoire ET à jour, sinon relire le disque
def kb_from_session_or_disk() -> tuple[dict, str]:
    disk_n = sum(1 for l in open(M1_KB_DIR / "text" / "segments.jsonl", encoding="utf-8") if l.strip())
    g = globals().get("kb")
    if isinstance(g, dict) and isinstance(g.get("segments"), list) and len(g["segments"]) == disk_n and g.get("tables") is not None:
        return g, "variable kb du Module 1 (à jour)"
    return {"documents": _docs, "segments": _seg, "tables": _tab, "images": _img, "ocr_results": _ocr}, "fichiers du Module 1 (disque)"

M1, src_how = kb_from_session_or_disk()
DOCS = {d["document_id"]: d for d in M1["documents"]}
TABLES_M1 = {t["table_id"]: t for t in M1["tables"]}
IMAGES_M1 = {i["image_id"]: i for i in M1["images"]}
STRUCTURES_M1 = {}
for p in sorted((M1_KB_DIR / "documents").glob("doc_*.json")):
    STRUCTURES_M1[p.stem] = json.loads(p.read_text(encoding="utf-8"))
print(f"Données chargées depuis : {src_how}")
print(f"{len(DOCS)} documents | {len(M1['segments'])} segments | {len(TABLES_M1)} tableaux | {len(IMAGES_M1)} images | "
      f"{len(STRUCTURES_M1)} structures de documents")

# 2) Bibliothèques (installées seulement si absentes)
def ensure(pkg_import: str, pip_name: str):
    try:
        __import__(pkg_import)
        return True
    except ImportError:
        r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", pip_name], capture_output=True, text=True)
        if r.returncode != 0:
            print(f"⚠️ Installation impossible de {pip_name} : {r.stderr[-300:]}")
            return False
        return True
LIBS_OK = {name: ensure(imp, pip) for name, imp, pip in [("pyarabic", "pyarabic", "pyarabic"), ("langdetect", "langdetect", "langdetect"),
                                                        ("lingua", "lingua", "lingua-language-detector")]}
print("Bibliothèques :", LIBS_OK)

# 3) Tokenizer : on mesure en TOKENS du modèle d'embedding multilingue visé
TOKENIZER_NAME = "BAAI/bge-m3"

class TokenCounter:
    """Compte les tokens et fournit les positions (offsets) de chaque token dans le texte.

    Ordre d'essai : `tokenizers` (Rust, rapide) → `transformers` (tokenizer rapide) → repli approximatif
    (mots + ponctuation). Le repli est signalé dans `kind` et dans les métadonnées des chunks.
    """
    def __init__(self, name: str):
        self.name, self.kind, self._tok, self.error = name, None, None, None
        try:
            from tokenizers import Tokenizer
            self._tok = Tokenizer.from_pretrained(name)
            self.kind = "tokenizers"
        except Exception as e1:
            try:
                from transformers import AutoTokenizer
                t = AutoTokenizer.from_pretrained(name)
                if not getattr(t, "is_fast", False):
                    raise ValueError("tokenizer sans offsets")
                self._tok, self.kind = t, "transformers"
            except Exception as e2:
                self.kind, self.error = "approx_regex", f"{type(e1).__name__}: {e1} | {type(e2).__name__}: {e2}"
        self._cache = {}

    def offsets(self, text: str) -> list[tuple[int, int]]:
        if not text:
            return []
        if self.kind == "tokenizers":
            return [tuple(o) for o in self._tok.encode(text, add_special_tokens=False).offsets]
        if self.kind == "transformers":
            return [tuple(o) for o in self._tok(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]]
        return [m.span() for m in re.finditer(r"\w+|[^\w\s]", text)]

    def count(self, text: str) -> int:
        if text in self._cache:
            return self._cache[text]
        n = len(self.offsets(text))
        if len(self._cache) < 200_000:
            self._cache[text] = n
        return n

TOK = TokenCounter(TOKENIZER_NAME)
print(f"Tokenizer : {TOK.name} via {TOK.kind}" + (f"\n⚠️ Repli approximatif ({TOK.error[:300]})" if TOK.kind == "approx_regex" else ""))
demo = "Les conteneurs Docker partagent le noyau du système hôte."
print(f"Exemple : {len(demo)} caractères → {TOK.count(demo)} tokens")