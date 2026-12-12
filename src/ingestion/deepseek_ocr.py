"""Intégration de DeepSeek-OCR (deepseek-ai/DeepSeek-OCR) adaptée aux GPU Tesla T4 de Kaggle.

Ce module fonctionne en deux contextes :

* **Processus principal du notebook** : `inspect_gpus()` et `prepare_model()` (téléchargement
  d'une révision figée du dépôt + adaptation du code distant pour T4). Aucun import de
  `transformers` ici.
* **Processus « worker »** (`python -m ingestion.deepseek_ocr run …`) lancé avec un
  `PYTHONPATH` pointant vers des bibliothèques isolées (transformers==4.46.3,
  tokenizers==0.20.3, versions exigées par le code du modèle), et `CUDA_VISIBLE_DEVICES`
  fixé sur UN GPU. Deux workers = deux T4 exploités en parallèle (le modèle n'est pas
  réparti entre les GPU : chaque T4 contient une copie complète).

Pourquoi des adaptations ? La méthode officielle (README du modèle) utilise
`_attn_implementation='flash_attention_2'` et `torch.bfloat16`. Or le T4 (architecture
Turing, capacité 7.5) ne supporte ni FlashAttention 2 (Ampere sm80+ requis) ni le BF16
matériel. On conserve donc l'API officielle `model.infer(...)` mais avec :
  - `_attn_implementation='eager'` ;
  - le remplacement de `torch.bfloat16` par `torch.float16` dans le code distant téléchargé
    (autocast et conversion des tenseurs image y sont codés en dur) ;
  - une limite `max_new_tokens` configurable (évite les boucles de génération très longues).
Le code original est conservé dans `_original_code/` et chaque modification est journalisée.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import time
import traceback
from pathlib import Path

MODEL_NAME = "DeepSeek-OCR"
_REF_DET = re.compile(r"<\|ref\|>(.*?)<\|/ref\|>\s*<\|det\|>(.*?)<\|/det\|>", re.S)
_SPECIAL = re.compile(r"<\|[^|>]{1,40}\|>|<｜[^｜]{1,40}｜>")


# ============================================================================ processus principal
def inspect_gpus() -> list[dict]:
    """Inventaire réel des GPU via nvidia-smi (n'ouvre aucun contexte CUDA dans le notebook)."""
    import subprocess

    query = "index,name,memory.total,memory.free,compute_cap"
    try:
        out = subprocess.run(["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=30, check=True).stdout
    except Exception:
        return []
    gpus = []
    for line in out.strip().splitlines():
        idx, name, total, free, cc = [x.strip() for x in line.split(",")]
        major, minor = (int(v) for v in cc.split(".")) if "." in cc else (0, 0)
        gpus.append({
            "index": int(idx), "name": name, "compute_capability": cc,
            "total_vram_gb": round(float(total) / 1024, 2), "free_vram_gb": round(float(free) / 1024, 2),
            "native_bf16": major >= 8, "flash_attention_2_compatible": major >= 8,
            "fp16_tensor_cores": (major, minor) >= (7, 0),
        })
    return gpus


def prepare_model(local_dir: Path, repo_id: str = "deepseek-ai/DeepSeek-OCR", revision: str | None = None,
                  target_dtype: str = "float16", max_new_tokens: int | None = 2048) -> dict:
    """Télécharge une révision figée du modèle puis adapte son code distant au matériel.

    Idempotent : le code d'origine est sauvegardé une fois puis re-patché à chaque appel.
    Retourne un rapport (hash de commit, fichiers modifiés, nombre de remplacements).
    """
    from huggingface_hub import HfApi, snapshot_download

    local_dir = Path(local_dir)
    info = HfApi().model_info(repo_id, revision=revision)
    commit = info.sha
    snapshot_download(repo_id=repo_id, revision=commit, local_dir=str(local_dir))
    report = {"repo_id": repo_id, "requested_revision": revision, "commit_sha": commit,
              "local_dir": str(local_dir), **patch_model_code(local_dir, target_dtype, max_new_tokens)}
    weights = sum(f.stat().st_size for f in local_dir.glob("*.safetensors"))
    report["weights_size_gb"] = round(weights / 1024**3, 2)
    (local_dir / "pka_patch_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def patch_model_code(local_dir: Path, target_dtype: str = "float16", max_new_tokens: int | None = 2048) -> dict:
    """Adapte le code distant du modèle (fichiers *.py) ; l'original est gardé dans _original_code/."""
    local_dir = Path(local_dir)
    backup = local_dir / "_original_code"
    backup.mkdir(exist_ok=True)
    report = {"target_dtype": target_dtype, "max_new_tokens": max_new_tokens, "patched_files": {}}
    for py in sorted(local_dir.glob("*.py")):
        orig = backup / py.name
        if not orig.exists():
            shutil.copy2(py, orig)
        code = orig.read_text(encoding="utf-8")
        changes = {}
        if target_dtype != "bfloat16":
            n = code.count("torch.bfloat16")
            if n:
                code = code.replace("torch.bfloat16", f"torch.{target_dtype}")
                changes["torch.bfloat16"] = n
        if max_new_tokens:
            code, n = re.subn(r"max_new_tokens\s*=\s*\d+", f"max_new_tokens={int(max_new_tokens)}", code)
            if n:
                changes["max_new_tokens"] = n
        py.write_text(code, encoding="utf-8")
        if changes:
            report["patched_files"][py.name] = changes
    return report


def postprocess_ocr_output(raw: str | None) -> dict:
    """Sépare le texte reconnu des balises de mise en page produites en mode « grounding ».

    `<|ref|>label<|/ref|><|det|>[[x1,y1,x2,y2]]<|/det|>` → bloc de mise en page (label + boîte,
    coordonnées telles que produites par le modèle), retiré du texte final.
    Aucun texte n'est ajouté : seules des balises techniques sont supprimées.
    """
    if not raw:
        return {"recognized_text": "", "layout_blocks": []}
    blocks = []
    for m in _REF_DET.finditer(raw):
        try:
            boxes = json.loads(m.group(2))
        except (json.JSONDecodeError, ValueError):
            boxes = m.group(2)
        blocks.append({"label": m.group(1).strip(), "boxes": boxes})
    text = _REF_DET.sub("", raw)
    text = _SPECIAL.sub("", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return {"recognized_text": text, "layout_blocks": blocks}


def results_files(kb_ocr_dir: Path) -> list[Path]:
    return sorted(Path(kb_ocr_dir).glob("ocr_raw_results_w*.jsonl"))


def load_raw_results(kb_ocr_dir: Path) -> dict[str, dict]:
    """Fusionne les résultats des workers : pour chaque task_id, le dernier succès l'emporte."""
    merged: dict[str, dict] = {}
    for f in results_files(kb_ocr_dir):
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                prev = merged.get(r["task_id"])
                if prev is None or r.get("inference_status") == "success" or prev.get("inference_status") != "success":
                    merged[r["task_id"]] = r
    return merged


def launch_workers(tasks_file: Path, kb_dir: Path, model_dir: Path, src_dir: Path, ocr_libs_dir: Path,
                   gpu_indices: list[int], log_dir: Path, run_tag: str = "full", dtype: str = "float16",
                   attn: str = "eager", model_repo: str = "deepseek-ai/DeepSeek-OCR",
                   model_revision: str | None = None, min_free_vram_gb: float = 9.0,
                   poll_seconds: int = 30, timeout_hours: float = 11.0) -> list[int]:
    """Lance un worker par GPU (sous-processus isolés) et attend leur fin en affichant la progression.

    Chaque worker voit un seul GPU (CUDA_VISIBLE_DEVICES) et importe transformers==4.46.3
    depuis `ocr_libs_dir` (placé en tête du PYTHONPATH), sans perturber l'environnement Kaggle.
    """
    import subprocess

    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    procs = []
    for wid, gpu in enumerate(gpu_indices):
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu),
               "PYTHONPATH": f"{ocr_libs_dir}{os.pathsep}{src_dir}",
               "TOKENIZERS_PARALLELISM": "false", "PYTHONUNBUFFERED": "1"}
        cmd = [sys.executable, "-m", "ingestion.deepseek_ocr", "run", "--model-dir", str(model_dir),
               "--tasks", str(tasks_file), "--kb-dir", str(kb_dir), "--worker-id", str(wid),
               "--num-workers", str(len(gpu_indices)), "--run-tag", run_tag, "--dtype", dtype,
               "--attn", attn, "--model-repo", model_repo, "--min-free-vram-gb", str(min_free_vram_gb)]
        if model_revision:
            cmd += ["--model-revision", model_revision]
        log_file = open(log_dir / f"ocr_worker_{run_tag}_w{wid}.log", "a", encoding="utf-8")
        procs.append((subprocess.Popen(cmd, env=env, stdout=log_file, stderr=subprocess.STDOUT,
                                       cwd=str(src_dir)), log_file))
        print(f"Worker {wid} lancé sur GPU {gpu} (log : {log_file.name})")
    t0 = time.time()
    while any(p.poll() is None for p, _ in procs):
        time.sleep(poll_seconds)
        lines = []
        for wid, (p, lf) in enumerate(procs):
            lf.flush()
            tail = Path(lf.name).read_text(encoding="utf-8", errors="replace").strip().splitlines()[-1:] or [""]
            lines.append(f"w{wid}: {tail[0][:150]}")
        print(f"[{(time.time() - t0) / 60:5.1f} min] " + " | ".join(lines), flush=True)
        if time.time() - t0 > timeout_hours * 3600:
            for p, _ in procs:
                p.terminate()
            print("Délai maximal atteint : workers arrêtés (les résultats déjà écrits sont conservés).")
            break
    codes = []
    for p, lf in procs:
        codes.append(p.wait())
        lf.close()
    return codes


# ============================================================================ worker GPU
class DeepSeekOCREngine:
    """Chargement du modèle et inférence via la méthode officielle `model.infer`."""

    def __init__(self, model_dir: Path, dtype: str = "float16", attn: str = "eager"):
        self.model_dir = str(model_dir)
        self.dtype_name = dtype
        self.attn = attn
        self.model = None
        self.tokenizer = None

    def load(self) -> dict:
        import torch
        from transformers import AutoModel, AutoTokenizer

        dtype = getattr(torch, self.dtype_name)
        t0 = time.perf_counter()
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir, trust_remote_code=True)
        model = AutoModel.from_pretrained(self.model_dir, _attn_implementation=self.attn,
                                          trust_remote_code=True, use_safetensors=True, torch_dtype=dtype)
        self.model = model.eval().cuda().to(dtype)
        free, total = torch.cuda.mem_get_info()
        import transformers
        return {"load_seconds": round(time.perf_counter() - t0, 1),
                "gpu_name": torch.cuda.get_device_name(0),
                "vram_used_after_load_gb": round((total - free) / 1024**3, 2),
                "vram_total_gb": round(total / 1024**3, 2),
                "torch_version": torch.__version__, "transformers_version": transformers.__version__,
                "dtype": self.dtype_name, "attn_implementation": self.attn}

    def infer(self, image_path: Path, prompt: str, mode: str, work_dir: Path) -> dict:
        import torch

        from .config import OCR_MODES

        base_size, image_size, crop = OCR_MODES[mode]
        work_dir.mkdir(parents=True, exist_ok=True)
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        status, raw, err = "success", None, None
        try:
            raw = self.model.infer(self.tokenizer, prompt=prompt, image_file=str(image_path),
                                   output_path=str(work_dir), base_size=base_size, image_size=image_size,
                                   crop_mode=crop, save_results=False, test_compress=False, eval_mode=True)
            if not raw or not str(raw).strip():
                status = "empty_output"
        except torch.cuda.OutOfMemoryError as exc:
            status, err = "oom", str(exc)[:500]
        except Exception as exc:
            status, err = "error", f"{type(exc).__name__}: {exc}"[:2000]
        finally:
            torch.cuda.empty_cache()
        return {"raw_output": raw, "inference_status": status, "error_message": err,
                "processing_time_s": round(time.perf_counter() - t0, 2),
                "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 2)}


def run_worker(args: argparse.Namespace) -> int:
    """Traite la part de tâches attribuée à ce worker ; reprend là où il s'était arrêté."""
    import torch

    kb_dir = Path(args.kb_dir)
    out_file = kb_dir / "ocr" / f"ocr_raw_results_w{args.worker_id}.jsonl"
    with open(args.tasks, encoding="utf-8") as f:
        tasks = [json.loads(line) for line in f if line.strip()]
    tasks = [t for i, t in enumerate(tasks) if i % args.num_workers == args.worker_id]
    done = {tid for tid, r in load_raw_results(kb_dir / "ocr").items()
            if r.get("inference_status") in ("success", "empty_output")}
    todo = [t for t in tasks if t["task_id"] not in done]
    print(f"[worker {args.worker_id}] {len(tasks)} tâches attribuées, {len(todo)} à traiter", flush=True)
    if not todo:
        return 0
    if not torch.cuda.is_available():
        print("[worker] ERREUR : aucun GPU CUDA visible", flush=True)
        return 2
    free_gb = torch.cuda.mem_get_info()[0] / 1024**3
    if free_gb < args.min_free_vram_gb:
        print(f"[worker] ERREUR : VRAM libre {free_gb:.1f} Go < {args.min_free_vram_gb} Go", flush=True)
        return 3
    engine = DeepSeekOCREngine(Path(args.model_dir), args.dtype, args.attn)
    load_info = engine.load()
    print(f"[worker {args.worker_id}] modèle chargé : {json.dumps(load_info)}", flush=True)
    work_dir = Path(args.work_dir) / f"w{args.worker_id}"
    for k, task in enumerate(todo, start=1):
        res = engine.infer(kb_dir / task["input_image_path"], task["prompt"], task["mode"], work_dir)
        post = postprocess_ocr_output(res["raw_output"])
        record = {
            "task_id": task["task_id"], "sha256": task["sha256"], "run_tag": args.run_tag,
            "input_image_path": task["input_image_path"], "mode": task["mode"], "prompt": task["prompt"],
            "ocr_model_name": MODEL_NAME, "model_repo": args.model_repo, "model_revision": args.model_revision,
            "dtype": args.dtype, "attn_implementation": args.attn, "gpu_name": load_info["gpu_name"],
            "worker_id": args.worker_id, "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "confidence": None,  # DeepSeek-OCR ne fournit pas de score de confiance via model.infer
            **res, **post,
        }
        with open(out_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()
        print(f"[worker {args.worker_id}] {k}/{len(todo)} {task['task_id']} {res['inference_status']} "
              f"{res['processing_time_s']}s {len(post['recognized_text'])} car.", flush=True)
    return 0


def run_check(args: argparse.Namespace) -> int:
    """Charge le modèle sur le GPU visible et affiche l'occupation mémoire (test de compatibilité)."""
    engine = DeepSeekOCREngine(Path(args.model_dir), args.dtype, args.attn)
    try:
        info = engine.load()
        print("PKA_CHECK " + json.dumps({"status": "ok", **info}), flush=True)
        return 0
    except Exception as exc:
        traceback.print_exc()
        print("PKA_CHECK " + json.dumps({"status": "error", "error": f"{type(exc).__name__}: {exc}"}), flush=True)
        return 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Worker DeepSeek-OCR (un processus par GPU)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "check"):
        p = sub.add_parser(name)
        p.add_argument("--model-dir", required=True)
        p.add_argument("--dtype", default="float16")
        p.add_argument("--attn", default="eager")
        if name == "run":
            p.add_argument("--tasks", required=True)
            p.add_argument("--kb-dir", required=True)
            p.add_argument("--work-dir", default="/tmp/deepseek_ocr_work")
            p.add_argument("--worker-id", type=int, default=0)
            p.add_argument("--num-workers", type=int, default=1)
            p.add_argument("--run-tag", default="full")
            p.add_argument("--model-repo", default="deepseek-ai/DeepSeek-OCR")
            p.add_argument("--model-revision", default=None)
            p.add_argument("--min-free-vram-gb", type=float, default=9.0)
    args = ap.parse_args(argv)
    return run_worker(args) if args.cmd == "run" else run_check(args)


if __name__ == "__main__":
    sys.exit(main())
