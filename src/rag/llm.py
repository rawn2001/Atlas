"""M10 — Backends de génération.

- `TransformersLLM` : modèle open-source local (défaut Qwen/Qwen2.5-3B-Instruct, ≈ 6–7 Go en FP16 → tient sur UNE
  T4 ; jamais réparti artificiellement sur deux GPU). Un seul modèle chargé, réutilisé pour toutes les requêtes.
- `OpenAICompatibleLLM` : API externe FACULTATIVE (Ollama `/v1`, vLLM, etc.), clé via PKA_LLM_API_KEY.
- `ExtractiveBackend` : repli SANS LLM, explicitement signalé — la réponse est composée de phrases extraites des
  sources, citées, dans leur langue d'origine. Aucun texte n'est inventé.
"""

from __future__ import annotations

import os
from abc import ABC, abstractmethod

from core.io import get_logger

log = get_logger("llm")


class BaseLLM(ABC):
    name = "base"
    is_fallback = False

    @abstractmethod
    def chat(self, system: str, user: str, max_new_tokens: int = 512, temperature: float = 0.1) -> str:
        ...


class TransformersLLM(BaseLLM):
    """LLM local FP16. Placement : le GPU le plus libre s'il a ≥ `min_free_gb` ; sinon, en SECOURS seulement,
    répartition sur plusieurs GPU (`device_map="auto"`), plus lente mais évitant l'échec quand la mémoire est fragmentée."""

    def __init__(self, model_name: str, local_dir: str | None = None, device: str | None = None, min_free_gb: float = 7.0) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        if not torch.cuda.is_available():
            raise RuntimeError("aucun GPU : génération locale non lancée sur CPU (trop lente)")
        frees = {i: torch.cuda.mem_get_info(i)[0] / 1024**3 for i in range(torch.cuda.device_count())}
        best = max(frees, key=frees.get)
        kwargs: dict = {"torch_dtype": torch.float16}          # T4 (Turing) : pas de BF16 matériel
        if device:
            kwargs["device_map"], self.placement = {"": device}, device
        elif frees[best] >= min_free_gb:
            kwargs["device_map"], self.placement = {"": best}, f"cuda:{best}"
        elif sum(frees.values()) >= min_free_gb + 1:
            kwargs["device_map"] = "auto"
            kwargs["max_memory"] = {i: f"{max(0, int(f - 1))}GiB" for i, f in frees.items()}
            self.placement = "réparti sur " + ", ".join(f"cuda:{i}" for i in frees)
        else:
            raise RuntimeError(f"mémoire GPU libre insuffisante : { {f'cuda:{i}': round(f, 1) for i, f in frees.items()} }")
        src = local_dir or model_name
        self.tok = AutoTokenizer.from_pretrained(src)
        self.model = AutoModelForCausalLM.from_pretrained(src, **kwargs).eval()
        self.device = str(self.model.device)                    # GPU de la couche d'entrée
        self.name, self.torch = model_name, torch
        log.info("LLM local chargé : %s — %s (FP16)", src, self.placement)

    def chat(self, system: str, user: str, max_new_tokens: int = 512, temperature: float = 0.0) -> str:
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        try:   # transformers récent : dictionnaire (input_ids + attention_mask)
            enc = self.tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True)
            enc = {k: v.to(self.device) for k, v in enc.items()}
        except TypeError:   # transformers ancien : tenseur seul
            enc = {"input_ids": self.tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt").to(self.device)}
        sampling = temperature > 0      # 0 = décodage glouton, déterministe (reproductibilité des évaluations)
        gen = {"max_new_tokens": max_new_tokens, "do_sample": sampling, "pad_token_id": self.tok.eos_token_id}
        if sampling:
            gen.update(temperature=temperature, top_p=0.9)
        with self.torch.inference_mode():
            out = self.model.generate(**enc, **gen)
        return self.tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()


class OpenAICompatibleLLM(BaseLLM):
    def __init__(self, api_base: str, model: str, timeout_s: int = 120) -> None:
        import httpx
        self.client = httpx.Client(base_url=api_base.rstrip("/"), timeout=timeout_s,
                                   headers={"Authorization": f"Bearer {os.environ.get('PKA_LLM_API_KEY', 'none')}"})
        self.name, self.model = f"api:{model}", model
        r = self.client.get("/models")
        r.raise_for_status()

    def chat(self, system: str, user: str, max_new_tokens: int = 512, temperature: float = 0.0) -> str:
        r = self.client.post("/chat/completions", json={"model": self.model, "temperature": temperature, "max_tokens": max_new_tokens,
                                                        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]})
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"].strip()


class OllamaLLM(BaseLLM):
    """LLM local servi par Ollama (API native /api/chat). Pensé pour un PC portable : modèle quantifié 4 bits
    (ex. `qwen2.5:3b` ≈ 2 Go de VRAM). `num_ctx` est fixé explicitement : la valeur par défaut d'Ollama (2048 ou
    4096 selon la version) tronquerait silencieusement le contexte RAG."""

    def __init__(self, api_base: str, model: str, timeout_s: int = 180, num_ctx: int = 8192, keep_alive: str = "30m") -> None:
        import httpx
        self.client = httpx.Client(base_url=api_base.rstrip("/").removesuffix("/v1"), timeout=timeout_s)
        self.model, self.num_ctx, self.keep_alive = model, num_ctx, keep_alive
        self.name = f"ollama:{model}"
        r = self.client.get("/api/tags")
        r.raise_for_status()
        names = {m.get("name") for m in r.json().get("models", [])} | {m.get("model") for m in r.json().get("models", [])}
        if model not in names and f"{model}:latest" not in names:
            raise RuntimeError(f"modèle « {model} » absent d'Ollama (exécuter : ollama pull {model}) ; disponibles : {sorted(n for n in names if n)}")

    def chat(self, system: str, user: str, max_new_tokens: int = 512, temperature: float = 0.0, json_mode: bool = False) -> str:
        body = {"model": self.model, "stream": False, "keep_alive": self.keep_alive,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "options": {"temperature": temperature, "num_predict": max_new_tokens, "num_ctx": self.num_ctx}}
        if json_mode:
            body["format"] = "json"
        r = self.client.post("/api/chat", json=body)
        r.raise_for_status()
        return (r.json().get("message") or {}).get("content", "").strip()


class ExtractiveBackend(BaseLLM):
    """Marqueur : la génération est faite par `AnswerGenerator._extractive` (aucun modèle)."""

    name = "extractive-fallback (sans LLM)"
    is_fallback = True

    def chat(self, system: str, user: str, max_new_tokens: int = 512, temperature: float = 0.1) -> str:
        raise NotImplementedError("le repli extractif n'utilise pas de prompt")


_LOADED: dict = {}      # modèles déjà chargés dans le processus : jamais deux copies d'un même LLM en mémoire GPU


def load_llm(cfg: dict) -> tuple[BaseLLM, dict]:
    backend = (cfg.get("backend") or "auto").lower()
    key = (backend, cfg.get("model_name"), cfg.get("local_model_dir"), cfg.get("api_base"))
    if key in _LOADED:
        llm, status = _LOADED[key]
        log.info("LLM réutilisé (déjà chargé) : %s", llm.name)
        return llm, dict(status)
    llm, status = _load_llm(cfg, backend)
    if not status.get("is_fallback"):
        _LOADED[key] = (llm, status)
    return llm, status


def release_llms() -> None:
    """Libère les LLM mis en cache (à appeler avant de recharger un autre modèle)."""
    _LOADED.clear()


def _load_llm(cfg: dict, backend: str) -> tuple[BaseLLM, dict]:
    status = {"requested": backend, "loaded": None, "is_fallback": False, "errors": []}
    if backend == "ollama":
        try:
            llm = OllamaLLM(cfg.get("api_base") or "http://localhost:11434", cfg.get("api_model") or "qwen2.5:3b",
                            cfg.get("timeout_s", 180), cfg.get("num_ctx", 8192), cfg.get("keep_alive", "30m"))
            status.update(loaded=llm.name, device="ollama (GPU si disponible, sinon CPU)")
            return llm, status
        except Exception as exc:
            status["errors"].append(f"ollama: {type(exc).__name__}: {str(exc)[:240]}")
    if backend in ("auto", "transformers"):
        try:
            llm = TransformersLLM(cfg.get("model_name"), cfg.get("local_model_dir"))
            status.update(loaded=llm.name, device=llm.device, placement=llm.placement)
            return llm, status
        except Exception as exc:
            status["errors"].append(f"transformers: {type(exc).__name__}: {str(exc)[:200]}")
    if backend in ("auto", "openai_compatible") and cfg.get("api_base"):
        try:
            llm = OpenAICompatibleLLM(cfg["api_base"], cfg.get("api_model") or cfg.get("model_name"), cfg.get("timeout_s", 120))
            status.update(loaded=llm.name)
            return llm, status
        except Exception as exc:
            status["errors"].append(f"api: {type(exc).__name__}: {str(exc)[:200]}")
    llm = ExtractiveBackend()
    status.update(loaded=llm.name, is_fallback=True)
    if backend not in ("extractive",):
        log.warning("Aucun LLM disponible → repli EXTRACTIF (%s)", "; ".join(status["errors"]) or "non configuré")
    return llm, status
