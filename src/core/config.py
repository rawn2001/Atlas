"""Configuration centralisée (configs/config.yaml + surcharges par variables d'environnement)."""

from __future__ import annotations

import copy
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

DEFAULT_ROOT = Path("/kaggle/working/Personal_Knowledge_Agent")


def _coerce(value: str) -> Any:
    """Convertit une valeur d'environnement texte en bool/int/float/None si possible."""
    low = value.strip().lower()
    if low in ("true", "false"):
        return low == "true"
    if low in ("null", "none", ""):
        return None
    for cast in (int, float):
        try:
            return cast(value)
        except ValueError:
            pass
    return value


def _apply_env(cfg: dict, prefix: str = "PKA_") -> dict:
    """Surcharge `section.cle` par PKA_SECTION__CLE (double underscore)."""
    for key, val in os.environ.items():
        if not key.startswith(prefix) or "__" not in key:
            continue
        section, _, name = key[len(prefix):].lower().partition("__")
        if section in cfg and isinstance(cfg[section], dict):
            cfg[section][name] = _coerce(val)
    return cfg


@dataclass
class Settings:
    """Configuration résolue ; les chemins relatifs sont résolus par rapport à `project_root`."""

    raw: dict = field(default_factory=dict)
    project_root: Path = DEFAULT_ROOT

    def section(self, name: str) -> dict:
        return dict(self.raw.get(name, {}))

    def get(self, section: str, key: str, default: Any = None) -> Any:
        return self.raw.get(section, {}).get(key, default)

    def path(self, value: str | os.PathLike | None) -> Path | None:
        if value is None:
            return None
        p = Path(value)
        return p if p.is_absolute() else self.project_root / p

    # Chemins fréquemment utilisés --------------------------------------------------------------
    @property
    def m1_kb_dir(self) -> Path:
        return self.project_root / "data" / "knowledge_base"

    @property
    def m2_output_dir(self) -> Path:
        env = os.environ.get("PKA_M2_OUTPUT_DIR")
        return Path(env) if env else self.path(self.get("paths", "m2_output_dir"))

    @property
    def final_chunks_file(self) -> Path:
        return self.m2_output_dir / "chunks" / "final_chunks.jsonl"

    @property
    def artifacts_dir(self) -> Path:
        return self.path(self.get("paths", "artifacts_dir", "artifacts"))

    def artifact(self, *parts: str) -> Path:
        p = self.artifacts_dir.joinpath(*parts)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def benchmark_file(self) -> Path:
        return self.path(self.get("paths", "benchmark_file"))

    def to_dict(self) -> dict:
        d = copy.deepcopy(self.raw)
        d["paths"]["project_root"] = str(self.project_root)
        return d


def load_settings(config_file: str | os.PathLike | None = None, project_root: str | os.PathLike | None = None) -> Settings:
    """Charge la configuration.

    Ordre de priorité : argument `project_root` > variable PKA_PROJECT_ROOT > YAML > valeur par défaut.
    """
    root = Path(project_root or os.environ.get("PKA_PROJECT_ROOT") or DEFAULT_ROOT)
    cfg_path = Path(config_file) if config_file else root / "configs" / "config.yaml"
    raw: dict = {}
    if cfg_path.exists():
        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    raw.setdefault("paths", {})
    raw = _apply_env(raw)
    if project_root is None and not os.environ.get("PKA_PROJECT_ROOT") and raw["paths"].get("project_root"):
        yaml_root = Path(raw["paths"]["project_root"])
        if yaml_root.exists():
            root = yaml_root
    return Settings(raw=raw, project_root=root)
