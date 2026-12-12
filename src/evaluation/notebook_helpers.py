"""Aides d'affichage pour le notebook : exécution des tests d'un module et tableau PASS/FAIL/WARN/SKIP."""

from __future__ import annotations

import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd

from core.status import REGISTRY


def run_module_tests(root: Path, target: str, module: str, k: str | None = None, timeout: int = 1800) -> pd.DataFrame:
    """Exécute réellement pytest sur `target` (fichier ou dossier), enregistre chaque résultat dans REGISTRY."""
    xml = Path(root) / "tests" / "test_reports" / f"junit_{module}.xml"
    xml.parent.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-m", "pytest", target, "-q", "-p", "no:cacheprovider", "-W", "ignore", f"--junitxml={xml}"]
    if k:
        cmd += ["-k", k]
    env = {**os.environ, "PKA_PROJECT_ROOT": str(root), "PYTHONPATH": str(Path(root) / "src")}
    proc = subprocess.run(cmd, cwd=root, capture_output=True, text=True, env=env, timeout=timeout)
    rows = []
    if xml.exists():
        for tc in ET.parse(xml).getroot().iter("testcase"):
            status, detail = "PASS", ""
            for ch in tc:
                if ch.tag in ("failure", "error"):
                    status, detail = "FAIL", (ch.get("message") or "")[:200]
                elif ch.tag == "skipped":
                    status, detail = "SKIP", (ch.get("message") or "")[:200]
            name = tc.get("name")
            mock = "mock" in name or "injected" in name or "llm_path" in name
            REGISTRY.add(module, name, status, detail, kind="unit" if "unit" in target else "integration", is_mock=mock)
            rows.append({"test": name, "statut": status, "mock": mock, "détail": detail, "s": float(tc.get("time") or 0)})
    df = pd.DataFrame(rows)
    if not rows:
        print(proc.stdout[-3000:], proc.stderr[-3000:])
    print(f"{module} : " + ", ".join(f"{k} {v}" for k, v in (df["statut"].value_counts().to_dict() if len(df) else {}).items()))
    return df


def status_table(module: str) -> pd.DataFrame:
    df = REGISTRY.table()
    return df[df.module == module] if len(df) else df
