"""Registre des statuts honnêtes PASS / FAIL / WARN / SKIP (un SKIP n'est jamais compté comme PASS)."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

VALID = ("PASS", "FAIL", "WARN", "SKIP")


@dataclass
class StatusRecord:
    module: str
    check: str
    status: str
    detail: str = ""
    kind: str = "check"          # check | unit | integration | e2e | mock | evaluation
    is_mock: bool = False
    timestamp: float = field(default_factory=time.time)


class StatusRegistry:
    def __init__(self) -> None:
        self.records: list[StatusRecord] = []

    def add(self, module: str, check: str, status: str, detail: str = "", kind: str = "check", is_mock: bool = False) -> StatusRecord:
        if status not in VALID:
            raise ValueError(f"statut invalide : {status}")
        rec = StatusRecord(module, check, status, str(detail)[:500], kind, is_mock)
        self.records.append(rec)
        return rec

    def expect(self, module: str, check: str, condition: bool, detail: str = "", warn_only: bool = False, kind: str = "check") -> bool:
        self.add(module, check, "PASS" if condition else ("WARN" if warn_only else "FAIL"), detail, kind)
        return bool(condition)

    def summary(self) -> dict:
        out: dict = {}
        for r in self.records:
            out.setdefault(r.module, {s: 0 for s in VALID})
            out[r.module][r.status] += 1
        return out

    def to_list(self) -> list[dict]:
        return [asdict(r) for r in self.records]

    def save(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"summary": self.summary(), "records": self.to_list()}, ensure_ascii=False, indent=1), encoding="utf-8")
        return path

    def table(self):
        import pandas as pd
        return pd.DataFrame(self.to_list())[["module", "check", "status", "detail", "kind", "is_mock"]] if self.records else pd.DataFrame()


REGISTRY = StatusRegistry()
