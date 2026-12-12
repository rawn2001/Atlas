"""M5 — Contrôle qualité des passages avant usage : vide, longueur, bruit OCR, doublons, cohérence."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from core.text import jaccard, shingles

_ALNUM = re.compile(r"[A-Za-zÀ-ÿ0-9]")
_REPEAT = re.compile(r"(.)\1{5,}")


def ocr_noise_score(text: str) -> float:
    """0 = propre, 1 = bruit. Combine part de caractères non alphanumériques, répétitions et « mots » aberrants."""
    t = (text or "").strip()
    if not t:
        return 1.0
    non_alnum = 1 - len(_ALNUM.findall(t)) / max(1, len(t.replace(" ", "").replace("\n", "")))
    words = re.findall(r"\S+", t)
    weird = sum(1 for w in words if len(w) > 25 or (len(w) > 3 and not re.search(r"[aeiouyàâéèêîôûAEIOUY0-9]", w))) / max(1, len(words))
    rep = min(1.0, len(_REPEAT.findall(t)) / 3)
    return round(min(1.0, 0.5 * max(0.0, non_alnum - 0.25) / 0.75 + 0.35 * weird + 0.15 * rep), 4)


@dataclass
class QualityReport:
    kept: list[str] = field(default_factory=list)
    rejected: dict[str, str] = field(default_factory=dict)


def quality_filter(items: list[tuple[str, str]], min_chars: int = 20, max_chars: int = 6000, max_noise: float = 0.45,
                   near_dup_threshold: float = 0.85) -> QualityReport:
    """items = [(chunk_id, texte)] dans l'ordre de pertinence ; le premier d'un groupe de quasi-doublons est conservé."""
    rep = QualityReport()
    kept_sh: list[tuple[str, set]] = []
    for cid, text in items:
        t = (text or "").strip()
        if not t:
            rep.rejected[cid] = "vide"
            continue
        if len(t) < min_chars:
            rep.rejected[cid] = f"trop court ({len(t)} car.)"
            continue
        if len(t) > max_chars:
            rep.rejected[cid] = f"trop long ({len(t)} car.)"
            continue
        noise = ocr_noise_score(t)
        if noise > max_noise:
            rep.rejected[cid] = f"bruit OCR {noise}"
            continue
        sh = shingles(t, 4)
        dup = next((k for k, s in kept_sh if jaccard(sh, s) >= near_dup_threshold), None)
        if dup:
            rep.rejected[cid] = f"quasi-doublon de {dup}"
            continue
        kept_sh.append((cid, sh))
        rep.kept.append(cid)
    return rep
