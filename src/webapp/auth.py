"""Authentification : mots de passe PBKDF2-SHA256 (sel aléatoire, 240 000 itérations) et jetons JWT (HS256).

Le secret JWT vient de `PKA_JWT_SECRET` ; à défaut, un secret aléatoire est généré au premier lancement dans
`artifacts/.jwt_secret` (fichier local, jamais livré). Aucun secret n'est écrit dans le code.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import os
import re
import secrets
import time
from pathlib import Path

import jwt

ITERATIONS = 240_000
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, ITERATIONS)
    return f"pbkdf2_sha256${ITERATIONS}${base64.b64encode(salt).decode()}${base64.b64encode(dk).decode()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        algo, it, salt, dk = stored.split("$")
        if algo != "pbkdf2_sha256":
            return False
        calc = hashlib.pbkdf2_hmac("sha256", password.encode(), base64.b64decode(salt), int(it))
        return hmac.compare_digest(calc, base64.b64decode(dk))
    except Exception:
        return False


def password_problems(password: str) -> list[str]:
    p = []
    if len(password) < 8:
        p.append("au moins 8 caractères")
    if not re.search(r"[A-Za-z]", password) or not re.search(r"\d", password):
        p.append("au moins une lettre et un chiffre")
    return p


class TokenService:
    def __init__(self, artifacts_dir: Path, ttl_hours: int = 12) -> None:
        secret = os.environ.get("PKA_JWT_SECRET")
        if not secret:
            f = artifacts_dir / ".jwt_secret"
            f.parent.mkdir(parents=True, exist_ok=True)
            if not f.exists():
                f.write_text(secrets.token_urlsafe(48), encoding="utf-8")
            secret = f.read_text(encoding="utf-8").strip()
        self.secret, self.ttl = secret, ttl_hours * 3600

    def issue(self, user_id: str, email: str) -> str:
        now = int(time.time())
        return jwt.encode({"sub": user_id, "email": email, "iat": now, "exp": now + self.ttl}, self.secret, algorithm="HS256")

    def decode(self, token: str) -> dict:
        return jwt.decode(token, self.secret, algorithms=["HS256"])
