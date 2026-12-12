"""Base de données applicative de la démo : utilisateurs, documents (propriété / visibilité), conversations, messages,
tâches d'import et résultats de quiz.

- Production / démo : PostgreSQL **Neon** via la variable d'environnement `DATABASE_URL` (jamais écrite dans le code).
- Sans `DATABASE_URL` : SQLite locale (`artifacts/app.sqlite`), signalée comme telle dans l'interface.
"""

from __future__ import annotations

import os
import time
import uuid
from pathlib import Path

from sqlalchemy import JSON, Float, ForeignKey, Integer, String, Text, create_engine, text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker


class Base(DeclarativeBase):
    pass


def _id() -> str:
    return uuid.uuid4().hex


class AppUser(Base):
    __tablename__ = "app_users"
    user_id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_id)
    email: Mapped[str] = mapped_column(String(254), unique=True, index=True)
    full_name: Mapped[str] = mapped_column(String(120))
    password_hash: Mapped[str] = mapped_column(String(256))
    created_at: Mapped[float] = mapped_column(Float, default=time.time)
    last_login: Mapped[float | None] = mapped_column(Float, nullable=True)


class AppDocument(Base):
    """Propriété des documents du corpus. `owner_id` NULL = document partagé (corpus Kaggle, visible par tous)."""
    __tablename__ = "app_documents"
    document_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    owner_id: Mapped[str | None] = mapped_column(ForeignKey("app_users.user_id"), nullable=True, index=True)
    original_name: Mapped[str] = mapped_column(String(300))
    source: Mapped[str] = mapped_column(String(16), default="kaggle")          # kaggle | upload
    storage_path: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[float] = mapped_column(Float, default=time.time)


class AppConversation(Base):
    __tablename__ = "app_conversations"
    conversation_id: Mapped[str] = mapped_column(String(64), primary_key=True)    # = session de la mémoire M12
    user_id: Mapped[str] = mapped_column(ForeignKey("app_users.user_id"), index=True)
    title: Mapped[str] = mapped_column(String(200), default="Nouvelle conversation")
    created_at: Mapped[float] = mapped_column(Float, default=time.time)
    updated_at: Mapped[float] = mapped_column(Float, default=time.time)


class AppMessage(Base):
    __tablename__ = "app_messages"
    message_id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_id)
    conversation_id: Mapped[str] = mapped_column(ForeignKey("app_conversations.conversation_id"), index=True)
    role: Mapped[str] = mapped_column(String(16))
    content: Mapped[str] = mapped_column(Text)
    payload: Mapped[dict] = mapped_column(JSON, default=dict)          # citations, trace des agents, vérification…
    created_at: Mapped[float] = mapped_column(Float, default=time.time)


class AppJob(Base):
    __tablename__ = "app_jobs"
    job_id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_id)
    user_id: Mapped[str] = mapped_column(ForeignKey("app_users.user_id"), index=True)
    kind: Mapped[str] = mapped_column(String(32))                   # ingestion | neo4j_sync
    status: Mapped[str] = mapped_column(String(16), default="running")
    file_name: Mapped[str] = mapped_column(String(300), default="")
    stages: Mapped[list] = mapped_column(JSON, default=list)
    result: Mapped[dict] = mapped_column(JSON, default=dict)
    created_at: Mapped[float] = mapped_column(Float, default=time.time)
    updated_at: Mapped[float] = mapped_column(Float, default=time.time)


class AppQuizResult(Base):
    __tablename__ = "app_quiz_results"
    result_id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_id)
    user_id: Mapped[str] = mapped_column(ForeignKey("app_users.user_id"), index=True)
    document_ids: Mapped[list] = mapped_column(JSON, default=list)
    kind: Mapped[str] = mapped_column(String(16), default="quiz")      # quiz | flashcards
    score: Mapped[int] = mapped_column(Integer, default=0)
    total: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[float] = mapped_column(Float, default=time.time)


def normalize_database_url(url: str) -> str:
    """Neon fournit `postgresql://…?sslmode=require` : SQLAlchemy a besoin du pilote explicite (psycopg 3)."""
    if url.startswith("postgres://"):
        url = "postgresql://" + url[len("postgres://"):]
    if url.startswith("postgresql://"):
        url = "postgresql+psycopg://" + url[len("postgresql://"):]
    return url


def describe_url(url: str) -> dict:
    if url.startswith("sqlite"):
        return {"backend": "sqlite", "label": "SQLite locale (DATABASE_URL non défini)", "host": None}
    host = url.split("@")[-1].split("/")[0].split("?")[0]
    return {"backend": "postgresql", "label": "PostgreSQL Neon" if "neon.tech" in host else "PostgreSQL", "host": host}


def make_engine(artifacts_dir: Path):
    raw = os.environ.get("DATABASE_URL") or os.environ.get("PKA_DATABASE_URL")
    if raw:
        url = normalize_database_url(raw.strip())
        engine = create_engine(url, future=True, pool_pre_ping=True, pool_recycle=280, pool_size=5, max_overflow=5)
    else:
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        url = f"sqlite:///{(artifacts_dir / 'app.sqlite').as_posix()}"
        engine = create_engine(url, future=True, connect_args={"check_same_thread": False})
    Base.metadata.create_all(engine)
    with engine.connect() as c:          # vérification réelle de la connexion
        c.execute(text("SELECT 1"))
    return engine, sessionmaker(engine, expire_on_commit=False), describe_url(url)
