"""M14 — Modèle de données applicatif (SQLAlchemy 2). PostgreSQL en production (PKA_DATABASE_URL),
SQLite pour le développement et les tests. Le DDL PostgreSQL est exporté par `postgres_ddl()`."""

from __future__ import annotations

import os
import time
import uuid

from sqlalchemy import JSON, Boolean, Float, ForeignKey, Integer, String, Text, create_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship, sessionmaker


class Base(DeclarativeBase):
    pass


def _id() -> str:
    return uuid.uuid4().hex[:16]


class User(Base):
    __tablename__ = "users"
    user_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    display_name: Mapped[str] = mapped_column(String(200), default="")
    created_at: Mapped[float] = mapped_column(Float, default=time.time)
    notebooks = relationship("Notebook", back_populates="owner", cascade="all, delete-orphan")


class Notebook(Base):
    __tablename__ = "notebooks"
    notebook_id: Mapped[str] = mapped_column(String(64), primary_key=True, default=_id)
    owner_id: Mapped[str] = mapped_column(ForeignKey("users.user_id"), index=True)
    name: Mapped[str] = mapped_column(String(200))
    created_at: Mapped[float] = mapped_column(Float, default=time.time)
    owner = relationship("User", back_populates="notebooks")
    documents = relationship("Document", back_populates="notebook", cascade="all, delete-orphan")


class Document(Base):
    __tablename__ = "documents"
    document_id: Mapped[str] = mapped_column(String(32), primary_key=True)          # = identifiant du corpus (doc_028…)
    notebook_id: Mapped[str] = mapped_column(ForeignKey("notebooks.notebook_id"), index=True)
    file_name: Mapped[str] = mapped_column(String(300))
    file_type: Mapped[str] = mapped_column(String(10))
    sha256: Mapped[str] = mapped_column(String(64), index=True)
    storage_path: Mapped[str] = mapped_column(Text, default="")
    n_chunks: Mapped[int] = mapped_column(Integer, default=0)
    deleted: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[float] = mapped_column(Float, default=time.time)
    notebook = relationship("Notebook", back_populates="documents")


class Conversation(Base):
    __tablename__ = "conversations"
    conversation_id: Mapped[str] = mapped_column(String(64), primary_key=True)       # = session_id de la mémoire M12
    user_id: Mapped[str] = mapped_column(ForeignKey("users.user_id"), index=True)
    notebook_id: Mapped[str | None] = mapped_column(ForeignKey("notebooks.notebook_id"), nullable=True)
    created_at: Mapped[float] = mapped_column(Float, default=time.time)


class Message(Base):
    __tablename__ = "messages"
    message_id: Mapped[str] = mapped_column(String(64), primary_key=True, default=_id)
    conversation_id: Mapped[str] = mapped_column(ForeignKey("conversations.conversation_id"), index=True)
    role: Mapped[str] = mapped_column(String(16))
    content: Mapped[str] = mapped_column(Text)
    citations: Mapped[dict] = mapped_column(JSON, default=dict)
    created_at: Mapped[float] = mapped_column(Float, default=time.time)


class Job(Base):
    __tablename__ = "jobs"
    job_id: Mapped[str] = mapped_column(String(64), primary_key=True, default=_id)
    kind: Mapped[str] = mapped_column(String(32))                 # ingestion | deletion | neo4j_sync
    status: Mapped[str] = mapped_column(String(16), default="pending")   # pending | running | done | failed
    payload: Mapped[dict] = mapped_column(JSON, default=dict)
    result: Mapped[dict] = mapped_column(JSON, default=dict)
    created_at: Mapped[float] = mapped_column(Float, default=time.time)


class Metadata(Base):
    __tablename__ = "metadata"
    key: Mapped[str] = mapped_column(String(100), primary_key=True)
    value: Mapped[dict] = mapped_column(JSON, default=dict)


def make_session_factory(url: str | None = None):
    url = url or os.environ.get("PKA_DATABASE_URL") or "sqlite:///./pka_app.sqlite"
    engine = create_engine(url, future=True, connect_args={"check_same_thread": False} if url.startswith("sqlite") else {})
    Base.metadata.create_all(engine)
    return sessionmaker(engine, expire_on_commit=False), engine


def postgres_ddl() -> str:
    from sqlalchemy.dialects import postgresql
    from sqlalchemy.schema import CreateIndex, CreateTable
    stmts = []
    for t in Base.metadata.sorted_tables:
        stmts.append(str(CreateTable(t).compile(dialect=postgresql.dialect())).strip() + ";")
        stmts += [str(CreateIndex(i).compile(dialect=postgresql.dialect())).strip() + ";" for i in t.indexes]
    return "\n\n".join(stmts)
