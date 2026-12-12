"""M12 — Mémoire conversationnelle persistante (SQLite).

- Sessions associées à un notebook ; messages (question, réponse, citations, plan) ; état court terme : périmètre,
  document sélectionné, intentions précédentes, concept « focus » (référent des pronoms).
- Résolution des questions de suivi : « Quels sont ses avantages ? » → « Quels sont les avantages de DDP ? » ;
  « Compare-le avec FSDP » → « Compare DDP avec FSDP » ; « Et pour OSPF ? » → reprise de la dernière question.
- Mémoire long terme par notebook : notes persistantes (faits épinglés par l'utilisateur), jamais inventées.
"""

from __future__ import annotations

import json
import re
import sqlite3
import time
import uuid
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path

from core.text import content_terms, fold

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (session_id TEXT PRIMARY KEY, user_id TEXT, notebook_id TEXT, created_at REAL, state TEXT);
CREATE TABLE IF NOT EXISTS messages (id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, role TEXT, content TEXT,
    resolved_question TEXT, metadata TEXT, created_at REAL, FOREIGN KEY(session_id) REFERENCES sessions(session_id));
CREATE TABLE IF NOT EXISTS notebook_memory (id INTEGER PRIMARY KEY AUTOINCREMENT, notebook_id TEXT, note TEXT, source TEXT, created_at REAL);
CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id);
"""


@dataclass
class SessionState:
    scope_mode: str = "GLOBAL"
    document_ids: list[str] | None = None
    notebook_id: str | None = None
    focus: list[str] = field(default_factory=list)          # concepts/sujets récents (plus récent en premier)
    last_question: str | None = None
    last_intent: str | None = None
    intents: list[str] = field(default_factory=list)


_POSS = re.compile(r"\b(ses|son|sa|leurs?|its|their)\s+(\w+)", re.I)
_OBJ_FR = re.compile(r"\b(\w+)-(le|la|les|lui)\b", re.I)
_PRON_EN = re.compile(r"\b(it|them|this one|that one)\b", re.I)
_PRON_FR = re.compile(r"\b(celui-ci|celle-ci|ce dernier|cette derni[eè]re|ce concept|cette notion)\b", re.I)
_ET_POUR = re.compile(r"^\s*(?:et|and)\s+(?:pour|pour le|pour la|for|about|concernant)?\s*(.+?)\s*\?*\s*$", re.I)


class ConversationMemory:
    def __init__(self, db_file: Path, max_turns: int = 20) -> None:
        self.db_file = Path(db_file)
        self.db_file.parent.mkdir(parents=True, exist_ok=True)
        self.max_turns = max_turns
        with closing(self._conn()) as c:
            c.executescript(SCHEMA)
            c.commit()

    def _conn(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_file, timeout=30)

    # ------------------------------------------------------------------ sessions
    def new_session(self, user_id: str = "local", notebook_id: str | None = None, state: SessionState | None = None) -> str:
        sid = uuid.uuid4().hex[:16]
        st = state or SessionState(notebook_id=notebook_id, scope_mode="NOTEBOOK" if notebook_id else "GLOBAL")
        with closing(self._conn()) as c:
            c.execute("INSERT INTO sessions VALUES (?,?,?,?,?)", (sid, user_id, notebook_id, time.time(), json.dumps(st.__dict__)))
            c.commit()
        return sid

    def get_state(self, sid: str) -> SessionState:
        with closing(self._conn()) as c:
            row = c.execute("SELECT state FROM sessions WHERE session_id=?", (sid,)).fetchone()
        if row is None:
            raise KeyError(f"session inconnue : {sid}")
        return SessionState(**json.loads(row[0]))

    def save_state(self, sid: str, st: SessionState) -> None:
        with closing(self._conn()) as c:
            c.execute("UPDATE sessions SET state=? WHERE session_id=?", (json.dumps(st.__dict__), sid))
            c.commit()

    def set_scope(self, sid: str, mode: str, document_ids: list[str] | None = None, notebook_id: str | None = None) -> SessionState:
        st = self.get_state(sid)
        if (mode, document_ids) != (st.scope_mode, st.document_ids):
            st.focus = []           # changement de document : les référents précédents ne sont plus valides
        st.scope_mode, st.document_ids, st.notebook_id = mode, document_ids, notebook_id or st.notebook_id
        self.save_state(sid, st)
        return st

    def add_message(self, sid: str, role: str, content: str, resolved_question: str | None = None, metadata: dict | None = None) -> None:
        with closing(self._conn()) as c:
            c.execute("INSERT INTO messages (session_id, role, content, resolved_question, metadata, created_at) VALUES (?,?,?,?,?,?)",
                      (sid, role, content, resolved_question, json.dumps(metadata or {}, ensure_ascii=False, default=str), time.time()))
            c.commit()

    def history(self, sid: str, limit: int | None = None) -> list[dict]:
        with closing(self._conn()) as c:
            rows = c.execute("SELECT role, content, resolved_question, metadata, created_at FROM messages WHERE session_id=? ORDER BY id",
                             (sid,)).fetchall()
        rows = rows[-(limit or self.max_turns * 2):]
        return [{"role": r[0], "content": r[1], "resolved_question": r[2], "metadata": json.loads(r[3]), "created_at": r[4]} for r in rows]

    # ------------------------------------------------------------------ mémoire long terme (notebook)
    def add_note(self, notebook_id: str, note: str, source: str = "user") -> None:
        with closing(self._conn()) as c:
            c.execute("INSERT INTO notebook_memory (notebook_id, note, source, created_at) VALUES (?,?,?,?)", (notebook_id, note, source, time.time()))
            c.commit()

    def notes(self, notebook_id: str) -> list[str]:
        with closing(self._conn()) as c:
            return [r[0] for r in c.execute("SELECT note FROM notebook_memory WHERE notebook_id=? ORDER BY id", (notebook_id,))]

    # ------------------------------------------------------------------ suivi de conversation
    @staticmethod
    def extract_focus(question: str, analysis_targets: list[str] | None = None, concepts: list[str] | None = None) -> list[str]:
        """Sujets d'une question : cibles de comparaison, sinon concepts reconnus par le graphe, sinon termes clés."""
        if analysis_targets:
            return analysis_targets
        if concepts:
            return concepts[:2]
        q = re.sub(r"^(explique|explain|d[ée]finis|define|qu['’]est[- ]ce que|what is|c['’]est quoi)\s+(le |la |les |l['’]|un |une |the |a |an )?", "",
                   question.strip(" ?"), flags=re.I)
        return [q] if 0 < len(content_terms(q)) <= 4 else content_terms(question)[:1]

    def resolve(self, sid: str, question: str) -> tuple[str, bool]:
        """Réécrit une question de suivi en question autonome. Retourne (question résolue, a_été_réécrite)."""
        st = self.get_state(sid)
        if not st.focus:
            return question, False
        ref = st.focus[0]
        q = question.strip()
        m = _ET_POUR.match(q)
        if m and st.last_question and len(content_terms(m.group(1))) <= 4:
            old = st.focus[0]
            new_q = re.sub(re.escape(old), m.group(1), st.last_question, flags=re.I) if fold(old) in fold(st.last_question) else f"{st.last_question} ({m.group(1)})"
            return new_q, True
        new = _POSS.sub(lambda mm: f"les {mm.group(2)} de {ref}" if mm.group(1).lower() in ("ses", "leurs", "leur") else
                        (f"{mm.group(2)} of {ref}" if mm.group(1).lower() in ("its", "their") else f"le {mm.group(2)} de {ref}"), q)
        new = _OBJ_FR.sub(lambda mm: f"{mm.group(1)} {ref}", new)
        new = _PRON_FR.sub(ref, new)
        new = _PRON_EN.sub(ref, new) if re.search(r"\b(compare|explain|describe|what|how|why)\b", new, re.I) else new
        return new, new != q

    def update_after_turn(self, sid: str, question: str, resolved: str, intent: str, focus: list[str]) -> SessionState:
        st = self.get_state(sid)
        st.last_question, st.last_intent = resolved, intent
        st.intents = (st.intents + [intent])[-10:]
        if focus:
            st.focus = list(dict.fromkeys(focus + st.focus))[:5]
        self.save_state(sid, st)
        return st
