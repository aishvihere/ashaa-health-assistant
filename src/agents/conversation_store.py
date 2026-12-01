"""Persistent conversation history (the `history` list from src.agents.memory), kept in SQLite.

Why this and not a LangGraph SQLite/Postgres checkpointer: the only thing that must survive a restart for follow-up
questions to keep working is the plain text of the recent exchanges. Storing exactly that as JSON means no new
dependencies, nothing complex serialized to disk (retrieved documents, tool messages), and easy retention and
deletion. Pending calculator approvals stay in the in-memory checkpointer; they are short-lived, and a restart
just means the user asks again.

Design
  * Every conversation is keyed by (owner, thread_id) HASHED together, so neither the visitor id nor the thread id
    is stored in clear. A different visitor using the same thread_id gets a different key - and so an empty history
    (no cross-visitor leaks even if a thread_id were guessed).
  * Only user messages and the answers they saw are stored (already bounded by src.agents.memory). No files, no
    retrieved documents, no model internals.
  * Retention: rows not updated for `retention_days` (default 30) are purged at startup and every few hundred saves.
  * A damaged row never breaks a request: it reads as an empty history.
  * delete() backs the API's "forget this conversation" endpoint.

Settings (environment):  ASHAA_HISTORY_BACKEND = sqlite (default) | off      ASHAA_HISTORY_PATH (default
data/conversations.sqlite)      ASHAA_HISTORY_DAYS (default 30).

Single-server by design (SQLite file). For several servers, implement the same four methods on Postgres - the
class is the only thing that talks to the database.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import sqlite3
import threading
import time
from pathlib import Path

from src.agents.memory import MAX_STORED, STORE_CHARS

logger = logging.getLogger("ashaa.api")

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PATH = ROOT / "data" / "conversations.sqlite"
_ROLES = ("user", "assistant")


def _key(owner: str, thread_id: str) -> str:
    return hashlib.sha256(f"{owner}\x00{thread_id}".encode("utf-8")).hexdigest()


def _clean(history) -> list[dict]:
    """Keep only well-formed messages, bounded in count and length (defence against a damaged or tampered row)."""
    out = []
    for m in history if isinstance(history, list) else []:
        if isinstance(m, dict) and m.get("role") in _ROLES and isinstance(m.get("content"), str):
            out.append({"role": m["role"], "content": m["content"][:STORE_CHARS]})
    return out[-MAX_STORED:]


class NullStore:
    """Persistence switched off: history lives only in the process (the in-memory checkpointer)."""

    enabled = False

    def load(self, owner: str, thread_id: str) -> list[dict]:
        return []

    def save(self, owner: str, thread_id: str, history: list[dict]) -> None:
        return None

    def delete(self, owner: str, thread_id: str) -> bool:
        return False

    def purge(self) -> int:
        return 0

    def count(self) -> int:
        return 0


class ConversationStore:
    enabled = True

    def __init__(self, path: Path | str | None = None, retention_days: float = 30, clock=time.time, purge_every: int = 200):
        self.path = Path(path) if path else DEFAULT_PATH
        self.retention_days, self.clock, self.purge_every = retention_days, clock, purge_every
        self._lock = threading.Lock()
        self._saves = 0
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(self.path), check_same_thread=False, isolation_level=None)
        with self._lock:
            self._db.execute("PRAGMA journal_mode=WAL")
            self._db.execute("CREATE TABLE IF NOT EXISTS conversations (key TEXT PRIMARY KEY, history TEXT NOT NULL, updated REAL NOT NULL)")
            self._db.execute("CREATE INDEX IF NOT EXISTS idx_conversations_updated ON conversations(updated)")
        self.purge()

    def load(self, owner: str, thread_id: str) -> list[dict]:
        with self._lock:
            row = self._db.execute("SELECT history FROM conversations WHERE key = ?", (_key(owner, thread_id),)).fetchone()
        if not row:
            return []
        try:
            return _clean(json.loads(row[0]))
        except (ValueError, TypeError):
            logger.warning("unreadable conversation row ignored")
            return []

    def save(self, owner: str, thread_id: str, history: list[dict]) -> None:
        history = _clean(history)
        with self._lock:
            if history:
                self._db.execute("INSERT INTO conversations(key, history, updated) VALUES (?, ?, ?) "
                                 "ON CONFLICT(key) DO UPDATE SET history = excluded.history, updated = excluded.updated",
                                 (_key(owner, thread_id), json.dumps(history, ensure_ascii=False), self.clock()))
            else:
                self._db.execute("DELETE FROM conversations WHERE key = ?", (_key(owner, thread_id),))
            self._saves += 1
            due = self.purge_every and self._saves % self.purge_every == 0
        if due:
            self.purge()

    def delete(self, owner: str, thread_id: str) -> bool:
        with self._lock:
            return self._db.execute("DELETE FROM conversations WHERE key = ?", (_key(owner, thread_id),)).rowcount > 0

    def purge(self) -> int:
        """Delete conversations idle for longer than the retention period. Returns how many were removed."""
        cutoff = self.clock() - self.retention_days * 86400
        with self._lock:
            return self._db.execute("DELETE FROM conversations WHERE updated < ?", (cutoff,)).rowcount

    def count(self) -> int:
        with self._lock:
            return self._db.execute("SELECT COUNT(*) FROM conversations").fetchone()[0]

    def close(self) -> None:
        with self._lock:
            self._db.close()


_store = None


def get_store():
    """Process-wide store from the environment (created on first use)."""
    global _store
    if _store is None:
        backend = (os.environ.get("ASHAA_HISTORY_BACKEND") or "sqlite").strip().lower()
        if backend == "off":
            _store = NullStore()
        elif backend == "sqlite":
            try:
                days = float(os.environ.get("ASHAA_HISTORY_DAYS") or 30)
            except ValueError:
                days = 30.0
            _store = ConversationStore(os.environ.get("ASHAA_HISTORY_PATH") or None, retention_days=days)
        else:
            raise RuntimeError(f"ASHAA_HISTORY_BACKEND must be 'sqlite' or 'off', got {backend!r}")
    return _store


def set_store(store) -> None:
    """Replace the process-wide store (tests, or a custom backend)."""
    global _store
    _store = store
