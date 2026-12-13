"""Sessions and their messages in SQLite."""
from __future__ import annotations
from .i18n import tr
from .images import content_image_count, content_text

import json
import sqlite3
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class Session:
    id: str
    cwd: str
    title: str = tr("Новая сессия")
    model: str = ""
    created: float = field(default_factory=time.time)
    updated: float = field(default_factory=time.time)
    tokens_in: int = 0
    tokens_out: int = 0
    messages: list[dict[str, Any]] = field(default_factory=list)
    store: Store | None = field(default=None, repr=False, compare=False)
    tokens_cached: int = 0
    tokens_cache_write: int = 0
    cost_usd: float = 0.0
    last_prompt_tokens: int = 0
    message_count: int = 0

    def add(self, message: dict[str, Any]) -> None:
        self.messages.append(message)
        if self.title == tr("Новая сессия") and message.get("role") == "user":
            raw = message.get("content", "")
            text = " ".join(content_text(raw).split())
            if not text and content_image_count(raw):
                text = tr("Изображение")
            self.title = text[:60] + ("…" if len(text) > 60 else "")
        self.updated = time.time()
        if self.store:
            self.store.append(self, message)


class Store:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._lock = threading.Lock()
        with self._lock, self._db:
            self._db.execute("PRAGMA journal_mode=WAL")
            self._db.execute("PRAGMA busy_timeout=5000")
            self._db.executescript("""
                CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY, cwd TEXT, title TEXT, model TEXT,
                    created REAL, updated REAL, tokens_in INT DEFAULT 0, tokens_out INT DEFAULT 0,
                    tokens_cached INT DEFAULT 0, tokens_cache_write INT DEFAULT 0, cost_usd REAL DEFAULT 0.0);
                CREATE TABLE IF NOT EXISTS messages (
                    session_id TEXT, idx INT, data TEXT, PRIMARY KEY (session_id, idx));
                CREATE TABLE IF NOT EXISTS snapshots (
                    session_id TEXT, turn INT, path TEXT, existed INT, content BLOB,
                    PRIMARY KEY (session_id, turn, path));
                CREATE TABLE IF NOT EXISTS turn_links (
                    session_id TEXT, msg_idx INT, turn INT,
                    PRIMARY KEY (session_id, msg_idx));
            """)
            cols = {r[1] for r in self._db.execute("PRAGMA table_info(sessions)").fetchall()}
            if "tokens_cached" not in cols:
                self._db.execute("ALTER TABLE sessions ADD COLUMN tokens_cached INT DEFAULT 0")
            if "tokens_cache_write" not in cols:
                self._db.execute("ALTER TABLE sessions ADD COLUMN tokens_cache_write INT DEFAULT 0")
            if "cost_usd" not in cols:
                self._db.execute("ALTER TABLE sessions ADD COLUMN cost_usd REAL DEFAULT 0.0")

    def create(self, cwd: str, model: str = "") -> Session:
        s = Session(id=uuid.uuid4().hex, cwd=cwd, model=model, store=self)
        self._save_session(s)
        return s

    def fork(self, source: Session, title: str = "") -> Session:
        """Clone an existing session's messages into a new independent session."""
        fork_title = title.strip() or (f"Fork: {source.title}"[:64])
        s = Session(
            id=uuid.uuid4().hex,
            cwd=source.cwd,
            title=fork_title,
            model=source.model,
            messages=[json.loads(json.dumps(m)) for m in source.messages],
            store=self,
        )
        self.replace_messages(s)
        return s

    def _save_session(self, s: Session) -> None:
        with self._lock, self._db:
            self._db.execute(
                "INSERT INTO sessions (id, cwd, title, model, created, updated, tokens_in, tokens_out, "
                "tokens_cached, tokens_cache_write, cost_usd) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET "
                "title=excluded.title, model=excluded.model, updated=excluded.updated, "
                "tokens_in=excluded.tokens_in, tokens_out=excluded.tokens_out, "
                "tokens_cached=excluded.tokens_cached, tokens_cache_write=excluded.tokens_cache_write, "
                "cost_usd=excluded.cost_usd",
                (s.id, s.cwd, s.title, s.model, s.created, s.updated, s.tokens_in, s.tokens_out,
                 s.tokens_cached, s.tokens_cache_write, s.cost_usd))

    def append(self, s: Session, message: dict[str, Any]) -> None:
        with self._lock, self._db:
            self._db.execute("INSERT OR REPLACE INTO messages VALUES (?,?,?)",
                             (s.id, len(s.messages) - 1, json.dumps(message, ensure_ascii=False)))
        self._save_session(s)

    def replace_messages(self, s: Session) -> None:
        """Rewrite the whole history (after compaction)."""
        with self._lock, self._db:
            self._db.execute("DELETE FROM messages WHERE session_id = ?", (s.id,))
            self._db.executemany("INSERT INTO messages VALUES (?,?,?)",
                                 [(s.id, i, json.dumps(m, ensure_ascii=False)) for i, m in enumerate(s.messages)])
        self._save_session(s)

    # -- file snapshots for /undo ---------------------------------------------------
    def add_snapshot(self, session_id: str, turn: int, path: str, existed: bool, content: bytes) -> None:
        with self._lock, self._db:  # first snapshot of a file within a turn wins
            self._db.execute("INSERT OR IGNORE INTO snapshots VALUES (?,?,?,?,?)",
                             (session_id, turn, path, int(existed), content))

    def last_snapshot_turn(self, session_id: str) -> tuple[int, list[tuple[str, bool, bytes]]] | None:
        with self._lock:
            row = self._db.execute("SELECT MAX(turn) FROM snapshots WHERE session_id = ?", (session_id,)).fetchone()
            if not row or row[0] is None:
                return None
            files = self._db.execute("SELECT path, existed, content FROM snapshots WHERE session_id = ? AND turn = ?",
                                     (session_id, row[0])).fetchall()
        return row[0], [(p, bool(e), c) for p, e, c in files]

    def drop_snapshot_turn(self, session_id: str, turn: int) -> None:
        with self._lock, self._db:
            self._db.execute("DELETE FROM snapshots WHERE session_id = ? AND turn = ?", (session_id, turn))

    def add_turn_link(self, session_id: str, msg_idx: int, turn: int) -> None:
        with self._lock, self._db:
            self._db.execute("INSERT OR REPLACE INTO turn_links VALUES (?,?,?)", (session_id, msg_idx, turn))

    def turn_links(self, session_id: str) -> list[tuple[int, int]]:
        with self._lock:
            rows = self._db.execute(
                "SELECT msg_idx, turn FROM turn_links WHERE session_id = ? ORDER BY msg_idx",
                (session_id,),
            ).fetchall()
        return [(int(r[0]), int(r[1])) for r in rows]

    def drop_turn_links_from(self, session_id: str, min_msg_idx: int) -> None:
        with self._lock, self._db:
            self._db.execute("DELETE FROM turn_links WHERE session_id = ? AND msg_idx >= ?",
                             (session_id, min_msg_idx))

    def snapshot_turns_since(self, session_id: str, min_turn: int) -> list[tuple[int, list[tuple[str, bool, bytes]]]]:
        """Return all snapshot turns >= min_turn in reverse chronological order (newest first)."""
        with self._lock:
            turns = [
                r[0] for r in self._db.execute(
                    "SELECT DISTINCT turn FROM snapshots WHERE session_id = ? AND turn >= ? ORDER BY turn DESC",
                    (session_id, min_turn),
                ).fetchall()
            ]
            out: list[tuple[int, list[tuple[str, bool, bytes]]]] = []
            for turn in turns:
                files = self._db.execute(
                    "SELECT path, existed, content FROM snapshots WHERE session_id = ? AND turn = ?",
                    (session_id, turn),
                ).fetchall()
                out.append((turn, [(p, bool(e), c) for p, e, c in files]))
        return out

    def usage_summary(self, days: int | None = None) -> dict[str, Any]:
        """Aggregate token and cost usage across sessions (optionally restricted to last ``days`` days)."""
        q = ("SELECT COUNT(*), COALESCE(SUM(tokens_in),0), COALESCE(SUM(tokens_out),0), "
             "COALESCE(SUM(tokens_cached),0), COALESCE(SUM(tokens_cache_write),0), COALESCE(SUM(cost_usd),0.0) "
             "FROM sessions")
        params: tuple[Any, ...] = ()
        if days is not None:
            since = time.time() - days * 86400
            q += " WHERE updated >= ?"
            params = (since,)
        with self._lock:
            row = self._db.execute(q, params).fetchone()
        return {
            "sessions": int(row[0] or 0),
            "tokens_in": int(row[1] or 0),
            "tokens_out": int(row[2] or 0),
            "tokens_cached": int(row[3] or 0),
            "tokens_cache_write": int(row[4] or 0),
            "cost_usd": float(row[5] or 0.0),
        }

    def touch(self, s: Session) -> None:
        self._save_session(s)

    def rename(self, session_id: str, title: str) -> bool:
        clean = " ".join(title.split())[:80]
        if not clean:
            return False
        with self._lock, self._db:
            cur = self._db.execute(
                "UPDATE sessions SET title = ?, updated = ? WHERE id = ?",
                (clean, time.time(), session_id),
            )
        return cur.rowcount > 0

    def delete(self, session_id: str) -> bool:
        with self._lock, self._db:
            self._db.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
            self._db.execute("DELETE FROM snapshots WHERE session_id = ?", (session_id,))
            self._db.execute("DELETE FROM turn_links WHERE session_id = ?", (session_id,))
            cur = self._db.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
        return cur.rowcount > 0

    def list(self, cwd: str | None = None, limit: int = 50, include_empty: bool = True) -> list[Session]:
        q = (
            "SELECT s.id, s.cwd, s.title, s.model, s.created, s.updated, s.tokens_in, s.tokens_out, "
            "s.tokens_cached, s.tokens_cache_write, s.cost_usd, "
            "(SELECT COUNT(*) FROM messages m WHERE m.session_id = s.id) AS msg_cnt "
            "FROM sessions s"
        )
        clauses: list[str] = []
        params: list[Any] = []
        if cwd:
            clauses.append("s.cwd = ?")
            params.append(cwd)
        if not include_empty:
            clauses.append("EXISTS (SELECT 1 FROM messages m WHERE m.session_id = s.id)")
        if clauses:
            q += " WHERE " + " AND ".join(clauses)
        q += " ORDER BY s.updated DESC LIMIT ?"
        params.append(limit)
        with self._lock:
            rows = self._db.execute(q, params).fetchall()
        return [Session(id=r[0], cwd=r[1], title=r[2], model=r[3], created=r[4], updated=r[5],
                        tokens_in=r[6], tokens_out=r[7], tokens_cached=r[8] or 0,
                        tokens_cache_write=r[9] or 0, cost_usd=float(r[10] or 0.0),
                        message_count=int(r[11] or 0), store=self) for r in rows]

    def load(self, session_id: str) -> Session | None:
        with self._lock:
            row = self._db.execute(
                "SELECT id, cwd, title, model, created, updated, tokens_in, tokens_out, "
                "tokens_cached, tokens_cache_write, cost_usd FROM sessions WHERE id = ?", (session_id,)).fetchone()
            if not row:
                return None
            msgs = self._db.execute("SELECT data FROM messages WHERE session_id = ? ORDER BY idx",
                                    (session_id,)).fetchall()
        s = Session(id=row[0], cwd=row[1], title=row[2], model=row[3], created=row[4], updated=row[5],
                    tokens_in=row[6], tokens_out=row[7], tokens_cached=row[8] or 0,
                    tokens_cache_write=row[9] or 0, cost_usd=float(row[10] or 0.0),
                    message_count=len(msgs), store=self)
        s.messages = [json.loads(m[0]) for m in msgs]
        return s

    def close(self) -> None:
        with self._lock:
            self._db.close()
