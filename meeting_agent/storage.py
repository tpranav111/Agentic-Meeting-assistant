from __future__ import annotations

from dataclasses import dataclass
import threading
from pathlib import Path
import sqlite3
from typing import Iterable, Optional

from .parsers import ActionItem


@dataclass
class MeetingRecord:
    meeting_id: int
    path: str
    content_hash: str


class Storage:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._lock = threading.Lock()
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS meetings (
                    id INTEGER PRIMARY KEY,
                    path TEXT NOT NULL,
                    content_hash TEXT NOT NULL UNIQUE,
                    summary_md TEXT NOT NULL,
                    decisions TEXT NOT NULL,
                    risks TEXT NOT NULL,
                    open_questions TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT (datetime('now'))
                );

                CREATE TABLE IF NOT EXISTS action_items (
                    id INTEGER PRIMARY KEY,
                    meeting_id INTEGER NOT NULL,
                    description TEXT NOT NULL,
                    owner TEXT,
                    due_date TEXT,
                    confidence REAL NOT NULL,
                    evidence TEXT,
                    status TEXT NOT NULL DEFAULT 'open',
                    created_at TEXT NOT NULL DEFAULT (datetime('now')),
                    FOREIGN KEY (meeting_id) REFERENCES meetings(id)
                );

                CREATE TABLE IF NOT EXISTS follow_up_questions (
                    id INTEGER PRIMARY KEY,
                    meeting_id INTEGER NOT NULL,
                    question TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT (datetime('now')),
                    FOREIGN KEY (meeting_id) REFERENCES meetings(id)
                );
                """
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def has_hash(self, content_hash: str) -> bool:
        with self._lock:
            cur = self._conn.execute(
                "SELECT 1 FROM meetings WHERE content_hash = ?", (content_hash,)
            )
            return cur.fetchone() is not None

    def insert_meeting(
        self,
        path: str,
        content_hash: str,
        summary_md: str,
        decisions: str,
        risks: str,
        open_questions: str,
        model_id: str,
    ) -> MeetingRecord:
        with self._lock:
            existing = self._conn.execute(
                "SELECT id FROM meetings WHERE content_hash = ?",
                (content_hash,),
            ).fetchone()
            if existing:
                meeting_id = existing[0]
                self._conn.execute(
                    """
                    UPDATE meetings
                    SET path = ?, summary_md = ?, decisions = ?, risks = ?, open_questions = ?, model_id = ?, created_at = datetime('now')
                    WHERE id = ?
                    """,
                    (path, summary_md, decisions, risks, open_questions, model_id, meeting_id),
                )
                self._conn.execute(
                    "DELETE FROM action_items WHERE meeting_id = ?", (meeting_id,)
                )
                self._conn.execute(
                    "DELETE FROM follow_up_questions WHERE meeting_id = ?", (meeting_id,)
                )
                self._conn.commit()
                return MeetingRecord(meeting_id, path, content_hash)

            cur = self._conn.execute(
                """
                INSERT INTO meetings (path, content_hash, summary_md, decisions, risks, open_questions, model_id)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (path, content_hash, summary_md, decisions, risks, open_questions, model_id),
            )
            self._conn.commit()
            return MeetingRecord(cur.lastrowid, path, content_hash)

    def insert_action_items(self, meeting_id: int, items: Iterable[ActionItem]) -> None:
        rows = [
            (
                meeting_id,
                item.description,
                item.owner,
                item.due_date,
                item.confidence,
                item.evidence,
            )
            for item in items
        ]
        with self._lock:
            self._conn.executemany(
                """
                INSERT INTO action_items (meeting_id, description, owner, due_date, confidence, evidence)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
            self._conn.commit()

    def insert_follow_up_questions(self, meeting_id: int, questions: Iterable[str]) -> None:
        rows = [(meeting_id, q) for q in questions]
        with self._lock:
            self._conn.executemany(
                "INSERT INTO follow_up_questions (meeting_id, question) VALUES (?, ?)",
                rows,
            )
            self._conn.commit()
