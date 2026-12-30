"""SQLite state store for DeepPeak Forge."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from typing import Any


def utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


SCHEMA = """
CREATE TABLE IF NOT EXISTS kv (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS slots (
    slot_id TEXT PRIMARY KEY,
    state TEXT NOT NULL DEFAULT 'open',
    wins INTEGER NOT NULL DEFAULT 0,
    attempts INTEGER NOT NULL DEFAULT 0,
    consecutive_failures INTEGER NOT NULL DEFAULT 0,
    last_attempt_at TEXT
);

CREATE TABLE IF NOT EXISTS attempts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    slot_id TEXT NOT NULL,
    parent_attempt_id INTEGER,
    fix_index INTEGER NOT NULL DEFAULT 0,
    title TEXT NOT NULL DEFAULT '',
    hypothesis TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL,
    failed_stage TEXT NOT NULL DEFAULT '',
    reason TEXT NOT NULL DEFAULT '',
    commit_sha TEXT NOT NULL DEFAULT '',
    revert_sha TEXT NOT NULL DEFAULT '',
    promoted_sha TEXT NOT NULL DEFAULT '',
    metric_name TEXT NOT NULL DEFAULT '',
    primary_ms_before REAL,
    primary_ms_after REAL,
    speedup_pct REAL,
    tps_before REAL,
    tps_after REAL,
    parity_ok INTEGER,
    diff_path TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    finished_at TEXT
);

CREATE TABLE IF NOT EXISTS lessons (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    slot_id TEXT NOT NULL,
    attempt_id INTEGER,
    outcome TEXT NOT NULL,
    summary TEXT NOT NULL,
    detail TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);
"""


class ForgeDB:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(path), timeout=10.0)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA busy_timeout=5000")
        self.conn.executescript(SCHEMA)
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    def get_kv(self, key: str, default: Any = None) -> Any:
        row = self.conn.execute("SELECT value FROM kv WHERE key = ?", (key,)).fetchone()
        if row is None:
            return default
        try:
            return json.loads(row["value"])
        except json.JSONDecodeError:
            return row["value"]

    def set_kv(self, key: str, value: Any) -> None:
        raw = json.dumps(value, sort_keys=True)
        self.conn.execute(
            "INSERT INTO kv(key, value, updated_at) VALUES (?, ?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at",
            (key, raw, utcnow()),
        )
        self.conn.commit()

    def ensure_slot(self, slot_id: str) -> None:
        self.conn.execute(
            "INSERT OR IGNORE INTO slots(slot_id, state) VALUES (?, 'open')",
            (slot_id,),
        )
        self.conn.commit()

    def get_slot(self, slot_id: str) -> dict[str, Any]:
        self.ensure_slot(slot_id)
        row = self.conn.execute("SELECT * FROM slots WHERE slot_id = ?", (slot_id,)).fetchone()
        return dict(row)

    def set_slot_state(self, slot_id: str, state: str) -> None:
        self.ensure_slot(slot_id)
        self.conn.execute(
            "UPDATE slots SET state = ?, last_attempt_at = ? WHERE slot_id = ?",
            (state, utcnow(), slot_id),
        )
        self.conn.commit()

    def record_slot_outcome(self, slot_id: str, won: bool) -> None:
        self.ensure_slot(slot_id)
        if won:
            self.conn.execute(
                "UPDATE slots SET wins = wins + 1, attempts = attempts + 1, "
                "consecutive_failures = 0, last_attempt_at = ? WHERE slot_id = ?",
                (utcnow(), slot_id),
            )
        else:
            self.conn.execute(
                "UPDATE slots SET attempts = attempts + 1, "
                "consecutive_failures = consecutive_failures + 1, last_attempt_at = ? WHERE slot_id = ?",
                (utcnow(), slot_id),
            )
        self.conn.commit()

    def create_attempt(
        self,
        slot_id: str,
        fix_index: int = 0,
        parent_attempt_id: int | None = None,
        title: str = "",
        hypothesis: str = "",
    ) -> int:
        cur = self.conn.execute(
            "INSERT INTO attempts(slot_id, parent_attempt_id, fix_index, title, hypothesis, status, created_at) "
            "VALUES (?, ?, ?, ?, ?, 'running', ?)",
            (slot_id, parent_attempt_id, fix_index, title, hypothesis, utcnow()),
        )
        self.conn.commit()
        return int(cur.lastrowid)

    def update_attempt(self, attempt_id: int, **fields: Any) -> None:
        if not fields:
            return
        cols = []
        vals = []
        for k, v in fields.items():
            cols.append(f"{k} = ?")
            vals.append(v)
        vals.append(attempt_id)
        self.conn.execute(f"UPDATE attempts SET {', '.join(cols)} WHERE id = ?", vals)
        self.conn.commit()

    def add_lesson(
        self, slot_id: str, attempt_id: int | None, outcome: str, summary: str, detail: str = ""
    ) -> None:
        self.conn.execute(
            "INSERT INTO lessons(slot_id, attempt_id, outcome, summary, detail, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (slot_id, attempt_id, outcome, summary, detail[:4000], utcnow()),
        )
        self.conn.commit()

    def recent_lessons(self, slot_id: str, limit: int = 8) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT id, attempt_id, outcome, summary, detail, created_at "
            "FROM lessons WHERE slot_id = ? ORDER BY id DESC LIMIT ?",
            (slot_id, limit),
        ).fetchall()
        return [dict(r) for r in reversed(rows)]

    def recent_attempts(self, limit: int = 15) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM attempts ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_attempt(self, attempt_id: int) -> dict[str, Any] | None:
        row = self.conn.execute("SELECT * FROM attempts WHERE id = ?", (attempt_id,)).fetchone()
        return dict(row) if row is not None else None

    def all_slots(self) -> dict[str, dict[str, Any]]:
        rows = self.conn.execute("SELECT * FROM slots").fetchall()
        return {str(r["slot_id"]): dict(r) for r in rows}

    def lessons_for_attempt(self, attempt_id: int) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT id, slot_id, attempt_id, outcome, summary, detail, created_at "
            "FROM lessons WHERE attempt_id = ? ORDER BY id ASC",
            (attempt_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    def summary_counts(self) -> dict[str, int]:
        rows = self.conn.execute("SELECT status, COUNT(*) AS n FROM attempts GROUP BY status").fetchall()
        return {str(r["status"]): int(r["n"]) for r in rows}
