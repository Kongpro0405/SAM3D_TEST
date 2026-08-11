"""SQLite-backed job store (contract sections 4.5 / 5).

Design constraints:
- stdlib ``sqlite3`` only, WAL journal mode, one short-lived connection per call
  (safe across threads AND across the two service containers sharing /data);
- JSON payload columns stored as TEXT;
- ``claim_next`` is atomic via ``BEGIN IMMEDIATE`` so two workers can never
  claim the same job.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .ids import new_id

_JSON_FIELDS = frozenset({"request", "progress", "error", "result"})
_UPDATABLE_FIELDS = frozenset(
    {"status", "started_at", "finished_at", "request", "progress", "error", "result"}
)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    job_id      TEXT PRIMARY KEY,
    kind        TEXT NOT NULL,
    status      TEXT NOT NULL,
    created_at  TEXT NOT NULL,
    started_at  TEXT,
    finished_at TEXT,
    request     TEXT NOT NULL,
    progress    TEXT,
    error       TEXT,
    result      TEXT
);
CREATE INDEX IF NOT EXISTS idx_jobs_kind_status ON jobs (kind, status);
"""


def utc_now_iso() -> str:
    """ISO8601 UTC with seconds precision and Z suffix, e.g. 2026-08-11T09:00:00Z."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass
class Job:
    job_id: str
    kind: str
    status: str
    created_at: str
    started_at: str | None
    finished_at: str | None
    request: dict
    progress: dict | None
    error: dict | None
    result: dict | None


def _row_to_job(row: sqlite3.Row) -> Job:
    def _loads(value: str | None) -> dict | None:
        return None if value is None else json.loads(value)

    return Job(
        job_id=row["job_id"],
        kind=row["kind"],
        status=row["status"],
        created_at=row["created_at"],
        started_at=row["started_at"],
        finished_at=row["finished_at"],
        request=json.loads(row["request"]),
        progress=_loads(row["progress"]),
        error=_loads(row["error"]),
        result=_loads(row["result"]),
    )


class JobStore:
    def __init__(self, db_path: Path) -> None:
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as conn:
            conn.executescript(_SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        # isolation_level=None -> autocommit; transactions are explicit (BEGIN IMMEDIATE).
        conn = sqlite3.connect(str(self._db_path), timeout=30.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=30000")
        conn.execute("PRAGMA synchronous=NORMAL")
        return conn

    def create(self, kind: str, request: dict, prefix: str) -> Job:
        job_id = new_id(prefix)
        now = utc_now_iso()
        with closing(self._connect()) as conn:
            conn.execute(
                "INSERT INTO jobs (job_id, kind, status, created_at, started_at,"
                " finished_at, request, progress, error, result)"
                " VALUES (?, ?, 'queued', ?, NULL, NULL, ?, NULL, NULL, NULL)",
                (job_id, kind, now, json.dumps(request)),
            )
        return Job(
            job_id=job_id,
            kind=kind,
            status="queued",
            created_at=now,
            started_at=None,
            finished_at=None,
            request=request,
            progress=None,
            error=None,
            result=None,
        )

    def get(self, job_id: str) -> Job | None:
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT * FROM jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
        return None if row is None else _row_to_job(row)

    def claim_next(self, kind: str) -> Job | None:
        """Atomically move the oldest queued job of `kind` to running and return it."""
        now = utc_now_iso()
        with closing(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                row = conn.execute(
                    "SELECT job_id FROM jobs WHERE kind = ? AND status = 'queued'"
                    " ORDER BY rowid ASC LIMIT 1",
                    (kind,),
                ).fetchone()
                if row is None:
                    conn.execute("COMMIT")
                    return None
                job_id = row["job_id"]
                conn.execute(
                    "UPDATE jobs SET status = 'running', started_at = ?"
                    " WHERE job_id = ?",
                    (now, job_id),
                )
                conn.execute("COMMIT")
            except BaseException:
                conn.execute("ROLLBACK")
                raise
            claimed = conn.execute(
                "SELECT * FROM jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
        return _row_to_job(claimed)

    def update(self, job_id: str, **fields: Any) -> None:
        if not fields:
            return
        assignments: list[str] = []
        params: list[Any] = []
        for name, value in fields.items():
            if name not in _UPDATABLE_FIELDS:
                raise ValueError(f"unknown job field: {name}")
            assignments.append(f"{name} = ?")
            if name in _JSON_FIELDS and value is not None:
                params.append(json.dumps(value))
            else:
                params.append(value)
        params.append(job_id)
        with closing(self._connect()) as conn:
            conn.execute(
                f"UPDATE jobs SET {', '.join(assignments)} WHERE job_id = ?",
                params,
            )

    def queue_position(self, job_id: str) -> int | None:
        """0-based position among queued jobs of the same kind; None unless queued."""
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT rowid, kind, status FROM jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
            if row is None or row["status"] != "queued":
                return None
            ahead = conn.execute(
                "SELECT COUNT(*) AS n FROM jobs WHERE kind = ? AND status = 'queued'"
                " AND rowid < ?",
                (row["kind"], row["rowid"]),
            ).fetchone()
        return int(ahead["n"])

    def queue_depth(self, kind: str) -> int:
        """Number of jobs of `kind` still waiting or executing (for /healthz)."""
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS n FROM jobs WHERE kind = ?"
                " AND status IN ('queued', 'running')",
                (kind,),
            ).fetchone()
        return int(row["n"])

    def fail_running(self, kind: str, error: dict) -> int:
        """Mark every running job of `kind` failed (startup recovery). Returns count."""
        now = utc_now_iso()
        with closing(self._connect()) as conn:
            cursor = conn.execute(
                "UPDATE jobs SET status = 'failed', error = ?, finished_at = ?"
                " WHERE kind = ? AND status = 'running'",
                (json.dumps(error), now, kind),
            )
            return cursor.rowcount
