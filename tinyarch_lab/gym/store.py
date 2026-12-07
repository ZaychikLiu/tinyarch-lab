"""SQLite-backed job state, idempotency cache, trajectory log, and submission archive."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from contextlib import contextmanager
from typing import Any


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"Non-finite JSON constant in ArenaStore: {value}")


def _loads_strict(text: str | None) -> Any:
    if text is None:
        return None
    return json.loads(text, parse_constant=_reject_json_constant)


def _dumps_strict(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, allow_nan=False)


class ArenaStore:
    """Persistent state store for Arena jobs, idempotency keys, trajectories, and finalized submissions."""

    def __init__(
        self,
        *,
        db_conn: sqlite3.Connection | None = None,
        lock: threading.RLock | None = None,
        db_path: str = ":memory:",
    ):
        self._owns_conn = db_conn is None
        self._lock = lock if lock is not None else threading.RLock()
        if db_conn is not None:
            self._db = db_conn
        else:
            self._db = sqlite3.connect(db_path, timeout=30, isolation_level=None, check_same_thread=False)
            self._db.row_factory = sqlite3.Row
            self._db.execute("PRAGMA busy_timeout=30000")
        self._init_schema()

    def _init_schema(self) -> None:
        with self._transaction() as db:
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS arena_jobs (
                    job_id TEXT PRIMARY KEY,
                    ledger_run_id INTEGER,
                    idempotency_key TEXT UNIQUE NOT NULL,
                    request_sha256 TEXT NOT NULL,
                    profile TEXT NOT NULL,
                    preset TEXT NOT NULL,
                    hypothesis TEXT,
                    parent_job_id TEXT,
                    status TEXT NOT NULL,
                    target_step INTEGER NOT NULL,
                    completed_step INTEGER NOT NULL,
                    quoted_flops TEXT NOT NULL,
                    charged_flops TEXT NOT NULL,
                    config_fingerprint TEXT,
                    metrics_json TEXT,
                    evidence_json TEXT,
                    error TEXT,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                )
                """
            )
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS arena_trajectory (
                    seq_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    job_id TEXT,
                    event_type TEXT NOT NULL,
                    summary_json TEXT NOT NULL,
                    created_at REAL NOT NULL
                )
                """
            )
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS arena_submissions (
                    submission_id TEXT PRIMARY KEY,
                    winner_job_id TEXT NOT NULL,
                    card_json TEXT NOT NULL,
                    trajectory_json TEXT NOT NULL,
                    bundle_json TEXT NOT NULL,
                    created_at REAL NOT NULL
                )
                """
            )

    @contextmanager
    def _transaction(self):
        with self._lock:
            self._db.execute("BEGIN IMMEDIATE")
            try:
                yield self._db
                self._db.execute("COMMIT")
            except BaseException:
                try:
                    if self._db.in_transaction:
                        self._db.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                raise

    def get_by_idempotency_key(self, idempotency_key: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._db.execute("SELECT * FROM arena_jobs WHERE idempotency_key=?", (idempotency_key,)).fetchone()
        return self._decode_job(row) if row is not None else None

    def get_job(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            row = self._db.execute("SELECT * FROM arena_jobs WHERE job_id=?", (job_id,)).fetchone()
        if row is None:
            raise KeyError(f"Unknown arena job: {job_id}")
        return self._decode_job(row)

    def create_job(
        self,
        *,
        job_id: str,
        ledger_run_id: int | None,
        idempotency_key: str,
        request_sha256: str,
        profile: str,
        preset: str,
        hypothesis: str | None,
        parent_job_id: str | None,
        status: str,
        target_step: int,
        quoted_flops: int,
        config_fingerprint: str | None,
    ) -> dict[str, Any]:
        now = time.time()
        with self._transaction() as db:
            db.execute(
                """
                INSERT INTO arena_jobs (
                    job_id, ledger_run_id, idempotency_key, request_sha256,
                    profile, preset, hypothesis, parent_job_id, status,
                    target_step, completed_step, quoted_flops, charged_flops,
                    config_fingerprint, metrics_json, evidence_json, error,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, '0', ?, NULL, NULL, NULL, ?, ?)
                """,
                (
                    job_id,
                    ledger_run_id,
                    idempotency_key,
                    request_sha256,
                    profile,
                    preset,
                    hypothesis,
                    parent_job_id,
                    status,
                    int(target_step),
                    str(int(quoted_flops)),
                    config_fingerprint,
                    now,
                    now,
                ),
            )
        return self.get_job(job_id)

    def update_job(
        self,
        job_id: str,
        *,
        status: str | None = None,
        completed_step: int | None = None,
        charged_flops: int | None = None,
        metrics: dict[str, Any] | None = None,
        evidence: dict[str, Any] | None = None,
        error: str | None = None,
    ) -> dict[str, Any]:
        updates: list[str] = ["updated_at=?"]
        params: list[Any] = [time.time()]
        if status is not None:
            updates.append("status=?")
            params.append(status)
        if completed_step is not None:
            updates.append("completed_step=?")
            params.append(int(completed_step))
        if charged_flops is not None:
            updates.append("charged_flops=?")
            params.append(str(int(charged_flops)))
        if metrics is not None:
            updates.append("metrics_json=?")
            params.append(_dumps_strict(metrics))
        if evidence is not None:
            updates.append("evidence_json=?")
            params.append(_dumps_strict(evidence))
        if error is not None:
            updates.append("error=?")
            params.append(error)
        params.append(job_id)
        with self._transaction() as db:
            db.execute(f"UPDATE arena_jobs SET {', '.join(updates)} WHERE job_id=?", params)
        return self.get_job(job_id)

    def list_jobs(self, *, status: str | None = None, limit: int | None = None) -> list[dict[str, Any]]:
        with self._lock:
            if status is not None:
                rows = self._db.execute(
                    "SELECT * FROM arena_jobs WHERE status=? ORDER BY created_at ASC, rowid ASC", (status,)
                ).fetchall()
            else:
                rows = self._db.execute("SELECT * FROM arena_jobs ORDER BY created_at ASC, rowid ASC").fetchall()
        items = [self._decode_job(r) for r in rows]
        if limit is not None:
            items = items[-int(limit) :]
        return items

    def record_event(self, job_id: str | None, event_type: str, summary: dict[str, Any]) -> int:
        now = time.time()
        with self._transaction() as db:
            cur = db.execute(
                "INSERT INTO arena_trajectory (job_id, event_type, summary_json, created_at) VALUES (?, ?, ?, ?)",
                (job_id, event_type, _dumps_strict(summary), now),
            )
            return int(cur.lastrowid or 0)

    def list_events(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._db.execute("SELECT * FROM arena_trajectory ORDER BY seq_id ASC").fetchall()
        return [
            {
                "seq_id": int(r["seq_id"]),
                "job_id": r["job_id"],
                "event_type": r["event_type"],
                "summary": _loads_strict(r["summary_json"]),
                "created_at": float(r["created_at"]),
            }
            for r in rows
        ]

    def save_submission(
        self,
        *,
        submission_id: str,
        winner_job_id: str,
        card: dict[str, Any],
        trajectory: dict[str, Any],
        bundle: dict[str, Any],
    ) -> dict[str, Any]:
        now = time.time()
        with self._transaction() as db:
            db.execute(
                """
                INSERT OR REPLACE INTO arena_submissions (
                    submission_id, winner_job_id, card_json, trajectory_json, bundle_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    submission_id,
                    winner_job_id,
                    _dumps_strict(card),
                    _dumps_strict(trajectory),
                    _dumps_strict(bundle),
                    now,
                ),
            )
        return self.get_submission(submission_id)

    def get_submission(self, submission_id: str | None = None) -> dict[str, Any]:
        with self._lock:
            if submission_id is None:
                row = self._db.execute("SELECT * FROM arena_submissions ORDER BY created_at DESC LIMIT 1").fetchone()
            else:
                row = self._db.execute(
                    "SELECT * FROM arena_submissions WHERE submission_id=?", (submission_id,)
                ).fetchone()
        if row is None:
            raise KeyError("No submission found" if submission_id is None else f"Unknown submission: {submission_id}")
        return {
            "submission_id": row["submission_id"],
            "winner_job_id": row["winner_job_id"],
            "card": _loads_strict(row["card_json"]),
            "trajectory": _loads_strict(row["trajectory_json"]),
            "bundle": _loads_strict(row["bundle_json"]),
            "created_at": float(row["created_at"]),
        }

    @staticmethod
    def _decode_job(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "job_id": row["job_id"],
            "ledger_run_id": row["ledger_run_id"],
            "idempotency_key": row["idempotency_key"],
            "request_sha256": row["request_sha256"],
            "profile": row["profile"],
            "preset": row["preset"],
            "hypothesis": row["hypothesis"],
            "parent_job_id": row["parent_job_id"],
            "status": row["status"],
            "target_step": int(row["target_step"]),
            "completed_step": int(row["completed_step"]),
            "quoted_flops": int(row["quoted_flops"]),
            "charged_flops": int(row["charged_flops"]),
            "config_fingerprint": row["config_fingerprint"],
            "metrics": _loads_strict(row["metrics_json"]),
            "evidence": _loads_strict(row["evidence_json"]),
            "error": row["error"],
            "created_at": float(row["created_at"]),
            "updated_at": float(row["updated_at"]),
        }

    def close(self) -> None:
        if self._owns_conn:
            self._db.close()
