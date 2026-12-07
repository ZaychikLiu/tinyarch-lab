"""Exact integer FLOPs accounting; reservation and settlement serialize in SQLite.

An interrupted controller leaves reservations outstanding. Recovery must explicitly
settle them conservatively; reopening a ledger never refunds uncertain execution.
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import urllib.parse
import urllib.request
from contextlib import contextmanager


def _amount(value, name="flops") -> int:
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        raise ValueError(f"{name} must be a nonnegative integer")
    try:
        result = int(value)
    except ValueError:
        raise ValueError(f"{name} must be a nonnegative integer") from None
    if result < 0 or (isinstance(value, str) and str(result) != value):
        raise ValueError(f"{name} must be a nonnegative integer")
    return result


class BudgetLedger:
    """Persistent campaign budget. Reopening requires the same campaign limits.

    FLOPs use decimal TEXT in SQLite to support budgets above signed int64;
    arithmetic uses Python integers inside BEGIN IMMEDIATE transactions.
    Rejected requests receive IDs but do not consume run slots.
    """

    def __init__(self, db_path=":memory:", total_flops=10**12, max_runs=100, *, max_rejected_rows: int = 64):
        total_flops = _amount(total_flops, "total_flops")
        max_runs = _amount(max_runs, "max_runs")
        max_rejected_rows = _amount(max_rejected_rows, "max_rejected_rows")
        self._max_rejected_rows = max_rejected_rows
        self._lock = threading.RLock()
        db_str = os.fspath(db_path) if isinstance(db_path, os.PathLike) else str(db_path)
        self._db_path_str = db_str
        is_uri = db_str.startswith("file:")
        file_target: str | None = None
        is_readonly_uri = False
        if is_uri:
            parsed = urllib.parse.urlsplit(db_str)
            query = urllib.parse.parse_qs(parsed.query)
            is_readonly_uri = "ro" in query.get("mode", [])
            if parsed.path != ":memory:" and "memory" not in query.get("mode", []):
                file_target = urllib.request.url2pathname(parsed.path) if parsed.path else None
        elif db_str != ":memory:":
            file_target = db_str
        self._db_file_path = file_target
        self._is_file_db = bool(file_target) and not is_readonly_uri
        self._db = sqlite3.connect(
            db_str,
            timeout=30,
            isolation_level=None,
            check_same_thread=False,
            uri=is_uri,
        )
        try:
            self._db.row_factory = sqlite3.Row
            self._db.execute("PRAGMA busy_timeout=30000")
            if self._is_file_db and self._db_file_path is not None:
                self._tighten_file_permissions(self._db_file_path)
                self._db.execute("PRAGMA journal_mode=WAL")
                self._tighten_file_permissions(self._db_file_path)
            with self._transaction() as db:
                db.execute(
                    "CREATE TABLE IF NOT EXISTS campaign (id INTEGER PRIMARY KEY CHECK(id=1), total TEXT NOT NULL, max_runs INTEGER NOT NULL)"
                )
                db.execute(
                    "CREATE TABLE IF NOT EXISTS runs (run_id INTEGER PRIMARY KEY AUTOINCREMENT, status TEXT NOT NULL, allocated TEXT NOT NULL, spent TEXT NOT NULL, released TEXT NOT NULL, evidence TEXT)"
                )
                row = db.execute("SELECT total, max_runs FROM campaign WHERE id=1").fetchone()
                if row is None:
                    db.execute("INSERT INTO campaign VALUES (1, ?, ?)", (str(total_flops), max_runs))
                elif int(row["total"]) != total_flops or row["max_runs"] != max_runs:
                    raise ValueError("campaign limits do not match existing ledger")
            if self._is_file_db and self._db_file_path is not None:
                self._tighten_file_permissions(self._db_file_path)
        except BaseException:
            self._db.close()
            raise

    @staticmethod
    def _tighten_file_permissions(db_str: str) -> None:
        for suffix in ("", "-wal", "-shm"):
            target = db_str + suffix
            if os.path.exists(target) and not os.path.islink(target):
                try:
                    os.chmod(target, 0o600)
                except OSError:
                    pass

    @contextmanager
    def _transaction(self, *, write: bool = True):
        with self._lock:
            self._db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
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

    @staticmethod
    def _budget(db):
        campaign = db.execute("SELECT * FROM campaign WHERE id=1").fetchone()
        rows = db.execute("SELECT * FROM runs").fetchall()
        reserved = sum(int(r["allocated"]) for r in rows if r["status"] == "reserved")
        spent = sum(int(r["spent"]) for r in rows)
        released = sum(int(r["released"]) for r in rows)
        used = sum(r["status"] != "rejected" for r in rows)
        return {
            "total_flops": int(campaign["total"]),
            "reserved_flops": reserved,
            "spent_flops": spent,
            "released_flops": released,
            "available_flops": int(campaign["total"]) - reserved - spent,
            "max_runs": campaign["max_runs"],
            "used_runs": used,
            "remaining_runs": campaign["max_runs"] - used,
        }

    @staticmethod
    def _record(row):
        result = dict(row)
        for field in ("allocated", "spent", "released"):
            result[field + "_flops"] = int(result.pop(field))
        result["evidence"] = json.loads(result["evidence"]) if result["evidence"] else None
        return result

    def reserve(self, flops):
        flops = _amount(flops)
        if not flops:
            raise ValueError("reservation must be positive")
        with self._transaction() as db:
            budget = self._budget(db)
            status = "reserved" if flops <= budget["available_flops"] and budget["remaining_runs"] > 0 else "rejected"
            if status == "rejected":
                rejected_count = db.execute("SELECT COUNT(*) FROM runs WHERE status='rejected'").fetchone()[0]
                if rejected_count >= self._max_rejected_rows:
                    return {
                        "run_id": None,
                        "status": "rejected",
                        "allocated_flops": 0,
                        "spent_flops": 0,
                        "released_flops": 0,
                        "evidence": None,
                    }
            cursor = db.execute(
                "INSERT INTO runs(status, allocated, spent, released) VALUES (?, ?, '0', '0')",
                (status, str(flops if status == "reserved" else 0)),
            )
            return self._record(db.execute("SELECT * FROM runs WHERE run_id=?", (cursor.lastrowid,)).fetchone())

    def settle(self, run_id, spent_flops=None, status="completed", evidence=None):
        if status not in ("completed", "failed", "rejected"):
            raise ValueError("invalid terminal status")
        encoded = (
            json.dumps(evidence, sort_keys=True, separators=(",", ":"), allow_nan=False)
            if evidence is not None
            else None
        )
        with self._transaction() as db:
            row = db.execute("SELECT * FROM runs WHERE run_id=?", (run_id,)).fetchone()
            if row is None:
                raise KeyError("unknown run")
            spent = int(row["allocated"]) if spent_flops is None else _amount(spent_flops)
            if spent > int(row["allocated"]) or (status == "rejected" and spent):
                raise ValueError("settlement exceeds reservation or charges rejected work")
            if row["status"] != "reserved":
                if row["status"] == status and int(row["spent"]) == spent and row["evidence"] == encoded:
                    return self._record(row)
                raise ValueError("run already settled")
            db.execute(
                "UPDATE runs SET status=?, spent=?, released=?, evidence=? WHERE run_id=?",
                (status, str(spent), str(int(row["allocated"]) - spent), encoded, run_id),
            )
            return self._record(db.execute("SELECT * FROM runs WHERE run_id=?", (run_id,)).fetchone())

    def get_budget(self):
        with self._transaction(write=False) as db:
            return self._budget(db)

    def get_run(self, run_id):
        with self._transaction(write=False) as db:
            row = db.execute("SELECT * FROM runs WHERE run_id=?", (run_id,)).fetchone()
            if row is None:
                raise KeyError("unknown run")
            return self._record(row)

    def close(self):
        with self._lock:
            self._db.close()
