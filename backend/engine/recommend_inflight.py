"""Cross-worker admission control for recommend requests (shared SQLite leases).

Does not touch Postgres pgvector or SQL Server VTO — local host capacity only.
"""

from __future__ import annotations

import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Optional

from backend import config

_INIT_LOCK = threading.Lock()
_INITIALIZED_PATHS: set[str] = set()


def _db_path() -> Path:
    path = config.RECOMMEND_INFLIGHT_DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(
        str(_db_path()),
        timeout=5.0,
        isolation_level=None,  # manual transactions
        check_same_thread=False,
    )
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA busy_timeout=5000")
    return conn


def _ensure_schema(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS leases (
            lease_id TEXT PRIMARY KEY,
            created_at REAL NOT NULL
        )
        """
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_leases_created_at ON leases(created_at)"
    )


def _init_once() -> None:
    key = str(_db_path().resolve())
    if key in _INITIALIZED_PATHS:
        return
    with _INIT_LOCK:
        if key in _INITIALIZED_PATHS:
            return
        conn = _connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            _ensure_schema(conn)
            conn.execute("COMMIT")
        finally:
            conn.close()
        _INITIALIZED_PATHS.add(key)


def _purge_expired(conn: sqlite3.Connection, now: float) -> None:
    ttl = float(config.RECOMMEND_INFLIGHT_LEASE_TTL_SECONDS)
    cutoff = now - ttl
    conn.execute("DELETE FROM leases WHERE created_at < ?", (cutoff,))


def try_acquire() -> Optional[str]:
    """Try to take one in-flight slot. Returns lease_id or None if at capacity."""
    _init_once()
    max_n = max(1, int(config.MAX_IN_FLIGHT_RECOMMEND))
    lease_id = str(uuid.uuid4())
    now = time.time()
    conn = _connect()
    try:
        conn.execute("BEGIN IMMEDIATE")
        _ensure_schema(conn)
        _purge_expired(conn, now)
        row = conn.execute("SELECT COUNT(*) FROM leases").fetchone()
        count = int(row[0]) if row else 0
        if count >= max_n:
            conn.execute("COMMIT")
            return None
        conn.execute(
            "INSERT INTO leases(lease_id, created_at) VALUES (?, ?)",
            (lease_id, now),
        )
        conn.execute("COMMIT")
        return lease_id
    except Exception:
        try:
            conn.execute("ROLLBACK")
        except Exception:  # noqa: BLE001
            pass
        raise
    finally:
        conn.close()


def release(lease_id: Optional[str]) -> None:
    if not lease_id:
        return
    _init_once()
    conn = _connect()
    try:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute("DELETE FROM leases WHERE lease_id = ?", (lease_id,))
        conn.execute("COMMIT")
    except Exception:
        try:
            conn.execute("ROLLBACK")
        except Exception:  # noqa: BLE001
            pass
        raise
    finally:
        conn.close()


@contextmanager
def recommend_slot() -> Iterator[Optional[str]]:
    """Context manager: yields lease_id, or None if capacity full (caller should 429)."""
    lease_id = try_acquire()
    try:
        yield lease_id
    finally:
        if lease_id:
            release(lease_id)


def inflight_count() -> int:
    """Current non-expired lease count (for tests / diagnostics)."""
    _init_once()
    now = time.time()
    conn = _connect()
    try:
        conn.execute("BEGIN IMMEDIATE")
        _purge_expired(conn, now)
        row = conn.execute("SELECT COUNT(*) FROM leases").fetchone()
        conn.execute("COMMIT")
        return int(row[0]) if row else 0
    finally:
        conn.close()
