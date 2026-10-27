from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Optional

from backend import config

_LOCK = threading.Lock()
_INITIALIZED = False


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _connect() -> sqlite3.Connection:
    path = Path(config.FEEDBACK_DB_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=30.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=5000")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


@contextmanager
def db() -> Iterator[sqlite3.Connection]:
    conn = _connect()
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    global _INITIALIZED
    with _LOCK:
        if _INITIALIZED:
            return
        with db() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS recommendation_events (
                    recommendation_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    state_version INTEGER NOT NULL,
                    action TEXT,
                    recommendation_mode TEXT,
                    state_snapshot TEXT,
                    visual_search_description TEXT,
                    failure_stage TEXT,
                    model_versions TEXT,
                    catalog_version TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS candidate_exposures (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    recommendation_id TEXT NOT NULL,
                    product_id TEXT NOT NULL,
                    outfit_id TEXT,
                    item_id TEXT,
                    role TEXT,
                    display_rank INTEGER,
                    retrieval_score REAL,
                    product_judge_fit TEXT,
                    outfit_judge_fit TEXT,
                    considered INTEGER NOT NULL DEFAULT 0,
                    selected INTEGER NOT NULL DEFAULT 0,
                    returned INTEGER NOT NULL DEFAULT 0,
                    displayed INTEGER NOT NULL DEFAULT 0,
                    interacted INTEGER NOT NULL DEFAULT 0,
                    UNIQUE(recommendation_id, product_id),
                    FOREIGN KEY(recommendation_id) REFERENCES recommendation_events(recommendation_id)
                );

                CREATE TABLE IF NOT EXISTS product_feedback (
                    feedback_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    recommendation_id TEXT NOT NULL,
                    product_id TEXT NOT NULL,
                    item_id TEXT,
                    outfit_id TEXT,
                    signal_type TEXT,
                    rating INTEGER,
                    reasons TEXT,
                    comment TEXT,
                    state_version INTEGER,
                    applied INTEGER NOT NULL DEFAULT 0,
                    apply_reason TEXT,
                    idempotency_key TEXT,
                    created_at TEXT NOT NULL,
                    UNIQUE(session_id, idempotency_key)
                );

                CREATE TABLE IF NOT EXISTS outfit_feedback (
                    feedback_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    recommendation_id TEXT NOT NULL,
                    outfit_id TEXT NOT NULL,
                    signal_type TEXT,
                    rating INTEGER,
                    reasons TEXT,
                    comment TEXT,
                    state_version INTEGER,
                    applied INTEGER NOT NULL DEFAULT 0,
                    apply_reason TEXT,
                    idempotency_key TEXT,
                    created_at TEXT NOT NULL,
                    UNIQUE(session_id, idempotency_key)
                );

                CREATE TABLE IF NOT EXISTS preference_feedback (
                    feedback_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    recommendation_id TEXT NOT NULL,
                    preferred_product_id TEXT NOT NULL,
                    less_preferred_product_id TEXT NOT NULL,
                    state_version INTEGER,
                    applied INTEGER NOT NULL DEFAULT 0,
                    apply_reason TEXT,
                    idempotency_key TEXT,
                    created_at TEXT NOT NULL,
                    UNIQUE(session_id, idempotency_key)
                );

                CREATE TABLE IF NOT EXISTS model_evaluations (
                    evaluation_id TEXT PRIMARY KEY,
                    name TEXT,
                    metrics TEXT,
                    notes TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_rec_session
                    ON recommendation_events(session_id);
                CREATE INDEX IF NOT EXISTS idx_exp_rec
                    ON candidate_exposures(recommendation_id);
                """
            )
        _INITIALIZED = True


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def insert_recommendation_event(
    *,
    recommendation_id: str,
    session_id: str,
    state_version: int,
    action: Optional[str],
    recommendation_mode: Optional[str],
    state_snapshot: dict[str, Any],
    visual_search_description: Optional[str],
    failure_stage: Optional[str],
    model_versions: dict[str, Any],
    catalog_version: str,
) -> None:
    init_db()
    with db() as conn:
        conn.execute(
            """
            INSERT INTO recommendation_events (
                recommendation_id, session_id, state_version, action, recommendation_mode,
                state_snapshot, visual_search_description, failure_stage,
                model_versions, catalog_version, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                recommendation_id,
                session_id,
                state_version,
                action,
                recommendation_mode,
                json.dumps(state_snapshot, ensure_ascii=False, default=str),
                visual_search_description,
                failure_stage,
                json.dumps(model_versions),
                catalog_version,
                _utc_now(),
            ),
        )


def upsert_exposure(
    *,
    recommendation_id: str,
    product_id: str,
    outfit_id: Optional[str] = None,
    item_id: Optional[str] = None,
    role: Optional[str] = None,
    display_rank: Optional[int] = None,
    retrieval_score: Optional[float] = None,
    product_judge_fit: Optional[str] = None,
    outfit_judge_fit: Optional[str] = None,
    considered: bool = False,
    selected: bool = False,
    returned: bool = False,
    displayed: bool = False,
    interacted: bool = False,
) -> None:
    init_db()
    with db() as conn:
        conn.execute(
            """
            INSERT INTO candidate_exposures (
                recommendation_id, product_id, outfit_id, item_id, role, display_rank,
                retrieval_score, product_judge_fit, outfit_judge_fit,
                considered, selected, returned, displayed, interacted
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(recommendation_id, product_id) DO UPDATE SET
                outfit_id=COALESCE(excluded.outfit_id, candidate_exposures.outfit_id),
                item_id=COALESCE(excluded.item_id, candidate_exposures.item_id),
                role=COALESCE(excluded.role, candidate_exposures.role),
                display_rank=COALESCE(excluded.display_rank, candidate_exposures.display_rank),
                retrieval_score=COALESCE(excluded.retrieval_score, candidate_exposures.retrieval_score),
                product_judge_fit=COALESCE(excluded.product_judge_fit, candidate_exposures.product_judge_fit),
                outfit_judge_fit=COALESCE(excluded.outfit_judge_fit, candidate_exposures.outfit_judge_fit),
                considered=MAX(candidate_exposures.considered, excluded.considered),
                selected=MAX(candidate_exposures.selected, excluded.selected),
                returned=MAX(candidate_exposures.returned, excluded.returned),
                displayed=MAX(candidate_exposures.displayed, excluded.displayed),
                interacted=MAX(candidate_exposures.interacted, excluded.interacted)
            """,
            (
                recommendation_id,
                product_id,
                outfit_id,
                item_id,
                role,
                display_rank,
                retrieval_score,
                product_judge_fit,
                outfit_judge_fit,
                int(considered),
                int(selected),
                int(returned),
                int(displayed),
                int(interacted),
            ),
        )


def get_recommendation_event(recommendation_id: str) -> Optional[dict[str, Any]]:
    init_db()
    with db() as conn:
        row = conn.execute(
            "SELECT * FROM recommendation_events WHERE recommendation_id=?",
            (recommendation_id,),
        ).fetchone()
        return dict(row) if row else None


def list_returned_product_ids(recommendation_id: str) -> set[str]:
    init_db()
    with db() as conn:
        rows = conn.execute(
            "SELECT product_id FROM candidate_exposures WHERE recommendation_id=? AND returned=1",
            (recommendation_id,),
        ).fetchall()
        return {r["product_id"] for r in rows}


def list_displayed_product_ids(recommendation_id: str) -> set[str]:
    init_db()
    with db() as conn:
        rows = conn.execute(
            "SELECT product_id FROM candidate_exposures WHERE recommendation_id=? AND displayed=1",
            (recommendation_id,),
        ).fetchall()
        return {r["product_id"] for r in rows}


def list_returned_outfit_ids(recommendation_id: str) -> set[str]:
    init_db()
    with db() as conn:
        rows = conn.execute(
            """
            SELECT DISTINCT outfit_id FROM candidate_exposures
            WHERE recommendation_id=? AND returned=1 AND outfit_id IS NOT NULL
            """,
            (recommendation_id,),
        ).fetchall()
        return {r["outfit_id"] for r in rows if r["outfit_id"]}


def mark_displayed(recommendation_id: str, product_ids: list[str]) -> int:
    init_db()
    if not product_ids:
        return 0
    with db() as conn:
        updated = 0
        for pid in product_ids:
            cur = conn.execute(
                """
                UPDATE candidate_exposures
                SET displayed=1
                WHERE recommendation_id=? AND product_id=? AND returned=1
                """,
                (recommendation_id, pid),
            )
            updated += cur.rowcount
        return updated


def mark_interacted(recommendation_id: str, product_ids: list[str]) -> None:
    init_db()
    with db() as conn:
        for pid in product_ids:
            conn.execute(
                """
                UPDATE candidate_exposures
                SET interacted=1
                WHERE recommendation_id=? AND product_id=?
                """,
                (recommendation_id, pid),
            )


def get_existing_by_idempotency(
    session_id: str, idempotency_key: Optional[str]
) -> Optional[dict[str, Any]]:
    if not idempotency_key:
        return None
    init_db()
    with db() as conn:
        for table in ("product_feedback", "outfit_feedback", "preference_feedback"):
            row = conn.execute(
                f"SELECT * FROM {table} WHERE session_id=? AND idempotency_key=?",
                (session_id, idempotency_key),
            ).fetchone()
            if row:
                d = dict(row)
                d["_table"] = table
                return d
    return None


def insert_product_feedback(row: dict[str, Any]) -> str:
    init_db()
    fid = row.get("feedback_id") or new_id("fb")
    with db() as conn:
        conn.execute(
            """
            INSERT INTO product_feedback (
                feedback_id, session_id, recommendation_id, product_id, item_id, outfit_id,
                signal_type, rating, reasons, comment, state_version, applied, apply_reason,
                idempotency_key, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                fid,
                row["session_id"],
                row["recommendation_id"],
                row["product_id"],
                row.get("item_id"),
                row.get("outfit_id"),
                row.get("signal_type"),
                row.get("rating"),
                json.dumps(row.get("reasons") or []),
                row.get("comment"),
                row.get("state_version"),
                int(row.get("applied") or 0),
                row.get("apply_reason"),
                row.get("idempotency_key"),
                _utc_now(),
            ),
        )
    return fid


def insert_outfit_feedback(row: dict[str, Any]) -> str:
    init_db()
    fid = row.get("feedback_id") or new_id("fb")
    with db() as conn:
        conn.execute(
            """
            INSERT INTO outfit_feedback (
                feedback_id, session_id, recommendation_id, outfit_id,
                signal_type, rating, reasons, comment, state_version, applied, apply_reason,
                idempotency_key, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                fid,
                row["session_id"],
                row["recommendation_id"],
                row["outfit_id"],
                row.get("signal_type"),
                row.get("rating"),
                json.dumps(row.get("reasons") or []),
                row.get("comment"),
                row.get("state_version"),
                int(row.get("applied") or 0),
                row.get("apply_reason"),
                row.get("idempotency_key"),
                _utc_now(),
            ),
        )
    return fid


def insert_preference_feedback(row: dict[str, Any]) -> str:
    init_db()
    fid = row.get("feedback_id") or new_id("fb")
    with db() as conn:
        conn.execute(
            """
            INSERT INTO preference_feedback (
                feedback_id, session_id, recommendation_id,
                preferred_product_id, less_preferred_product_id,
                state_version, applied, apply_reason, idempotency_key, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                fid,
                row["session_id"],
                row["recommendation_id"],
                row["preferred_product_id"],
                row["less_preferred_product_id"],
                row.get("state_version"),
                int(row.get("applied") or 0),
                row.get("apply_reason"),
                row.get("idempotency_key"),
                _utc_now(),
            ),
        )
    return fid


def update_feedback_applied(table: str, feedback_id: str, applied: bool, reason: str) -> None:
    init_db()
    if table not in {"product_feedback", "outfit_feedback", "preference_feedback"}:
        raise ValueError("bad table")
    with db() as conn:
        conn.execute(
            f"UPDATE {table} SET applied=?, apply_reason=? WHERE feedback_id=?",
            (int(applied), reason, feedback_id),
        )


def summary_aggregates() -> dict[str, Any]:
    init_db()
    with db() as conn:
        n_events = conn.execute("SELECT COUNT(*) AS c FROM recommendation_events").fetchone()["c"]
        n_product = conn.execute("SELECT COUNT(*) AS c FROM product_feedback").fetchone()["c"]
        n_outfit = conn.execute("SELECT COUNT(*) AS c FROM outfit_feedback").fetchone()["c"]
        n_pref = conn.execute("SELECT COUNT(*) AS c FROM preference_feedback").fetchone()["c"]
        by_rating = [
            dict(r)
            for r in conn.execute(
                """
                SELECT rating, COUNT(*) AS count FROM product_feedback
                WHERE rating IS NOT NULL GROUP BY rating
                """
            ).fetchall()
        ]
        displayed = conn.execute(
            "SELECT COUNT(*) AS c FROM candidate_exposures WHERE displayed=1"
        ).fetchone()["c"]
        returned = conn.execute(
            "SELECT COUNT(*) AS c FROM candidate_exposures WHERE returned=1"
        ).fetchone()["c"]
        positive = conn.execute(
            "SELECT COUNT(*) AS c FROM product_feedback WHERE rating IS NOT NULL AND rating >= 4"
        ).fetchone()["c"]
        thumbs_up = conn.execute(
            "SELECT COUNT(*) AS c FROM product_feedback WHERE signal_type='thumbs' AND rating=5"
        ).fetchone()["c"]
    return {
        "recommendation_events": n_events,
        "product_feedback": n_product,
        "outfit_feedback": n_outfit,
        "preference_feedback": n_pref,
        "product_ratings_by_value": by_rating,
        "exposures_returned": returned,
        "exposures_displayed": displayed,
        "product_positive_count": positive + thumbs_up,
    }


def export_rows() -> list[dict[str, Any]]:
    """Join events + exposures + feedback for eval export (displayed preferred)."""
    init_db()
    out: list[dict[str, Any]] = []
    with db() as conn:
        events = {
            r["recommendation_id"]: dict(r)
            for r in conn.execute("SELECT * FROM recommendation_events").fetchall()
        }
        exposures = conn.execute("SELECT * FROM candidate_exposures").fetchall()
        product_fb = conn.execute("SELECT * FROM product_feedback").fetchall()
        outfit_fb = conn.execute("SELECT * FROM outfit_feedback").fetchall()
        pref_fb = conn.execute("SELECT * FROM preference_feedback").fetchall()

        fb_by_prod: dict[tuple[str, str], list] = {}
        for r in product_fb:
            fb_by_prod.setdefault((r["recommendation_id"], r["product_id"]), []).append(dict(r))

        for exp in exposures:
            ev = events.get(exp["recommendation_id"], {})
            snapshot = {}
            try:
                snapshot = json.loads(ev.get("state_snapshot") or "{}")
            except Exception:
                pass
            models = {}
            try:
                models = json.loads(ev.get("model_versions") or "{}")
            except Exception:
                pass
            fbs = fb_by_prod.get((exp["recommendation_id"], exp["product_id"]), [])
            human_rating = fbs[0]["rating"] if fbs else None
            reasons = json.loads(fbs[0]["reasons"]) if fbs and fbs[0]["reasons"] else []
            comment = fbs[0]["comment"] if fbs else None
            label_source = fbs[0]["signal_type"] if fbs else None
            out.append(
                {
                    "recommendation_id": exp["recommendation_id"],
                    "query_context": {
                        "occasion": snapshot.get("occasion"),
                        "audience": snapshot.get("audience"),
                        "garment": snapshot.get("garment"),
                        "style": snapshot.get("style"),
                        "color": snapshot.get("color"),
                        "recommendation_mode": ev.get("recommendation_mode"),
                        "visual_search_description": ev.get("visual_search_description"),
                    },
                    "product_id": exp["product_id"],
                    "outfit_id": exp["outfit_id"],
                    "item_id": exp["item_id"],
                    "candidate_stage": {
                        "considered": bool(exp["considered"]),
                        "selected": bool(exp["selected"]),
                        "returned": bool(exp["returned"]),
                        "displayed": bool(exp["displayed"]),
                        "interacted": bool(exp["interacted"]),
                    },
                    "display_rank": exp["display_rank"],
                    "retrieval_score": exp["retrieval_score"],
                    "product_judge_fit": exp["product_judge_fit"],
                    "outfit_judge_fit": exp["outfit_judge_fit"],
                    "human_rating": human_rating,
                    "reasons": reasons,
                    "comment": comment,
                    "model_versions": models,
                    "catalog_version": ev.get("catalog_version"),
                    "feedback_timestamp": fbs[0]["created_at"] if fbs else None,
                    "label_source": label_source,
                    "derived_training_label": None,
                }
            )

        for r in outfit_fb:
            ev = events.get(r["recommendation_id"], {})
            out.append(
                {
                    "recommendation_id": r["recommendation_id"],
                    "query_context": {},
                    "product_id": None,
                    "outfit_id": r["outfit_id"],
                    "item_id": None,
                    "candidate_stage": {"scope": "outfit"},
                    "human_rating": r["rating"],
                    "reasons": json.loads(r["reasons"] or "[]"),
                    "comment": r["comment"],
                    "model_versions": json.loads(ev.get("model_versions") or "{}"),
                    "catalog_version": ev.get("catalog_version"),
                    "feedback_timestamp": r["created_at"],
                    "label_source": r["signal_type"],
                    "derived_training_label": None,
                }
            )

        for r in pref_fb:
            out.append(
                {
                    "recommendation_id": r["recommendation_id"],
                    "preferred_product_id": r["preferred_product_id"],
                    "less_preferred_product_id": r["less_preferred_product_id"],
                    "label_source": "preference",
                    "derived_training_label": None,
                    "feedback_timestamp": r["created_at"],
                    "candidate_stage": {"pairwise": True},
                }
            )
    return out
