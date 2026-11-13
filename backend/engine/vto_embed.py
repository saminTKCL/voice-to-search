"""Read-only Postgres pgvector ANN for VTO FashionSigLIP embeddings (pooled)."""

from __future__ import annotations

import logging
import queue
import threading
from contextlib import contextmanager
from typing import Any, Iterator, Optional, Sequence

import numpy as np

from backend import config

logger = logging.getLogger(__name__)

# SELECT-only — never mutate image_embedding
_POOL_MAX_SIZE = 16
_POOL_SEMAPHORE = threading.BoundedSemaphore(_POOL_MAX_SIZE)
_IDLE_CONNS: queue.LifoQueue = queue.LifoQueue(maxsize=_POOL_MAX_SIZE)


def _raw_connect():
    import psycopg
    from psycopg.rows import dict_row

    url = (config.EMBED_DATABASE_URL or "").strip()
    if not url:
        raise RuntimeError("EMBED_DATABASE_URL is not set")
    # Ensure sslmode for servers that do not support SSL
    if "sslmode=" not in url:
        sep = "&" if "?" in url else "?"
        url = f"{url}{sep}sslmode={config.EMBED_SSLMODE or 'disable'}"
    return psycopg.connect(url, row_factory=dict_row, connect_timeout=15, autocommit=True)


def _is_conn_alive(conn: Any) -> bool:
    try:
        return conn is not None and not getattr(conn, "closed", True) and not getattr(conn, "broken", False)
    except Exception:  # noqa: BLE001
        return False


@contextmanager
def _connect() -> Iterator[Any]:
    """Borrow a pooled read-only Postgres connection (bounded concurrency, auto-reconnect)."""
    _POOL_SEMAPHORE.acquire()
    conn = None
    discard = False
    try:
        while True:
            try:
                candidate = _IDLE_CONNS.get_nowait()
            except queue.Empty:
                break
            if _is_conn_alive(candidate):
                conn = candidate
                break
            try:
                candidate.close()
            except Exception:  # noqa: BLE001
                pass

        if conn is None:
            conn = _raw_connect()

        yield conn
    except Exception:
        discard = True
        raise
    finally:
        if conn is not None:
            if not discard and _is_conn_alive(conn):
                try:
                    _IDLE_CONNS.put_nowait(conn)
                except queue.Full:
                    try:
                        conn.close()
                    except Exception:  # noqa: BLE001
                        pass
            else:
                try:
                    conn.close()
                except Exception:  # noqa: BLE001
                    pass
        _POOL_SEMAPHORE.release()


def ping_embed_db() -> dict[str, Any]:
    """Lightweight read-only health check."""
    with _connect() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT COUNT(*)::bigint AS images,
                       COUNT(DISTINCT product_id)::bigint AS products
                FROM image_embedding
                WHERE model_id = %s
                """,
                (config.EMBED_MODEL_ID,),
            )
            row = cur.fetchone() or {}
            return {
                "ok": True,
                "model_id": config.EMBED_MODEL_ID,
                "images": int(row.get("images") or 0),
                "products": int(row.get("products") or 0),
            }


def _vector_literal(vec: np.ndarray) -> str:
    flat = np.asarray(vec, dtype=np.float32).reshape(-1)
    if flat.size != 768:
        raise ValueError(f"expected 768-d query vector, got {flat.size}")
    # pgvector accepts '[f,f,...]' text input
    return "[" + ",".join(f"{float(x):.8f}" for x in flat.tolist()) + "]"


def ann_search(
    query_vec: np.ndarray,
    *,
    category_ids: Optional[Sequence[str]] = None,
    limit: int = 40,
) -> list[dict[str, Any]]:
    """
    Nearest neighbors in image_embedding for EMBED_MODEL_ID.
    Returns product_image_id, product_id, category_id, source_url, similarity.
    """
    limit = max(1, min(int(limit), 200))
    lit = _vector_literal(query_vec)
    cats = [str(c).strip() for c in (category_ids or []) if c]

    def _run_query(conn: Any) -> list[dict[str, Any]]:
        with conn.cursor() as cur:
            if cats:
                cur.execute(
                    """
                    SELECT
                      product_image_id,
                      product_id,
                      category_id,
                      source_url,
                      1 - (embedding <=> %s::vector) AS similarity
                    FROM image_embedding
                    WHERE model_id = %s
                      AND category_id = ANY(%s::uuid[])
                    ORDER BY embedding <=> %s::vector
                    LIMIT %s
                    """,
                    (lit, config.EMBED_MODEL_ID, cats, lit, limit),
                )
            else:
                cur.execute(
                    """
                    SELECT
                      product_image_id,
                      product_id,
                      category_id,
                      source_url,
                      1 - (embedding <=> %s::vector) AS similarity
                    FROM image_embedding
                    WHERE model_id = %s
                    ORDER BY embedding <=> %s::vector
                    LIMIT %s
                    """,
                    (lit, config.EMBED_MODEL_ID, lit, limit),
                )
            return cur.fetchall() or []

    # Retry once if a pooled idle connection was closed by the server
    try:
        with _connect() as conn:
            rows = _run_query(conn)
    except Exception:  # noqa: BLE001
        with _connect() as conn:
            rows = _run_query(conn)

    out: list[dict[str, Any]] = []
    for r in rows:
        out.append(
            {
                "product_image_id": str(r["product_image_id"]),
                "product_id": str(r["product_id"]),
                "category_id": str(r["category_id"]) if r.get("category_id") else None,
                "source_url": (r.get("source_url") or None),
                "similarity": float(r["similarity"]) if r.get("similarity") is not None else 0.0,
            }
        )
    return out
