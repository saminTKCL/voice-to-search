"""Read-only SQL Server VTO_Pro product hydrate (SELECT only, pooled)."""

from __future__ import annotations

import logging
import queue
import threading
from contextlib import contextmanager
from typing import Any, Iterator, Optional, Sequence

from backend import config
from backend.engine.catalog import Product, age_signal, is_accessory, parse_price
from backend.engine.category_validation import resolve_age_from_audience

logger = logging.getLogger(__name__)

_POOL_MAX_SIZE = 16
_POOL_SEMAPHORE = threading.BoundedSemaphore(_POOL_MAX_SIZE)
_IDLE_CONNS: queue.LifoQueue = queue.LifoQueue(maxsize=_POOL_MAX_SIZE)


def _connect():
    import pymssql

    server = (config.VTO_MSSQL_SERVER or "").strip()
    user = (config.VTO_MSSQL_USER or "").strip()
    if not server or not user:
        raise RuntimeError("VTO_MSSQL_SERVER / VTO_MSSQL_USER not set")
    return pymssql.connect(
        server=server,
        user=user,
        password=config.VTO_MSSQL_PASSWORD or "",
        database=config.VTO_MSSQL_DATABASE or "VTO_Pro",
        login_timeout=20,
        timeout=30,
        autocommit=True,
        tds_version="7.4",
    )


@contextmanager
def _pooled_conn() -> Iterator[Any]:
    """Borrow a pooled read-only MSSQL connection (bounded concurrency, auto-reconnect)."""
    _POOL_SEMAPHORE.acquire()
    conn = None
    discard = False
    try:
        try:
            conn = _IDLE_CONNS.get_nowait()
        except queue.Empty:
            conn = None

        if conn is None:
            conn = _connect()

        yield conn
    except Exception:
        discard = True
        raise
    finally:
        if conn is not None:
            if not discard:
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


def _execute_fetchall(sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
    """Run a read-only query against the MSSQL pool, retrying once on stale socket."""
    for attempt in range(2):
        try:
            with _pooled_conn() as conn:
                cur = conn.cursor(as_dict=True)
                if params:
                    cur.execute(sql, params)
                else:
                    cur.execute(sql)
                return cur.fetchall() or []
        except Exception:  # noqa: BLE001
            if attempt == 1:
                raise
    return []


def _image_url(object_key: Optional[str], source_url: Optional[str] = None) -> str:
    raw = (object_key or source_url or "").strip()
    if not raw:
        return ""
    if raw.startswith("http://") or raw.startswith("https://"):
        return raw
    base = (config.VTO_IMAGE_BASE_URL or "").rstrip("/")
    if base:
        return f"{base}/{raw.lstrip('/')}"
    return raw


def list_categories() -> list[dict[str, str]]:
    """Active VTO categories: [{id, name}, ...] sorted by name."""
    rows = _execute_fetchall(
        """
        SELECT CategoryId, Name
        FROM vto.Categories
        WHERE IsActive = 1 AND Name IS NOT NULL AND LTRIM(RTRIM(Name)) <> ''
        ORDER BY Name
        """
    )
    return [{"id": str(r["CategoryId"]), "name": str(r["Name"]).strip()} for r in rows]


def count_products_by_category_names(names: Sequence[str]) -> int:
    """Count active products whose category Name is in `names` (case-insensitive)."""
    cleaned = [str(n).strip() for n in names if n and str(n).strip()]
    if not cleaned:
        return 0
    placeholders = ",".join(["%s"] * len(cleaned))
    rows = _execute_fetchall(
        f"""
        SELECT COUNT(*) AS c
        FROM vto.Products AS p
        INNER JOIN vto.Categories AS c ON c.CategoryId = p.CategoryId
        WHERE p.IsActive = 1
          AND c.IsActive = 1
          AND LOWER(c.Name) IN ({placeholders})
        """,
        tuple(n.lower() for n in cleaned),
    )
    row = rows[0] if rows else {}
    return int(row.get("c") or 0)


def hydrate_products(
    product_ids: Sequence[str],
    *,
    image_by_product: Optional[dict[str, str]] = None,
) -> list[Product]:
    """
    Load Products (+ category name, brand name, primary image) for UUID product ids.
    Preserves input order when possible.
    """
    ids = [str(x).strip() for x in product_ids if x and str(x).strip()]
    if not ids:
        return []
    # Dedupe while keeping order
    seen: set[str] = set()
    ordered: list[str] = []
    for i in ids:
        key = i.lower()
        if key in seen:
            continue
        seen.add(key)
        ordered.append(i)

    placeholders = ",".join(["%s"] * len(ordered))
    rows = _execute_fetchall(
        f"""
        SELECT
          p.ProductId,
          p.Name,
          p.Price,
          p.ProductUrl,
          p.Sku,
          p.CategoryId,
          c.Name AS CategoryName,
          b.Name AS BrandName,
          (
            SELECT TOP 1 i.ObjectKey
            FROM vto.ProductImages AS i
            WHERE i.ProductId = p.ProductId AND i.IsActive = 1
            ORDER BY CASE WHEN i.IsEmbed = 1 THEN 0 ELSE 1 END, i.SortOrder, i.CreatedAt
          ) AS ImageObjectKey
        FROM vto.Products AS p
        LEFT JOIN vto.Categories AS c ON c.CategoryId = p.CategoryId
        LEFT JOIN vto.Brands AS b ON b.BrandId = p.BrandId
        WHERE p.IsActive = 1
          AND p.ProductId IN ({placeholders})
        """,
        tuple(ordered),
    )

    by_id: dict[str, Product] = {}
    image_hint = image_by_product or {}
    for r in rows:
        pid = str(r["ProductId"])
        title = str(r.get("Name") or "").strip()
        category = str(r.get("CategoryName") or "").strip()
        brand = str(r.get("BrandName") or "").strip()
        price_raw = r.get("Price")
        price_s = "" if price_raw is None else str(price_raw)
        img = _image_url(r.get("ImageObjectKey"), image_hint.get(pid))
        if not img and image_hint.get(pid):
            img = _image_url(None, image_hint.get(pid))
        age = resolve_age_from_audience(
            audience=None,
            title=title,
            category=category,
            title_age_signal=age_signal,
        )
        product = Product(
            product_id=pid,
            title=title,
            brand_name=brand,
            category=category,
            price_raw=price_s,
            price=parse_price(price_raw),
            currency="BDT",
            image_urls=[img] if img else [],
            url=str(r.get("ProductUrl") or "").strip(),
            age=age,
            accessory=is_accessory(title, category),
            audience="",
            gender="",
            source_product_type=category,
            category_validated=bool(category),
        )
        by_id[pid.lower()] = product

    out: list[Product] = []
    for pid in ordered:
        p = by_id.get(pid.lower())
        if p is not None:
            out.append(p)
    return out


def ping_vto_db() -> dict[str, Any]:
    rows = _execute_fetchall("SELECT COUNT(*) AS c FROM vto.Products WHERE IsActive = 1")
    row = rows[0] if rows else {}
    return {"ok": True, "active_products": int(row.get("c") or 0)}
