from __future__ import annotations

from typing import Optional

import numpy as np

from backend.engine.catalog import CatalogIndex, Product
from backend.engine.eligibility import Constraints, is_eligible

try:
    import faiss
except ImportError:  # pragma: no cover - optional until deps installed
    faiss = None  # type: ignore


def _intersect_sorted(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if a.size == 0 or b.size == 0:
        return np.zeros(0, dtype=np.int32)
    return np.intersect1d(a, b, assume_unique=False).astype(np.int32, copy=False)


def _union_sorted(arrays: list[np.ndarray]) -> np.ndarray:
    if not arrays:
        return np.zeros(0, dtype=np.int32)
    out = arrays[0]
    for arr in arrays[1:]:
        out = np.union1d(out, arr)
    return out.astype(np.int32, copy=False)


def _age_row_key(constraints: Constraints) -> Optional[str]:
    audience = (constraints.audience or "").lower()
    if audience in {"kids", "child", "children"}:
        return "child"
    if audience in {"menswear", "womenswear", "adult", "men", "women", "mens", "womens"}:
        return "non_child"
    return None


def seed_rows(catalog: CatalogIndex, constraints: Constraints) -> np.ndarray:
    """Category ∪ (+ optional age ∩) row seeds before soft filters."""
    if catalog.embeddings is None:
        return np.zeros(0, dtype=np.int32)

    if constraints.garment_filter_active:
        allowed = constraints.allowed_categories or []
        if not allowed:
            return np.zeros(0, dtype=np.int32)
        parts = [catalog.by_category[c] for c in allowed if c in catalog.by_category]
        if not parts:
            return np.zeros(0, dtype=np.int32)
        rows = _union_sorted(parts)
    else:
        rows = catalog.all_embedding_rows
        if rows is None:
            n = int(catalog.embeddings.shape[0])
            rows = np.arange(n, dtype=np.int32)

    age_key = _age_row_key(constraints)
    if age_key and age_key in catalog.by_age and catalog.by_age[age_key].size:
        rows = _intersect_sorted(rows, catalog.by_age[age_key])
    return rows


def candidate_rows(catalog: CatalogIndex, constraints: Constraints) -> np.ndarray:
    """
    Embedding rows that pass hard eligibility, using inverted indexes then soft filters.
    """
    seeds = seed_rows(catalog, constraints)
    if seeds.size == 0:
        return seeds

    ids = catalog.embedding_ids
    kept: list[int] = []
    for row in seeds:
        r = int(row)
        if r < 0 or r >= len(ids):
            continue
        product = catalog.get(ids[r])
        if product is None:
            continue
        ok, _ = is_eligible(product, constraints)
        if ok:
            kept.append(r)
    if not kept:
        return np.zeros(0, dtype=np.int32)
    return np.asarray(kept, dtype=np.int32)


def count_candidate_rows(catalog: CatalogIndex, constraints: Constraints) -> int:
    return int(candidate_rows(catalog, constraints).size)


def search_faiss_ip(
    embeddings: np.ndarray,
    query_vec: np.ndarray,
    rows: np.ndarray,
    top_k: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Exact inner-product search over embedding rows.
    Returns (global_row_indices[:hit], scores[:hit]) sorted by score desc.
    """
    if rows.size == 0 or top_k <= 0:
        return np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.float32)

    q = np.ascontiguousarray(query_vec, dtype=np.float32).reshape(1, -1)
    qn = float(np.linalg.norm(q))
    if qn > 0:
        q = q / qn

    subset = np.ascontiguousarray(embeddings[rows], dtype=np.float32)
    k = min(int(top_k), int(subset.shape[0]))

    if faiss is not None:
        index = faiss.IndexFlatIP(subset.shape[1])
        index.add(subset)
        scores, local = index.search(q, k)
        scores_f = scores[0]
        local_i = local[0]
        valid = local_i >= 0
        local_i = local_i[valid]
        scores_f = scores_f[valid]
        global_rows = rows[local_i].astype(np.int32, copy=False)
        return global_rows, scores_f.astype(np.float32, copy=False)

    # NumPy fallback (same math) if faiss missing
    scores_all = subset @ q.reshape(-1)
    order = np.argsort(-scores_all)[:k]
    return rows[order].astype(np.int32, copy=False), scores_all[order].astype(np.float32, copy=False)


def numpy_topk_ip(
    embeddings: np.ndarray,
    query_vec: np.ndarray,
    rows: np.ndarray,
    top_k: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Reference exact search for parity tests."""
    if rows.size == 0 or top_k <= 0:
        return np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.float32)
    q = np.ascontiguousarray(query_vec, dtype=np.float32).reshape(-1)
    qn = float(np.linalg.norm(q))
    if qn > 0:
        q = q / qn
    subset = embeddings[rows]
    scores_all = subset @ q
    k = min(int(top_k), int(subset.shape[0]))
    order = np.argsort(-scores_all)[:k]
    return rows[order].astype(np.int32, copy=False), scores_all[order].astype(np.float32, copy=False)


def product_for_row(catalog: CatalogIndex, row: int) -> Optional[Product]:
    if row < 0 or row >= len(catalog.embedding_ids):
        return None
    return catalog.get(catalog.embedding_ids[row])
