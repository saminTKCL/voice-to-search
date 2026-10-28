from __future__ import annotations

import html
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np

from backend import config
from backend.engine.category_resolver import build_category_index
from backend.engine.category_validation import resolve_age_from_audience
from backend.engine.index_snapshot import SnapshotPaths, resolve_active_snapshot_name, snapshot_paths_for_active


_CHILD_RE = re.compile(
    r"(?i)\b(?:kids?|kid'?s|boys?|boy'?s|girls?|girl'?s|children|child|"
    r"toddler|infant|baby|babies)\b|"
    r"\(\s*\d+\s*[-–]\s*\d+\s*(?:years?|yrs?|y)\s*\)|"
    r"\b\d+\s*[-–]\s*\d+\s*(?:years?|yrs?)\b"
)
_ACCESSORY_RE = re.compile(
    r"(?i)\b(?:mask|wallet|belt|bag|purse|watch|sunglass|cap|hat|sock|"
    r"undergarment|bra|panty|boxer|brief)\b"
)
_PRICE_RE = re.compile(r"[^\d.]")


def parse_price(raw: str | float | int | None) -> Optional[float]:
    if raw is None:
        return None
    if isinstance(raw, (int, float)):
        return float(raw)
    s = str(raw).strip().replace(",", "")
    s = _PRICE_RE.sub("", s)
    if not s:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def age_signal(title: str, category: str = "") -> str:
    """Return child | adult | unknown from title/category only."""
    text = f"{title} {category}"
    if _CHILD_RE.search(text):
        return "child"
    return "unknown"


def is_accessory(title: str, category: str = "") -> bool:
    return bool(_ACCESSORY_RE.search(f"{title} {category}"))


@dataclass
class Product:
    product_id: str
    title: str
    brand_name: str
    category: str
    price_raw: str
    price: Optional[float]
    currency: str
    image_urls: list[str]
    url: str
    age: str = "unknown"
    accessory: bool = False
    visual_description: str = ""
    visual_attributes: dict[str, Any] = field(default_factory=dict)
    confidence: dict[str, float] = field(default_factory=dict)
    embedding_index: int = -1
    audience: str = ""
    gender: str = ""
    source_product_type: str = ""
    category_validated: bool = True

    @property
    def primary_image_url(self) -> str:
        return self.image_urls[0] if self.image_urls else ""

    def local_image_path(self) -> Optional[Path]:
        path = config.IMAGE_CACHE_DIR / f"{self.product_id}.jpg"
        if path.exists():
            return path
        for ext in (".jpeg", ".png", ".webp"):
            alt = config.IMAGE_CACHE_DIR / f"{self.product_id}{ext}"
            if alt.exists():
                return alt
        return None

    def to_card(self, image_base: str = "/v1/images") -> dict[str, Any]:
        local = self.local_image_path()
        return {
            "productId": self.product_id,
            "title": self.title,
            "brandName": self.brand_name,
            "category": self.category,
            "price": self.price_raw,
            "currency": self.currency or "BDT",
            "imageUrl": f"{image_base}/{self.product_id}" if local else self.primary_image_url,
            "url": self.url,
            "localImagePath": str(local) if local else None,
        }


def resolve_index_paths(
    *,
    snapshot_name: str | None = None,
    catalog_path: Path | None = None,
    embeddings_path: Path | None = None,
    manifest_path: Path | None = None,
) -> tuple[Path, Path, Path, str | None]:
    """Resolve catalog/embeddings/manifest from snapshot override, active link, or legacy paths."""
    name = (snapshot_name or config.INDEX_SNAPSHOT or "").strip() or None
    if name:
        paths = SnapshotPaths.for_name(name)
        return paths.catalog, paths.embeddings, paths.manifest, name

    active = snapshot_paths_for_active()
    if active is not None:
        return active.catalog, active.embeddings, active.manifest, resolve_active_snapshot_name()

    return (
        catalog_path or config.CATALOG_PATH,
        embeddings_path or config.EMBEDDINGS_PATH,
        manifest_path or config.MANIFEST_PATH,
        None,
    )


@dataclass
class CatalogIndex:
    products: list[Product]
    by_id: dict[str, Product]
    embeddings: Optional[np.ndarray]
    embedding_ids: list[str]
    encoder_name: str
    intelligence_count: int
    category_index: dict[str, str] = field(default_factory=dict)
    categories: list[str] = field(default_factory=list)
    # Row indexes into embeddings (int32). Built at load for fast retrieve.
    by_category: dict[str, np.ndarray] = field(default_factory=dict)
    by_age: dict[str, np.ndarray] = field(default_factory=dict)
    all_embedding_rows: Optional[np.ndarray] = None

    def __len__(self) -> int:
        return len(self.products)

    def get(self, product_id: str) -> Optional[Product]:
        return self.by_id.get(product_id)


def _load_intelligence(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    out: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            pid = row.get("productId") or row.get("product_id")
            if pid:
                out[pid] = row
    return out


def load_catalog(
    catalog_path: Path | None = None,
    intelligence_path: Path | None = None,
    embeddings_path: Path | None = None,
    manifest_path: Path | None = None,
    snapshot_name: str | None = None,
) -> CatalogIndex:
    explicit = (
        catalog_path is not None
        or embeddings_path is not None
        or manifest_path is not None
    )
    use_snapshot = bool(snapshot_name or config.INDEX_SNAPSHOT) or (
        not explicit and snapshot_paths_for_active() is not None
    )
    if use_snapshot:
        resolved_catalog, resolved_emb, resolved_manifest, _snap = resolve_index_paths(
            snapshot_name=snapshot_name,
        )
    else:
        resolved_catalog = catalog_path or config.CATALOG_PATH
        resolved_emb = embeddings_path or config.EMBEDDINGS_PATH
        resolved_manifest = manifest_path or config.MANIFEST_PATH

    intelligence_path = intelligence_path or config.INTELLIGENCE_PATH

    intel = _load_intelligence(intelligence_path)
    products: list[Product] = []
    by_id: dict[str, Product] = {}

    with resolved_catalog.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            pid = row["productId"]
            title = html.unescape(row.get("title") or "")
            category = html.unescape(row.get("category") or "")
            audience = str(row.get("audience") or "")
            gender = str(row.get("gender") or "")
            source_product_type = str(row.get("sourceProductType") or "")
            category_validated = bool(row.get("categoryValidated", True))
            # Unvalidated categories do not enter searchable vocabulary
            if category_validated is False:
                category = ""
            info = intel.get(pid, {})
            age = resolve_age_from_audience(
                audience=audience or None,
                title=title,
                category=category or source_product_type,
                title_age_signal=age_signal,
            )
            product = Product(
                product_id=pid,
                title=title,
                brand_name=html.unescape(row.get("brandName") or ""),
                category=category,
                price_raw=str(row.get("price") or ""),
                price=parse_price(row.get("price")),
                currency=row.get("currency") or "BDT",
                image_urls=list(row.get("imageUrls") or ([] if not row.get("imageUrl") else [row["imageUrl"]])),
                url=row.get("url") or "",
                age=age,
                accessory=is_accessory(title, category or source_product_type),
                visual_description=info.get("visual_description") or "",
                visual_attributes=dict(info.get("visual_attributes") or {}),
                confidence={k: float(v) for k, v in (info.get("confidence") or {}).items()},
                audience=audience,
                gender=gender,
                source_product_type=source_product_type,
                category_validated=category_validated,
            )
            products.append(product)
            by_id[pid] = product

    embeddings = None
    embedding_ids: list[str] = []
    encoder_name = config.VISUAL_ENCODER
    if resolved_emb.exists() and resolved_manifest.exists():
        manifest = json.loads(resolved_manifest.read_text(encoding="utf-8"))
        embedding_ids = list(manifest.get("product_ids") or [])
        encoder_name = manifest.get("encoder") or encoder_name
        embeddings = np.load(resolved_emb)
        if embeddings.ndim != 2 or embeddings.shape[0] != len(embedding_ids):
            raise ValueError(
                f"Embedding shape {embeddings.shape} does not match "
                f"{len(embedding_ids)} product ids in manifest"
            )
        embeddings = np.ascontiguousarray(embeddings, dtype=np.float32)
        # L2-normalize once so FAISS IndexFlatIP ≡ cosine / current NumPy path
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-12)
        embeddings = embeddings / norms
        id_to_row = {pid: i for i, pid in enumerate(embedding_ids)}
        for product in products:
            product.embedding_index = id_to_row.get(product.product_id, -1)

    # Searchable vocabulary: validated non-empty categories only
    categories = sorted(
        {
            p.category
            for p in products
            if (p.category or "").strip() and p.category_validated
        }
    )
    category_index = build_category_index(categories)
    # Catalog-vocabulary aliases (same category identity, not slang maps)
    _add_category_aliases(category_index)

    by_category, by_age, all_rows = _build_embedding_row_indexes(products, embeddings)

    return CatalogIndex(
        products=products,
        by_id=by_id,
        embeddings=embeddings,
        embedding_ids=embedding_ids,
        encoder_name=encoder_name,
        intelligence_count=len(intel),
        category_index=category_index,
        categories=categories,
        by_category=by_category,
        by_age=by_age,
        all_embedding_rows=all_rows,
    )


def _build_embedding_row_indexes(
    products: list[Product],
    embeddings: Optional[np.ndarray],
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], Optional[np.ndarray]]:
    """Map category / age → embedding row indexes for eligible-first retrieve."""
    if embeddings is None:
        return {}, {}, None

    cat_lists: dict[str, list[int]] = {}
    child_rows: list[int] = []
    non_child_rows: list[int] = []
    all_rows: list[int] = []

    for product in products:
        row = product.embedding_index
        if row is None or row < 0:
            continue
        all_rows.append(int(row))
        cat = (product.category or "").strip()
        if cat:
            cat_lists.setdefault(cat, []).append(int(row))
        if product.age == "child":
            child_rows.append(int(row))
        else:
            non_child_rows.append(int(row))

    by_category = {
        k: np.asarray(sorted(set(v)), dtype=np.int32) for k, v in cat_lists.items()
    }
    by_age = {
        "child": np.asarray(sorted(set(child_rows)), dtype=np.int32),
        "non_child": np.asarray(sorted(set(non_child_rows)), dtype=np.int32),
    }
    all_arr = np.asarray(sorted(set(all_rows)), dtype=np.int32) if all_rows else np.zeros(0, dtype=np.int32)
    return by_category, by_age, all_arr


def _add_category_aliases(index: dict[str, str]) -> None:
    """Point common orthography at an existing catalog category key only."""
    alias_to_target = {
        "tee": "tshirt",
        "tees": "tshirt",
        "tshirts": "tshirt",
        "tshir": "tshirt",
    }
    for alias, target in alias_to_target.items():
        if target in index and alias not in index:
            index[alias] = index[target]
