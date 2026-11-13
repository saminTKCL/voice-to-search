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


_CHILD_RE = re.compile(
    r"(?i)\b(?:kids?|kid'?s|boys?|boy'?s|girls?|girl'?s|children|child|"
    r"toddler|infant|baby|babies)\b|"
    r"(?:শিশু|বাচ্চা|বাচ্চাদের|ছেলেদের|মেয়েদের|কিশোর)|"
    r"\(\s*\d+\s*[-–]\s*\d+\s*(?:years?|yrs?|y)\s*\)|"
    r"\b\d+\s*[-–]\s*\d+\s*(?:years?|yrs?)\b"
)
_ACCESSORY_RE = re.compile(
    r"(?i)\b(?:mask|wallet|belt|bag|purse|watch|sunglass|cap|hat|sock|"
    r"undergarment|bra|panty|boxer|brief)\b"
)
# Social / poll / engagement scrapes mislabeled as apparel (e.g. Jules forum posts).
_NON_SHOPPABLE_TITLE_RE = re.compile(
    r"(?i)"
    r"^(?:bonjour|salut|hello|hi|hey)\b|"
    r"\b(?:petite question|plut[oô]t|vous [eê]tes|qui (?:pr[eé]f[eè]re|aime)|"
    r"what do you (?:think|prefer)|tap to|swipe|vote below|link in bio)\b|"
    r"[?¿]"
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


def is_shoppable_listing(title: str) -> bool:
    """
    False for non-product titles (questions, social polls, greetings) that
    leak into apparel categories from scraped feeds.
    """
    t = (title or "").strip()
    if len(t) < 3:
        return False
    if _NON_SHOPPABLE_TITLE_RE.search(t):
        return False
    return True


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

    def to_card(self) -> dict[str, Any]:
        return {
            "productId": self.product_id,
            "title": self.title,
            "brandName": self.brand_name,
            "category": self.category,
            "price": self.price_raw if self.price_raw else (str(int(self.price)) if self.price is not None else ""),
            "currency": self.currency or "BDT",
            "imageUrl": self.primary_image_url,
            "url": self.url,
        }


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
    by_category: dict[str, np.ndarray] = field(default_factory=dict)
    by_age: dict[str, np.ndarray] = field(default_factory=dict)
    all_embedding_rows: Optional[np.ndarray] = None
    backend: str = "vto"
    category_id_by_name: dict[str, str] = field(default_factory=dict)
    category_name_by_id: dict[str, str] = field(default_factory=dict)
    product_count_hint: int = 0
    visual_index_ready: bool = False

    def __len__(self) -> int:
        if self.backend == "vto" and self.product_count_hint:
            return int(self.product_count_hint)
        return len(self.products)

    def get(self, product_id: str) -> Optional[Product]:
        return self.by_id.get(product_id)

    def remember_products(self, products: list[Product]) -> None:
        """Cache hydrated VTO products in a bounded working set."""
        for p in products:
            if not p.product_id:
                continue
            self.by_id[p.product_id] = p
            self.products.append(p)
        if len(self.products) > 5000:
            self.products = self.products[-2500:]


def _add_category_aliases(index: dict[str, str]) -> None:
    """Point common orthography / BD local terms at an existing catalog category key only."""
    from backend.engine.category_resolver import normalize_category_key

    alias_to_target = {
        "tee": "tshirt",
        "tees": "tshirt",
        "tshirts": "tshirt",
        "tshir": "tshirt",
        "genji": "tshirt",
        "গেনজি": "tshirt",
        "ganji": "tshirt",
        "sharee": "saree",
        "shari": "saree",
        "শাড়ি": "saree",
        "শাড়ি": "saree",
        "punjabi": "panjabi",
        "পাঞ্জাবি": "panjabi",
        "kamij": "kameez",
        "kameez": "kameez",
    }
    for alias, target in alias_to_target.items():
        alias_key = normalize_category_key(alias)
        if target in index and alias_key and alias_key not in index:
            index[alias_key] = index[target]


def load_catalog_vto() -> CatalogIndex:
    """Lightweight catalog backed by VTO SQL Server categories + Postgres ANN."""
    from backend.engine import vto_embed, vto_products

    cats = vto_products.list_categories()
    categories = [c["name"] for c in cats]
    category_id_by_name = {c["name"]: c["id"] for c in cats}
    category_name_by_id = {c["id"]: c["name"] for c in cats}
    for c in cats:
        category_id_by_name.setdefault(c["name"].casefold(), c["id"])

    category_index = build_category_index(categories)
    _add_category_aliases(category_index)

    embed_meta = vto_embed.ping_embed_db()
    vto_meta = vto_products.ping_vto_db()

    return CatalogIndex(
        products=[],
        by_id={},
        embeddings=None,
        embedding_ids=[],
        encoder_name="fashion_siglip",
        intelligence_count=0,
        category_index=category_index,
        categories=categories,
        backend="vto",
        category_id_by_name=category_id_by_name,
        category_name_by_id=category_name_by_id,
        product_count_hint=int(vto_meta.get("active_products") or embed_meta.get("products") or 0),
        visual_index_ready=bool(embed_meta.get("ok")),
    )


def load_catalog(
    catalog_path: Path | None = None,
    embeddings_path: Path | None = None,
    manifest_path: Path | None = None,
) -> CatalogIndex:
    """Load a small JSONL catalog (used for unit testing)."""
    resolved_catalog = catalog_path or config.CATALOG_PATH
    products: list[Product] = []
    by_id: dict[str, Product] = {}

    if resolved_catalog and resolved_catalog.exists():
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
                if category_validated is False:
                    category = ""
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
                    image_urls=list(
                        row.get("imageUrls") or ([] if not row.get("imageUrl") else [row["imageUrl"]])
                    ),
                    url=row.get("url") or "",
                    age=age,
                    accessory=is_accessory(title, category or source_product_type),
                    audience=audience,
                    gender=gender,
                    source_product_type=source_product_type,
                    category_validated=category_validated,
                )
                products.append(product)
                by_id[pid] = product

    categories = sorted(
        {
            p.category
            for p in products
            if (p.category or "").strip() and p.category_validated
        }
    )
    category_index = build_category_index(categories)
    _add_category_aliases(category_index)

    return CatalogIndex(
        products=products,
        by_id=by_id,
        embeddings=None,
        embedding_ids=[],
        encoder_name=config.VISUAL_ENCODER,
        intelligence_count=0,
        category_index=category_index,
        categories=categories,
        backend="local",
    )
