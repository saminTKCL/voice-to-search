"""Aarong catalog import: full-source dedupe, then floored stratified net-new sample."""
from __future__ import annotations

import csv
import hashlib
import json
import random
import re
import sqlite3
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional
from urllib.parse import urlparse, urlunparse

from backend.engine.category_validation import BLOCKED_SOURCE_TYPES, validate_category_label

DEFAULT_AARONG_CSV = Path(
    "/home/kow/office-work/projects/computer-vison/img to search/"
    "image-search-demo/aarong/aarong_garments.csv"
)
DEFAULT_SHUVO_ROOT = Path(
    "/home/kow/office-work/projects/computer-vison/img to search/shuvo"
)
DEFAULT_AARONG_DB = DEFAULT_SHUVO_ROOT / "aarong.db"

_SIZE_SPLIT = re.compile(r"[|,;/]+")


def normalize_url(url: str) -> str:
    raw = (url or "").strip()
    if not raw:
        return ""
    parsed = urlparse(raw)
    scheme = (parsed.scheme or "https").lower()
    netloc = (parsed.netloc or "").lower()
    path = (parsed.path or "").rstrip("/")
    return urlunparse((scheme, netloc, path, "", "", ""))


def deterministic_aarong_product_id(source_product_id: str) -> str:
    digest = hashlib.sha1(f"aarong:{source_product_id}".encode("utf-8")).hexdigest()
    return digest


def media_url_to_local(url: str, shuvo_root: Path) -> Optional[Path]:
    marker = "/media/catalog/product/"
    if marker not in (url or ""):
        return None
    rel = url.split(marker, 1)[1].split("?", 1)[0]
    path = shuvo_root / "aarong" / "images" / rel
    return path if path.is_file() else None


def resolve_local_images(
    *,
    source_product_id: str,
    image_url: str,
    image_urls: str,
    shuvo_root: Path,
    db_paths: dict[str, list[str]],
) -> list[Path]:
    found: list[Path] = []
    seen: set[str] = set()

    def add(p: Optional[Path]) -> None:
        if p is None or not p.is_file():
            return
        key = str(p.resolve())
        if key in seen:
            return
        seen.add(key)
        found.append(p)

    for rel in db_paths.get(source_product_id, []):
        add(shuvo_root / rel if not Path(rel).is_absolute() else Path(rel))

    add(media_url_to_local(image_url, shuvo_root))
    for part in (image_urls or "").split("|"):
        part = part.strip()
        if part:
            add(media_url_to_local(part, shuvo_root))
            # also comma-separated JSON-ish
        for sub in part.split(","):
            sub = sub.strip()
            if sub.startswith("http"):
                add(media_url_to_local(sub, shuvo_root))

    return found


def load_db_image_paths(db_path: Path) -> dict[str, list[str]]:
    out: dict[str, list[str]] = defaultdict(list)
    if not db_path.is_file():
        return out
    con = sqlite3.connect(str(db_path))
    try:
        for pid, image_path in con.execute(
            "SELECT product_id, image_path FROM product_semantic WHERE image_path IS NOT NULL"
        ):
            if image_path:
                out[str(pid)].append(str(image_path))
        # also products.image_path as fallback primary
        for pid, image_path in con.execute(
            "SELECT product_id, image_path FROM products WHERE image_path IS NOT NULL"
        ):
            if image_path and image_path not in out[str(pid)]:
                out[str(pid)].insert(0, str(image_path))
    finally:
        con.close()
    return out


def load_crawl_identity(catalog_path: Path) -> dict[str, Any]:
    by_url: dict[str, dict[str, Any]] = {}
    by_title_brand: dict[tuple[str, str], list[str]] = defaultdict(list)
    rows: list[dict[str, Any]] = []
    with catalog_path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            rows.append(row)
            url = normalize_url(row.get("url") or "")
            if url:
                by_url[url] = row
            title = (row.get("title") or "").strip().lower()
            brand = (row.get("brandName") or "").strip().lower()
            if title and brand:
                by_title_brand[(title, brand)].append(row["productId"])
    return {
        "rows": rows,
        "by_url": by_url,
        "by_title_brand": by_title_brand,
    }


@dataclass
class ImportFlags:
    url_overlap: bool = False
    sku_url_changed: bool = False
    title_brand_collision: bool = False
    missing_image: bool = False
    url_verification_status: str = "unchecked"  # unchecked|ok|failed|skipped


@dataclass
class ClassifiedAarongRow:
    source_product_id: str
    sku: str
    title: str
    brand: str
    audience: str
    gender: str
    source_product_type: str
    source_category: str
    category_path: str
    category: str
    category_validated: bool
    category_validation_reason: str
    price: str
    currency: str
    stock_status: str
    sizes: list[str]
    colors: str
    product_url: str
    normalized_url: str
    image_urls: list[str]
    local_image_paths: list[str]
    identity: str  # net_new | url_overlap | sku_suspect | excluded_no_image
    canonical_product_id: str
    flags: ImportFlags = field(default_factory=ImportFlags)

    def to_catalog_row(self) -> dict[str, Any]:
        return {
            "productId": self.canonical_product_id,
            "title": self.title,
            "brandName": self.brand,
            "category": self.category,
            "price": self.price,
            "currency": self.currency or "BDT",
            "imageUrls": self.image_urls,
            "url": self.product_url,
            "source": "aarong",
            "sourceProductId": self.source_product_id,
            "sku": self.sku,
            "audience": self.audience,
            "gender": self.gender,
            "sourceProductType": self.source_product_type,
            "categoryPath": self.category_path,
            "categoryValidated": self.category_validated,
            "categoryValidationReason": self.category_validation_reason,
            "sizes": self.sizes,
            "colors": self.colors,
            "stockStatus": self.stock_status,
            "imageLocalPaths": self.local_image_paths,
            "urlVerificationStatus": self.flags.url_verification_status,
        }


def _parse_sizes(raw: str) -> list[str]:
    parts = [p.strip() for p in _SIZE_SPLIT.split(raw or "") if p.strip()]
    # Collapse pure size variants of same SKU — keep list, identity is still one product
    return parts


def _parse_image_urls(image_url: str, image_urls: str) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for candidate in [image_url, *(image_urls or "").replace(",", "|").split("|")]:
        c = (candidate or "").strip()
        if c.startswith("http") and c not in seen:
            seen.add(c)
            out.append(c)
    return out


def classify_aarong_inventory(
    *,
    csv_path: Path,
    crawl_catalog_path: Path,
    shuvo_root: Path,
    db_path: Path | None = None,
) -> tuple[list[ClassifiedAarongRow], dict[str, Any]]:
    crawl = load_crawl_identity(crawl_catalog_path)
    db_paths = load_db_image_paths(db_path or DEFAULT_AARONG_DB)

    # SKU → crawl row if any Aarong SKU embedded in URL path (aarong urls often end with sku)
    crawl_sku_hints: dict[str, dict[str, Any]] = {}
    for row in crawl["rows"]:
        url = (row.get("url") or "").lower()
        if "aarong.com" not in url:
            continue
        # trailing slug often contains sku-like token
        slug = url.rstrip("/").split("/")[-1]
        for token in slug.replace(".html", "").split("-"):
            if len(token) >= 8 and any(ch.isdigit() for ch in token):
                crawl_sku_hints[token.upper()] = row

    classified: list[ClassifiedAarongRow] = []
    with csv_path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for raw in reader:
            source_id = str(raw.get("product_id") or "").strip()
            sku = str(raw.get("sku") or "").strip()
            title = str(raw.get("title") or "").strip()
            brand = str(raw.get("brand") or "Aarong").strip()
            audience = str(raw.get("audience") or "").strip()
            gender = str(raw.get("gender") or "").strip()
            source_type = str(raw.get("product_type") or "").strip()
            source_category = str(raw.get("category") or "").strip()
            category_path = str(raw.get("category_path") or "").strip()
            product_url = str(raw.get("product_url") or "").strip()
            norm_url = normalize_url(product_url)
            image_url = str(raw.get("image_url") or "").strip()
            image_urls_raw = str(raw.get("image_urls") or "").strip()
            image_urls = _parse_image_urls(image_url, image_urls_raw)
            locals_ = resolve_local_images(
                source_product_id=source_id,
                image_url=image_url,
                image_urls=image_urls_raw,
                shuvo_root=shuvo_root,
                db_paths=db_paths,
            )
            cat_val = validate_category_label(
                source_product_type=source_type,
                title=title,
                category_path=category_path,
                source_category=source_category,
            )
            flags = ImportFlags()
            identity = "net_new"
            canonical = deterministic_aarong_product_id(source_id)

            crawl_hit = crawl["by_url"].get(norm_url) if norm_url else None
            if crawl_hit:
                identity = "url_overlap"
                canonical = crawl_hit["productId"]
                flags.url_overlap = True
            else:
                sku_key = sku.upper()
                if sku_key and sku_key in crawl_sku_hints:
                    suspect = crawl_sku_hints[sku_key]
                    if normalize_url(suspect.get("url") or "") != norm_url:
                        flags.sku_url_changed = True
                        identity = "sku_suspect"
                        # Do not auto-create second card — exclude from net-new sample
                title_key = (title.lower(), brand.lower())
                if title_key in crawl["by_title_brand"] and identity == "net_new":
                    flags.title_brand_collision = True

            if not locals_:
                flags.missing_image = True
                if identity == "net_new":
                    identity = "excluded_no_image"
                elif identity == "sku_suspect":
                    identity = "excluded_no_image"

            classified.append(
                ClassifiedAarongRow(
                    source_product_id=source_id,
                    sku=sku,
                    title=title,
                    brand=brand,
                    audience=audience,
                    gender=gender,
                    source_product_type=source_type,
                    source_category=source_category,
                    category_path=category_path,
                    category=cat_val.category,
                    category_validated=cat_val.validated,
                    category_validation_reason=cat_val.reason,
                    price=str(raw.get("price") or "").strip(),
                    currency=str(raw.get("currency") or "BDT").strip(),
                    stock_status=str(raw.get("stock_status") or "").strip(),
                    sizes=_parse_sizes(str(raw.get("sizes") or "")),
                    colors=str(raw.get("colors") or "").strip(),
                    product_url=product_url,
                    normalized_url=norm_url,
                    image_urls=image_urls,
                    local_image_paths=[str(p) for p in locals_],
                    identity=identity,
                    canonical_product_id=canonical,
                    flags=flags,
                )
            )

    summary = {
        "crawl_count": len(crawl["rows"]),
        "aarong_count": len(classified),
        "by_identity": dict(Counter(r.identity for r in classified)),
        "url_overlap": sum(1 for r in classified if r.flags.url_overlap),
        "sku_suspect": sum(1 for r in classified if r.flags.sku_url_changed),
        "title_brand_flags": sum(1 for r in classified if r.flags.title_brand_collision),
        "missing_image": sum(1 for r in classified if r.flags.missing_image),
        "category_validated": sum(1 for r in classified if r.category_validated),
    }
    return classified, summary


# Minimum floors for Stage A eval coverage (audience / audience+type keys)
DEFAULT_FLOORS: dict[str, int] = {
    "Kids": 200,
    "Men": 150,
    "Women": 150,
    "Men|Panjabi": 80,
    "Women|Saree": 60,
    "Women|Salwar Kameez": 60,
    "Men|Shirt": 40,
    "Women|Dress": 40,
    "Kids|Panjabi": 40,
    "Kids|Dress": 30,
    "Kids|T-Shirt": 30,
}


def _stratum_keys(row: ClassifiedAarongRow) -> list[str]:
    aud = row.audience or "Unknown"
    ptype = row.source_product_type or "Unknown"
    return [aud, f"{aud}|{ptype}"]


def stratified_sample_net_new(
    classified: list[ClassifiedAarongRow],
    *,
    n: int = 1000,
    seed: int = 42,
    floors: dict[str, int] | None = None,
) -> list[ClassifiedAarongRow]:
    """Sample ~n net-new importable rows with minimum coverage floors then proportional fill."""
    floors = dict(floors or DEFAULT_FLOORS)
    pool = [
        r
        for r in classified
        if r.identity == "net_new"
        and not r.flags.missing_image
        and (r.source_product_type or "") not in BLOCKED_SOURCE_TYPES
        and bool((r.source_product_type or "").strip())
    ]
    rng = random.Random(seed)
    rng.shuffle(pool)

    selected: list[ClassifiedAarongRow] = []
    selected_ids: set[str] = set()

    def try_add(row: ClassifiedAarongRow) -> bool:
        if row.source_product_id in selected_ids:
            return False
        selected.append(row)
        selected_ids.add(row.source_product_id)
        return True

    # Phase 1: satisfy floors
    by_stratum: dict[str, list[ClassifiedAarongRow]] = defaultdict(list)
    for row in pool:
        for key in _stratum_keys(row):
            by_stratum[key].append(row)

    for key, need in floors.items():
        candidates = [r for r in by_stratum.get(key, []) if r.source_product_id not in selected_ids]
        rng.shuffle(candidates)
        for row in candidates:
            if sum(1 for s in selected if key in _stratum_keys(s)) >= need:
                break
            try_add(row)
            if len(selected) >= n:
                break
        if len(selected) >= n:
            break

    # Phase 2: proportional fill by audience × product_type
    if len(selected) < n:
        remaining = [r for r in pool if r.source_product_id not in selected_ids]
        counts = Counter((r.audience or "?", r.source_product_type or "?") for r in remaining)
        total = sum(counts.values()) or 1
        targets: list[ClassifiedAarongRow] = []
        # allocate remainder slots proportional to remaining mix
        slots_left = n - len(selected)
        alloc: dict[tuple[str, str], int] = {}
        for key, c in counts.items():
            alloc[key] = max(1, int(round(slots_left * (c / total)))) if c else 0
        # adjust to exact slots_left
        while sum(alloc.values()) > slots_left:
            k = max(alloc, key=lambda x: alloc[x])
            if alloc[k] > 0:
                alloc[k] -= 1
        while sum(alloc.values()) < slots_left and counts:
            k = max(counts, key=lambda x: counts[x] - alloc.get(x, 0))
            alloc[k] = alloc.get(k, 0) + 1

        grouped: dict[tuple[str, str], list[ClassifiedAarongRow]] = defaultdict(list)
        for r in remaining:
            grouped[(r.audience or "?", r.source_product_type or "?")].append(r)
        for key, take in alloc.items():
            rng.shuffle(grouped[key])
            for row in grouped[key][:take]:
                try_add(row)
                if len(selected) >= n:
                    break
            if len(selected) >= n:
                break

        # final top-up
        for row in remaining:
            if len(selected) >= n:
                break
            try_add(row)

    return selected[:n]


def merge_stage_a_catalog(
    *,
    crawl_rows: list[dict[str, Any]],
    classified: list[ClassifiedAarongRow],
    sample: list[ClassifiedAarongRow],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build merged catalog: crawl rows (enriched on URL overlap) + net-new sample."""
    by_id = {r["productId"]: dict(r) for r in crawl_rows}
    enriched = 0
    for row in classified:
        if row.identity != "url_overlap":
            continue
        existing = by_id.get(row.canonical_product_id)
        if not existing:
            continue
        # Merge verified richer metadata without changing canonical id
        existing.setdefault("source", "aarong")
        existing["sourceProductId"] = row.source_product_id
        existing["sku"] = row.sku
        existing["audience"] = row.audience
        existing["gender"] = row.gender
        existing["sourceProductType"] = row.source_product_type
        existing["categoryPath"] = row.category_path
        if row.category_validated and row.category:
            # Only overwrite category when validated and existing category empty or same family
            if not (existing.get("category") or "").strip():
                existing["category"] = row.category
                existing["categoryValidated"] = True
            else:
                existing["categoryValidated"] = existing.get("categoryValidated", True)
                existing["sourceProductType"] = row.source_product_type
        else:
            existing["categoryValidated"] = existing.get("categoryValidated", False)
            existing["categoryValidationReason"] = row.category_validation_reason
        if row.sizes:
            existing["sizes"] = row.sizes
        if row.colors:
            existing["colors"] = row.colors
        existing["stockStatus"] = row.stock_status
        existing["urlVerificationStatus"] = row.flags.url_verification_status
        enriched += 1
        by_id[row.canonical_product_id] = existing

    # Preserve crawl order, then append sample
    ordered: list[dict[str, Any]] = []
    seen: set[str] = set()
    for r in crawl_rows:
        pid = r["productId"]
        ordered.append(by_id[pid])
        seen.add(pid)

    added = 0
    for row in sample:
        if row.canonical_product_id in seen:
            continue
        ordered.append(row.to_catalog_row())
        seen.add(row.canonical_product_id)
        added += 1

    report = {
        "crawl_rows": len(crawl_rows),
        "enriched_overlaps": enriched,
        "net_new_added": added,
        "merged_total": len(ordered),
        "sample_composition": {
            "by_audience": dict(Counter(r.audience for r in sample)),
            "by_type": dict(Counter(r.source_product_type for r in sample).most_common(30)),
            "by_audience_type": {
                f"{a}|{t}": c
                for (a, t), c in Counter(
                    (r.audience, r.source_product_type) for r in sample
                ).most_common(40)
            },
        },
    }
    return ordered, report


def mark_url_verification(
    rows: Iterable[ClassifiedAarongRow],
    *,
    status_by_source_id: dict[str, str],
) -> None:
    for row in rows:
        if row.source_product_id in status_by_source_id:
            row.flags.url_verification_status = status_by_source_id[row.source_product_id]


def classified_to_dict(row: ClassifiedAarongRow) -> dict[str, Any]:
    d = asdict(row)
    return d
