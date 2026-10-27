"""Acceptance tests for Aarong import identity, audience, and snapshot rules."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from backend.engine.aarong_import import (
    ClassifiedAarongRow,
    ImportFlags,
    deterministic_aarong_product_id,
    merge_stage_a_catalog,
    normalize_url,
    stratified_sample_net_new,
)
from backend.engine.catalog import Product, age_signal, load_catalog
from backend.engine.category_validation import resolve_age_from_audience, validate_category_label
from backend.engine.eligibility import Constraints, is_eligible
from backend.engine.index_snapshot import (
    SnapshotPaths,
    activate_snapshot,
    validate_snapshot,
    write_snapshot,
)


def test_normalize_url_stable():
    a = normalize_url("https://www.aarong.com/bgd/Foo-Bar.html/")
    b = normalize_url("HTTPS://WWW.AARONG.COM/bgd/Foo-Bar.html")
    assert a == b


def test_deterministic_id_stable():
    assert deterministic_aarong_product_id("3325321") == deterministic_aarong_product_id("3325321")
    assert deterministic_aarong_product_id("1") != deterministic_aarong_product_id("2")


def test_kids_audience_precedes_gender_female():
    age = resolve_age_from_audience(
        audience="Kids",
        title="Embroidered Dress",
        category="Dress",
        title_age_signal=age_signal,
    )
    assert age == "child"
    p = Product(
        product_id="k1",
        title="Embroidered Dress",
        brand_name="Aarong",
        category="Dress",
        price_raw="1000",
        price=1000.0,
        currency="BDT",
        image_urls=[],
        url="",
        age=age,
        audience="Kids",
        gender="Female",
    )
    ok, reason = is_eligible(p, Constraints(audience="kids"))
    assert ok and reason == "ok"
    ok, reason = is_eligible(p, Constraints(audience="womenswear"))
    assert not ok and reason == "child_for_adult"


def test_missing_audience_stays_unknown_not_silent_adult():
    age = resolve_age_from_audience(
        audience=None,
        title="Classic Cotton Shirt",
        category="Shirt",
        title_age_signal=age_signal,
    )
    assert age == "unknown"


def test_category_not_blindly_trusted():
    blocked = validate_category_label(source_product_type="Underwear")
    assert not blocked.validated and blocked.category == ""
    ok = validate_category_label(source_product_type="Panjabi", title="Printed Cotton Panjabi")
    assert ok.validated and ok.category == "Panjabi"


def test_merge_url_overlap_keeps_canonical_id():
    crawl = [
        {
            "productId": "existinghash",
            "title": "Onion Pink Shalwar",
            "brandName": "Aarong",
            "category": "Salwar Kameez",
            "price": "5000",
            "currency": "BDT",
            "imageUrls": ["http://x"],
            "url": "https://www.aarong.com/bgd/onion-pink.html",
        }
    ]
    overlap = ClassifiedAarongRow(
        source_product_id="99",
        sku="SKU1",
        title="Onion Pink Shalwar",
        brand="Aarong",
        audience="Women",
        gender="Female",
        source_product_type="Salwar Kameez",
        source_category="Salwar Kameez",
        category_path="women/salwar",
        category="Salwar Kameez",
        category_validated=True,
        category_validation_reason="ok",
        price="5000",
        currency="BDT",
        stock_status="IN_STOCK",
        sizes=["M"],
        colors="",
        product_url="https://www.aarong.com/bgd/onion-pink.html",
        normalized_url=normalize_url("https://www.aarong.com/bgd/onion-pink.html"),
        image_urls=["http://x"],
        local_image_paths=["/tmp/x.jpg"],
        identity="url_overlap",
        canonical_product_id="existinghash",
        flags=ImportFlags(url_overlap=True),
    )
    sample = [
        ClassifiedAarongRow(
            source_product_id="100",
            sku="SKU2",
            title="New Panjabi",
            brand="Aarong",
            audience="Men",
            gender="Male",
            source_product_type="Panjabi",
            source_category="Panjabi",
            category_path="men/panjabi",
            category="Panjabi",
            category_validated=True,
            category_validation_reason="ok",
            price="3000",
            currency="BDT",
            stock_status="IN_STOCK",
            sizes=["L"],
            colors="",
            product_url="https://www.aarong.com/bgd/new-panjabi.html",
            normalized_url=normalize_url("https://www.aarong.com/bgd/new-panjabi.html"),
            image_urls=["http://y"],
            local_image_paths=["/tmp/y.jpg"],
            identity="net_new",
            canonical_product_id=deterministic_aarong_product_id("100"),
            flags=ImportFlags(),
        )
    ]
    merged, report = merge_stage_a_catalog(
        crawl_rows=crawl, classified=[overlap], sample=sample
    )
    assert report["net_new_added"] == 1
    assert merged[0]["productId"] == "existinghash"
    assert merged[0]["audience"] == "Women"
    assert merged[1]["productId"] == deterministic_aarong_product_id("100")


def test_stratified_sample_has_kids_floor():
    rows = []
    for i in range(400):
        aud = "Kids" if i < 120 else ("Men" if i < 260 else "Women")
        ptype = "Panjabi" if i % 3 == 0 else ("Dress" if i % 3 == 1 else "Shirt")
        rows.append(
            ClassifiedAarongRow(
                source_product_id=str(i),
                sku=f"S{i}",
                title=f"{aud} {ptype} {i}",
                brand="Aarong",
                audience=aud,
                gender="Boys" if aud == "Kids" else ("Male" if aud == "Men" else "Female"),
                source_product_type=ptype,
                source_category=ptype,
                category_path="",
                category=ptype,
                category_validated=True,
                category_validation_reason="ok",
                price="1000",
                currency="BDT",
                stock_status="IN_STOCK",
                sizes=[],
                colors="",
                product_url=f"https://www.aarong.com/bgd/p-{i}.html",
                normalized_url=normalize_url(f"https://www.aarong.com/bgd/p-{i}.html"),
                image_urls=[],
                local_image_paths=[f"/tmp/{i}.jpg"],
                identity="net_new",
                canonical_product_id=deterministic_aarong_product_id(str(i)),
                flags=ImportFlags(),
            )
        )
    sample = stratified_sample_net_new(rows, n=200, seed=1, floors={"Kids": 50, "Men": 40, "Women": 40})
    kids = sum(1 for r in sample if r.audience == "Kids")
    assert kids >= 50
    assert len(sample) == 200


def test_snapshot_rejects_catalog_embedding_order_mismatch(tmp_path, monkeypatch):
    from backend import config
    from backend.engine import index_snapshot as snap

    monkeypatch.setattr(config, "INDEXES_DIR", tmp_path)
    monkeypatch.setattr(config, "IMAGE_CACHE_DIR", tmp_path / "imgs")
    config.IMAGE_CACHE_DIR.mkdir()
    # Create fake images
    from PIL import Image

    for pid in ("a", "b"):
        Image.new("RGB", (8, 8), color=(10, 20, 30)).save(config.IMAGE_CACHE_DIR / f"{pid}.jpg")

    rows = [
        {"productId": "a", "title": "A", "brandName": "X", "category": "Shirt", "price": "1", "currency": "BDT", "imageUrls": [], "url": ""},
        {"productId": "b", "title": "B", "brandName": "X", "category": "Shirt", "price": "1", "currency": "BDT", "imageUrls": [], "url": ""},
    ]
    emb = np.zeros((2, 4), dtype=np.float32)
    hashes = {pid: snap.image_content_hash(config.IMAGE_CACHE_DIR / f"{pid}.jpg") for pid in ("a", "b")}
    write_snapshot(
        "ok_snap",
        rows=rows,
        embeddings=emb,
        product_ids=["a", "b"],
        encoder="siglip2",
        model_id="test",
        image_hashes=hashes,
        validate=True,
    )
    # Corrupt order in catalog vs manifest
    bad = SnapshotPaths.for_name("ok_snap")
    bad_rows = [rows[1], rows[0]]
    snap.write_catalog_rows(bad.catalog, bad_rows)
    result = validate_snapshot(bad)
    assert not result.ok
    assert any("order" in e or "product_ids" in e for e in result.errors)


def test_activate_leaves_baseline_when_invalid(tmp_path, monkeypatch):
    from backend import config
    from backend.engine import index_snapshot as snap
    from PIL import Image

    monkeypatch.setattr(config, "INDEXES_DIR", tmp_path)
    monkeypatch.setattr(config, "IMAGE_CACHE_DIR", tmp_path / "imgs")
    config.IMAGE_CACHE_DIR.mkdir()
    Image.new("RGB", (8, 8)).save(config.IMAGE_CACHE_DIR / "a.jpg")
    rows = [
        {"productId": "a", "title": "A", "brandName": "X", "category": "Shirt", "price": "1", "currency": "BDT", "imageUrls": [], "url": ""},
    ]
    emb = np.zeros((1, 4), dtype=np.float32)
    hashes = {"a": snap.image_content_hash(config.IMAGE_CACHE_DIR / "a.jpg")}
    write_snapshot(
        "baseline",
        rows=rows,
        embeddings=emb,
        product_ids=["a"],
        encoder="siglip2",
        model_id="test",
        image_hashes=hashes,
        validate=True,
    )
    activate_snapshot("baseline", validate=True)
    # Incomplete candidate should not activate
    cand = tmp_path / "broken"
    cand.mkdir()
    (cand / "catalog.jsonl").write_text("{}\n")
    with pytest.raises(ValueError):
        activate_snapshot("broken", validate=True)
    assert snap.resolve_active_snapshot_name() == "baseline"
