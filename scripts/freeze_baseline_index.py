#!/usr/bin/env python3
"""Freeze current live catalog + SigLIP2 matrix into data/indexes/baseline and activate it."""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend import config  # noqa: E402
from backend.engine.index_snapshot import (  # noqa: E402
    activate_snapshot,
    image_content_hash,
    load_catalog_rows,
    validate_snapshot,
    write_snapshot,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="baseline")
    parser.add_argument("--activate", action="store_true", default=True)
    parser.add_argument("--no-activate", action="store_true")
    args = parser.parse_args()

    catalog_path = config.CATALOG_PATH
    emb_path = config.EMBEDDINGS_PATH
    man_path = config.MANIFEST_PATH
    if not catalog_path.exists() or not emb_path.exists() or not man_path.exists():
        raise SystemExit("Legacy catalog/embeddings/manifest missing; cannot freeze baseline")

    legacy_manifest = json.loads(man_path.read_text(encoding="utf-8"))
    product_ids = list(legacy_manifest.get("product_ids") or [])
    embeddings = np.load(emb_path)
    if embeddings.shape[0] != len(product_ids):
        raise SystemExit(
            f"Legacy embedding rows {embeddings.shape[0]} != manifest ids {len(product_ids)}"
        )

    # Align catalog to embedding order (required for atomic snapshot)
    by_id = {r["productId"]: r for r in load_catalog_rows(catalog_path)}
    missing = [pid for pid in product_ids if pid not in by_id]
    if missing:
        raise SystemExit(f"Catalog missing {len(missing)} embedding product ids (e.g. {missing[:3]})")

    ordered_rows = [by_id[pid] for pid in product_ids]
    # Drop catalog-only products not in the visual index from the baseline snapshot
    # (retrieval requires embedding alignment). Record extras in report.
    extras = [pid for pid in by_id if pid not in set(product_ids)]

    image_hashes: dict[str, str] = {}
    for pid in product_ids:
        img = config.IMAGE_CACHE_DIR / f"{pid}.jpg"
        if not img.exists():
            raise SystemExit(f"Missing cached image for baseline product {pid}")
        image_hashes[pid] = image_content_hash(img)

    encoder = legacy_manifest.get("encoder") or config.VISUAL_ENCODER
    model_id = legacy_manifest.get("model_id") or config.ENCODER_MODELS.get(encoder, "")

    paths = write_snapshot(
        args.name,
        rows=ordered_rows,
        embeddings=embeddings,
        product_ids=product_ids,
        encoder=encoder,
        model_id=model_id,
        image_hashes=image_hashes,
        parent_snapshot_id=None,
        extra_manifest={
            "source": "freeze_legacy_visual_index",
            "catalog_products_not_in_index": extras,
        },
        validate=True,
    )
    print(f"froze snapshot {paths.root} count={len(product_ids)} extras_omitted={len(extras)}")

    if args.activate and not args.no_activate:
        activate_snapshot(args.name, validate=True)
        print(f"active -> {args.name}")

    # Also keep a copy of intelligence beside indexes for convenience (not part of ANN contract)
    intel_src = config.INTELLIGENCE_PATH
    if intel_src.exists():
        shutil.copy2(intel_src, paths.root / "intelligence.jsonl")


if __name__ == "__main__":
    main()
