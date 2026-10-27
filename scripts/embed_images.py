#!/usr/bin/env python3
"""Encode all cached product images into visual-index/image_embeddings.npy."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend import config  # noqa: E402
from backend.engine.visual_encoder import VisualEncoder  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--encoder",
        choices=sorted(config.ENCODER_MODELS.keys()),
        default=config.VISUAL_ENCODER,
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    config.VISUAL_INDEX_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    with config.CATALOG_PATH.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    if args.limit:
        rows = rows[: args.limit]

    product_ids: list[str] = []
    image_paths: list[Path] = []
    for row in rows:
        pid = row["productId"]
        path = config.IMAGE_CACHE_DIR / f"{pid}.jpg"
        if path.exists():
            product_ids.append(pid)
            image_paths.append(path)

    print(f"encoder={args.encoder} images={len(image_paths)} / catalog={len(rows)}")
    encoder = VisualEncoder(encoder_key=args.encoder, device=args.device)
    encoder.load()

    vectors: list[np.ndarray] = []
    for i in tqdm(range(0, len(image_paths), args.batch_size), desc="embed"):
        batch_paths = image_paths[i : i + args.batch_size]
        images = []
        for p in batch_paths:
            try:
                images.append(Image.open(p).convert("RGB"))
            except Exception:
                images.append(Image.new("RGB", (224, 224), color=(128, 128, 128)))
        vec = encoder.encode_images(images, batch_size=len(images))
        vectors.append(vec)
        for im in images:
            im.close()

    matrix = np.concatenate(vectors, axis=0).astype(np.float32)
    out_npy = config.VISUAL_INDEX_DIR / f"image_embeddings_{args.encoder}.npy"
    out_manifest = config.VISUAL_INDEX_DIR / f"manifest_{args.encoder}.json"
    np.save(out_npy, matrix)
    manifest = {
        "encoder": args.encoder,
        "model_id": config.ENCODER_MODELS[args.encoder],
        "dim": int(matrix.shape[1]),
        "count": int(matrix.shape[0]),
        "product_ids": product_ids,
    }
    out_manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Activate as default index when this encoder matches config or --activate
    active_npy = config.EMBEDDINGS_PATH
    active_manifest = config.MANIFEST_PATH
    np.save(active_npy, matrix)
    active_manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"wrote {out_npy} shape={matrix.shape}")
    print(f"activated {active_npy}")


if __name__ == "__main__":
    main()
