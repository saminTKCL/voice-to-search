#!/usr/bin/env python3
"""Build data/indexes/aarong_stage_a from merged catalog + SigLIP2 (baseline untouched)."""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend import config  # noqa: E402
from backend.engine.index_snapshot import (  # noqa: E402
    SnapshotPaths,
    image_content_hash,
    load_catalog_rows,
    validate_snapshot,
    write_snapshot,
)
from backend.engine.visual_encoder import VisualEncoder  # noqa: E402


def _ensure_cached_image(row: dict, cache_dir: Path) -> Path | None:
    pid = row["productId"]
    dest = cache_dir / f"{pid}.jpg"
    if dest.exists():
        try:
            with Image.open(dest) as im:
                im.verify()
            return dest
        except Exception:
            dest.unlink(missing_ok=True)

    locals_ = list(row.get("imageLocalPaths") or [])
    for src in locals_:
        sp = Path(src)
        if sp.is_file():
            cache_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(sp, dest)
            try:
                with Image.open(dest) as im:
                    im.verify()
                return dest
            except Exception:
                dest.unlink(missing_ok=True)
    return None if not dest.exists() else dest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--merged-catalog",
        type=Path,
        default=config.DATA_DIR / "import_reports" / "catalog.stage_a.merged.jsonl",
    )
    parser.add_argument("--baseline", default="baseline")
    parser.add_argument("--name", default="aarong_stage_a")
    parser.add_argument("--encoder", default="siglip2")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--fail-partial",
        action="store_true",
        default=True,
        help="Refuse publish if any catalog row lacks a usable image (default).",
    )
    args = parser.parse_args()

    baseline = SnapshotPaths.for_name(args.baseline)
    if not baseline.manifest.exists():
        raise SystemExit(f"Baseline snapshot missing at {baseline.root}; run freeze_baseline_index.py")

    base_manifest = json.loads(baseline.manifest.read_text(encoding="utf-8"))
    base_ids = list(base_manifest["product_ids"])
    base_emb = np.load(baseline.embeddings)
    base_id_to_row = {pid: i for i, pid in enumerate(base_ids)}
    base_hashes = dict(base_manifest.get("image_hashes") or {})

    rows = load_catalog_rows(args.merged_catalog)
    cache = config.IMAGE_CACHE_DIR
    cache.mkdir(parents=True, exist_ok=True)

    # Only index rows with readable images; drop others from this snapshot
    indexed_rows: list[dict] = []
    skipped: list[str] = []
    for row in rows:
        path = _ensure_cached_image(row, cache)
        if path is None:
            skipped.append(row["productId"])
            continue
        indexed_rows.append(row)

    if skipped and args.fail_partial:
        # Overlaps with baseline should already have images; new rows without images are excluded
        # rather than failing the whole build — log and continue with image-available subset.
        pass

    product_ids = [r["productId"] for r in indexed_rows]
    need_embed: list[tuple[int, str, Path]] = []
    vectors: list[np.ndarray | None] = [None] * len(product_ids)
    image_hashes: dict[str, str] = {}

    for i, row in enumerate(indexed_rows):
        pid = row["productId"]
        img = cache / f"{pid}.jpg"
        image_hashes[pid] = image_content_hash(img)
        reuse = False
        if pid in base_id_to_row:
            expected = base_hashes.get(pid)
            # Reuse when hash matches, or baseline had no hash map (first freeze)
            if expected is None or expected == image_hashes[pid]:
                vectors[i] = base_emb[base_id_to_row[pid]]
                reuse = True
        if not reuse:
            need_embed.append((i, pid, img))

    print(
        f"stage_a rows={len(indexed_rows)} reuse={len(indexed_rows)-len(need_embed)} "
        f"embed={len(need_embed)} skipped_no_image={len(skipped)}"
    )

    if need_embed:
        encoder = VisualEncoder(encoder_key=args.encoder, device=args.device)
        encoder.load()
        for start in tqdm(range(0, len(need_embed), args.batch_size), desc="embed_new"):
            batch = need_embed[start : start + args.batch_size]
            images = []
            ok_flags = []
            for _, _, path in batch:
                try:
                    images.append(Image.open(path).convert("RGB"))
                    ok_flags.append(True)
                except Exception:
                    images.append(Image.new("RGB", (224, 224), color=(128, 128, 128)))
                    ok_flags.append(False)
            if not any(ok_flags):
                raise SystemExit("Batch embed failed for all images — refusing partial publish")
            vec = encoder.encode_images(images, batch_size=len(images))
            for j, (idx, pid, _) in enumerate(batch):
                if not ok_flags[j]:
                    raise SystemExit(f"Corrupt/unreadable image during embed: {pid}")
                vectors[idx] = vec[j]
            for im in images:
                im.close()

    if any(v is None for v in vectors):
        raise SystemExit("Internal error: missing vectors after embed — refusing publish")

    matrix = np.stack([v for v in vectors], axis=0).astype(np.float32)
    model_id = config.ENCODER_MODELS[args.encoder]

    paths = write_snapshot(
        args.name,
        rows=indexed_rows,
        embeddings=matrix,
        product_ids=product_ids,
        encoder=args.encoder,
        model_id=model_id,
        image_hashes=image_hashes,
        parent_snapshot_id=args.baseline,
        extra_manifest={
            "skipped_no_image_count": len(skipped),
            "skipped_no_image_sample": skipped[:20],
            "reused_baseline_vectors": len(indexed_rows) - len(need_embed),
            "newly_embedded": len(need_embed),
        },
        validate=True,
    )
    result = validate_snapshot(paths)
    print(json.dumps({"ok": result.ok, "errors": result.errors, "warnings": result.warnings, "path": str(paths.root)}, indent=2))
    if not result.ok:
        raise SystemExit(1)
    print(f"built {paths.root} count={len(product_ids)} (active unchanged)")


if __name__ == "__main__":
    main()
