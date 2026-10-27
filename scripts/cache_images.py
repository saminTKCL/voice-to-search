#!/usr/bin/env python3
"""Download missing product images into data/image-cache/{productId}.jpg."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import httpx
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend import config  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--timeout", type=float, default=20.0)
    args = parser.parse_args()

    cache = config.IMAGE_CACHE_DIR
    cache.mkdir(parents=True, exist_ok=True)

    rows = []
    with config.CATALOG_PATH.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    if args.limit:
        rows = rows[: args.limit]

    missing = []
    for row in rows:
        pid = row["productId"]
        path = cache / f"{pid}.jpg"
        if not path.exists():
            urls = row.get("imageUrls") or []
            if urls:
                missing.append((pid, urls[0], path))

    print(f"catalog={len(rows)} missing={len(missing)} cache={cache}")
    ok = 0
    fail = 0
    with httpx.Client(follow_redirects=True, timeout=args.timeout) as client:
        for pid, url, path in tqdm(missing, desc="download"):
            try:
                r = client.get(url)
                r.raise_for_status()
                path.write_bytes(r.content)
                ok += 1
            except Exception as exc:
                fail += 1
                tqdm.write(f"fail {pid}: {exc}")
            time.sleep(0.02)
    print(f"done ok={ok} fail={fail}")


if __name__ == "__main__":
    main()
