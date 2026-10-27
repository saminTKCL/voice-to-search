#!/usr/bin/env python3
"""Compare FashionSigLIP vs SigLIP2 on held-out visual queries against this catalog."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend import config  # noqa: E402
from backend.engine.visual_encoder import VisualEncoder  # noqa: E402

DEFAULT_QUERIES = [
    {
        "id": "dark_blue_casual_shirt",
        "text": "Dark blue understated casual shirt, minimal decoration, relaxed everyday look",
        "prefer_title_tokens": ["shirt"],
        "avoid_title_tokens": ["night wear", "pajama", "kids", "boy", "girl"],
    },
    {
        "id": "night_out",
        "text": "Stylish adult outfit for a social evening night out, fashionable not sleepwear",
        "prefer_title_tokens": [],
        "avoid_title_tokens": ["night wear", "pajama", "sleep", "(2-", "(3-", "(4-", "(5-", "(6-"],
    },
    {
        "id": "simple_office",
        "text": "Simple professional office clothing, understated formal or smart casual",
        "prefer_title_tokens": [],
        "avoid_title_tokens": ["kids", "boy", "girl"],
    },
    {
        "id": "traditional_mens",
        "text": "Traditional menswear panjabi or kurta, elegant understated festive look",
        "prefer_title_tokens": ["panjabi", "kurta", "punjabi"],
        "avoid_title_tokens": ["kids", "boy"],
    },
]


def load_index(encoder: str):
    npy = config.VISUAL_INDEX_DIR / f"image_embeddings_{encoder}.npy"
    man = config.VISUAL_INDEX_DIR / f"manifest_{encoder}.json"
    if not npy.exists():
        # fall back to active if encoder matches
        npy = config.EMBEDDINGS_PATH
        man = config.MANIFEST_PATH
    if not npy.exists() or not man.exists():
        raise FileNotFoundError(f"Missing index for {encoder}: {npy}")
    embeddings = np.load(npy)
    manifest = json.loads(man.read_text(encoding="utf-8"))
    return embeddings, manifest


def score_query(embeddings, product_ids, titles, text_vec, prefer, avoid, k=20):
    scores = embeddings @ text_vec
    order = np.argsort(-scores)[:k]
    hits = 0
    avoids = 0
    for idx in order:
        title = titles[int(idx)].lower()
        if prefer and any(t in title for t in prefer):
            hits += 1
        if avoid and any(t in title for t in avoid):
            avoids += 1
    return {"prefer_hits_top20": hits, "avoid_hits_top20": avoids, "score_top1": float(scores[order[0]])}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--queries", type=Path, default=ROOT / "eval" / "visual_queries.yaml")
    parser.add_argument("--encoders", nargs="+", default=["fashion_siglip", "siglip2"])
    args = parser.parse_args()

    if args.queries.exists():
        queries = yaml.safe_load(args.queries.read_text(encoding="utf-8"))
    else:
        queries = DEFAULT_QUERIES

    # titles by product id from catalog
    title_by_id = {}
    with config.CATALOG_PATH.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            title_by_id[row["productId"]] = row.get("title") or ""

    report = {}
    for enc in args.encoders:
        try:
            embeddings, manifest = load_index(enc)
        except FileNotFoundError as exc:
            print(exc)
            continue
        ids = manifest["product_ids"]
        titles = [title_by_id.get(pid, "") for pid in ids]
        encoder = VisualEncoder(encoder_key=enc)
        encoder.load()
        enc_scores = []
        for q in queries:
            vec = encoder.encode_texts([q["text"]])[0]
            s = score_query(
                embeddings,
                ids,
                titles,
                vec.astype(np.float32),
                [t.lower() for t in q.get("prefer_title_tokens") or []],
                [t.lower() for t in q.get("avoid_title_tokens") or []],
            )
            s["id"] = q["id"]
            enc_scores.append(s)
        report[enc] = enc_scores
        prefer_total = sum(x["prefer_hits_top20"] for x in enc_scores)
        avoid_total = sum(x["avoid_hits_top20"] for x in enc_scores)
        print(f"{enc}: prefer_hits={prefer_total} avoid_hits={avoid_total} (lower avoid better)")

    out = config.VISUAL_INDEX_DIR / "encoder_benchmark.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {out}")

    # Pick default: maximize prefer - avoid
    best = None
    best_score = None
    for enc, scores in report.items():
        val = sum(s["prefer_hits_top20"] - s["avoid_hits_top20"] for s in scores)
        if best is None or val > best_score:
            best, best_score = enc, val
    if best:
        print(f"recommended_default_encoder={best} score={best_score}")
        # Activate best embeddings if dedicated file exists
        src_npy = config.VISUAL_INDEX_DIR / f"image_embeddings_{best}.npy"
        src_man = config.VISUAL_INDEX_DIR / f"manifest_{best}.json"
        if src_npy.exists() and src_man.exists():
            import shutil

            shutil.copy2(src_npy, config.EMBEDDINGS_PATH)
            shutil.copy2(src_man, config.MANIFEST_PATH)
            print(f"activated {best} as default visual index")


if __name__ == "__main__":
    main()
