#!/usr/bin/env python3
"""Run conversational eval cases against in-process service."""
from __future__ import annotations

import argparse
import json
import sys
import uuid
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.engine.catalog import load_catalog  # noqa: E402
from backend.engine.pipeline import RecommendationService  # noqa: E402
from backend.engine.session import SessionStore  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", type=Path, default=ROOT / "eval" / "cases.yaml")
    parser.add_argument("--out", type=Path, default=ROOT / "eval" / "results.jsonl")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--only", type=str, default="")
    parser.add_argument(
        "--snapshot",
        type=str,
        default="",
        help="Load data/indexes/<name> instead of active/legacy (e.g. baseline, aarong_stage_a)",
    )
    args = parser.parse_args()

    cases = yaml.safe_load(args.cases.read_text(encoding="utf-8"))
    if args.only:
        cases = [c for c in cases if c["id"] == args.only]
    if args.limit:
        cases = cases[: args.limit]

    catalog = load_catalog(snapshot_name=args.snapshot or None)
    if catalog.embeddings is None:
        raise SystemExit("Visual index missing. Run scripts/embed_images.py or freeze_baseline_index.py first.")

    service = RecommendationService(catalog, SessionStore())
    args.out.parent.mkdir(parents=True, exist_ok=True)

    with args.out.open("w", encoding="utf-8") as out_f:
        for case in cases:
            sid = str(uuid.uuid4())
            previous_ids: list[str] = []
            last_products: list = []
            turn_rows = []
            result = {}
            for turn in case["turns"]:
                result = service.recommend(turn, sid)
                sid = result["session_id"]
                if last_products:
                    previous_ids = [p["productId"] for p in last_products]
                last_products = result.get("products") or []
                turn_rows.append(
                    {
                        "user": turn,
                        "action": result.get("action"),
                        "message": result.get("message"),
                        "products": last_products,
                        "session": result.get("session"),
                        "visual_search_description": result.get("visual_search_description"),
                    }
                )
            row = {
                "id": case["id"],
                "products": last_products,
                "previous_ids": previous_ids,
                "message": result.get("message"),
                "visual_search_description": result.get("visual_search_description"),
                "session": result.get("session"),
                "action": result.get("action"),
                "turns": turn_rows,
                "expect": case.get("expect"),
            }
            out_f.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"ran {case['id']}: action={result.get('action')} n={len(last_products)}")

    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
