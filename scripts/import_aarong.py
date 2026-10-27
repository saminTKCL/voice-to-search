#!/usr/bin/env python3
"""Phase 1: classify full Aarong inventory, then floored stratified net-new sample."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend import config  # noqa: E402
from backend.engine.aarong_import import (  # noqa: E402
    DEFAULT_AARONG_CSV,
    DEFAULT_AARONG_DB,
    DEFAULT_SHUVO_ROOT,
    classify_aarong_inventory,
    classified_to_dict,
    load_crawl_identity,
    merge_stage_a_catalog,
    stratified_sample_net_new,
)
from backend.engine.index_snapshot import write_catalog_rows  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, default=DEFAULT_AARONG_CSV)
    parser.add_argument("--shuvo-root", type=Path, default=DEFAULT_SHUVO_ROOT)
    parser.add_argument("--db", type=Path, default=DEFAULT_AARONG_DB)
    parser.add_argument("--crawl", type=Path, default=config.CATALOG_PATH)
    parser.add_argument("--sample-size", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=config.DATA_DIR / "import_reports",
    )
    parser.add_argument(
        "--merged-catalog",
        type=Path,
        default=config.DATA_DIR / "import_reports" / "catalog.stage_a.merged.jsonl",
    )
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    classified, summary = classify_aarong_inventory(
        csv_path=args.csv,
        crawl_catalog_path=args.crawl,
        shuvo_root=args.shuvo_root,
        db_path=args.db,
    )
    sample = stratified_sample_net_new(
        classified, n=args.sample_size, seed=args.seed
    )
    crawl_rows = load_crawl_identity(args.crawl)["rows"]
    merged, merge_report = merge_stage_a_catalog(
        crawl_rows=crawl_rows,
        classified=classified,
        sample=sample,
    )
    write_catalog_rows(args.merged_catalog, merged)

    report = {
        "summary": summary,
        "sample_size_requested": args.sample_size,
        "sample_size_actual": len(sample),
        "seed": args.seed,
        "merge": merge_report,
        "floors_note": "Kids/Men/Women + key garment floors then proportional fill",
        "url_policy": "failed HEAD does not auto-reject; status left unchecked in Stage A",
        "sample_source_ids": [r.source_product_id for r in sample],
    }
    report_path = args.out_dir / "aarong_phase1.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    # Compact classified dump for acceptance / idempotency tests
    classified_path = args.out_dir / "aarong_classified_summary.json"
    classified_path.write_text(
        json.dumps(
            {
                "by_identity": summary["by_identity"],
                "url_overlap_ids": [
                    {"sourceProductId": r.source_product_id, "canonicalProductId": r.canonical_product_id}
                    for r in classified
                    if r.identity == "url_overlap"
                ][:200],
                "sku_suspect": [
                    classified_to_dict(r)
                    for r in classified
                    if r.flags.sku_url_changed
                ][:50],
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print(json.dumps({"summary": summary, "merge": merge_report}, indent=2))
    print(f"wrote {args.merged_catalog}")
    print(f"wrote {report_path}")


if __name__ == "__main__":
    main()
