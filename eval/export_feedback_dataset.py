#!/usr/bin/env python3
"""Export Stage-1 feedback evidence as JSONL for offline evaluation.

Preserves original human ratings separately from derived_training_label (null in Stage 1).
Does not fabricate negatives for non-displayed / non-returned candidates.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.engine import feedback_store  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Export feedback dataset JSONL")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=ROOT / "eval" / "feedback_dataset.jsonl",
        help="Output JSONL path",
    )
    parser.add_argument(
        "--displayed-only",
        action="store_true",
        help="Skip exposure rows that were never displayed (recommended for training)",
    )
    args = parser.parse_args()

    feedback_store.init_db()
    rows = feedback_store.export_rows()
    kept = []
    for row in rows:
        stage = row.get("candidate_stage") or {}
        # Never invent negatives for considered-but-not-displayed
        if args.displayed_only:
            if stage.get("pairwise") or stage.get("scope") == "outfit":
                kept.append(row)
            elif not stage.get("displayed"):
                continue
            else:
                kept.append(row)
        else:
            kept.append(row)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as fh:
        for row in kept:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Wrote {len(kept)} rows to {args.output}")


if __name__ == "__main__":
    main()
