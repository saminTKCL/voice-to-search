#!/usr/bin/env python3
"""Conditionally activate a validated index snapshot (or roll back to baseline)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.engine.index_snapshot import (  # noqa: E402
    activate_snapshot,
    resolve_active_snapshot_name,
    validate_snapshot,
    SnapshotPaths,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("name", help="Snapshot name, e.g. aarong_stage_a or baseline")
    parser.add_argument(
        "--gates-file",
        type=Path,
        help="Optional JSON with {\"pass\": true/false} from paired eval",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Activate even if gates-file says fail (still validates snapshot)",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    paths = SnapshotPaths.for_name(args.name)
    result = validate_snapshot(paths)
    print(json.dumps({"validate_ok": result.ok, "errors": result.errors, "warnings": result.warnings}, indent=2))
    if not result.ok:
        print("Refusing activate: snapshot invalid; active unchanged "
              f"(current={resolve_active_snapshot_name()})")
        raise SystemExit(1)

    if args.gates_file and args.gates_file.exists():
        gates = json.loads(args.gates_file.read_text(encoding="utf-8"))
        if not gates.get("pass") and not args.force:
            print(
                "Quality gates failed — keeping active on "
                f"{resolve_active_snapshot_name() or 'unset'} (baseline restorable)"
            )
            raise SystemExit(2)

    if args.dry_run:
        print(f"dry-run: would activate {args.name}")
        return

    activate_snapshot(args.name, validate=True)
    print(f"active -> {args.name}")


if __name__ == "__main__":
    main()
