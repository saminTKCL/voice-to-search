#!/usr/bin/env python3
"""Validate a catalog+embedding snapshot without activating it."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.engine.index_snapshot import SnapshotPaths, validate_snapshot  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    args = parser.parse_args()
    result = validate_snapshot(SnapshotPaths.for_name(args.name))
    print(json.dumps({"ok": result.ok, "errors": result.errors, "warnings": result.warnings}, indent=2))
    raise SystemExit(0 if result.ok else 1)


if __name__ == "__main__":
    main()
