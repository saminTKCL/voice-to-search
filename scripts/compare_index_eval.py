#!/usr/bin/env python3
"""Paired baseline vs Stage A evaluation: separate coverage and quality scorecards."""
from __future__ import annotations

import argparse
import json
import sys
import uuid
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import importlib.util  # noqa: E402

from backend.engine.catalog import age_signal, load_catalog  # noqa: E402
from backend.engine.pipeline import RecommendationService  # noqa: E402
from backend.engine.session import SessionStore  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "judge_relevance", ROOT / "eval" / "judge_relevance.py"
)
_judge = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(_judge)
check_dialogue = _judge.check_dialogue
check_products = _judge.check_products


COVERAGE_CASE_IDS = {
    "traditional_panjabi_men",
    "traditional_saree_women",
    "kids_panjabi_bangla",
    "kids_tshirt_banglish",
    "wedding_budget_mens",
}


def _enrich_products_for_eval(products: list[dict], catalog) -> list[dict]:
    """Attach catalog age/audience so child checks are not title-only."""
    out = []
    for p in products:
        row = dict(p)
        prod = catalog.get(p.get("productId") or "")
        if prod is not None:
            row["_age"] = prod.age
            row["_audience"] = prod.audience
            # Prefer catalog age for title-based checks by annotating title when child
            if prod.age == "child" and "kid" not in (row.get("title") or "").lower():
                row["title"] = f"{row.get('title') or ''} (Kids)"
        out.append(row)
    return out


def run_cases(snapshot: str, cases: list[dict]) -> list[dict]:
    catalog = load_catalog(snapshot_name=snapshot)
    if catalog.embeddings is None:
        raise SystemExit(f"No embeddings for snapshot={snapshot}")
    service = RecommendationService(catalog, SessionStore())
    rows = []
    for case in cases:
        sid = str(uuid.uuid4())
        previous_ids: list[str] = []
        last_products: list = []
        turn_rows = []
        result: dict = {}
        for turn in case["turns"]:
            result = service.recommend(turn, sid)
            sid = result["session_id"]
            if last_products:
                previous_ids = [p["productId"] for p in last_products]
            last_products = _enrich_products_for_eval(result.get("products") or [], catalog)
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
        rows.append(
            {
                "id": case["id"],
                "snapshot": snapshot,
                "products": last_products,
                "previous_ids": previous_ids,
                "message": result.get("message"),
                "visual_search_description": result.get("visual_search_description"),
                "session": result.get("session"),
                "action": result.get("action"),
                "turns": turn_rows,
                "expect": case.get("expect") or {},
            }
        )
    return rows


def quality_errors(row: dict) -> list[str]:
    expect = row.get("expect") or {}
    errors = check_products(row.get("products") or [], expect, row.get("previous_ids") or [])
    errors.extend(check_dialogue(row, expect))
    return errors


def coverage_signal(row: dict) -> dict:
    products = row.get("products") or []
    expect = row.get("expect") or {}
    fulfilled = bool(products) or expect.get("max_products") == 0
    # Honest miss counts as fulfilled for absent-catalog cases
    if expect.get("max_products") == 0:
        fulfilled = len(products) == 0
    return {
        "id": row["id"],
        "n_products": len(products),
        "fulfilled": fulfilled,
        "action": row.get("action"),
        "categories": sorted({p.get("category") or "" for p in products}),
        "audiences_inferred": [
            age_signal(p.get("title") or "", p.get("category") or "") for p in products
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", type=Path, default=ROOT / "eval" / "cases.yaml")
    parser.add_argument("--baseline", default="baseline")
    parser.add_argument("--candidate", default="aarong_stage_a")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "eval" / "paired_index",
    )
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--skip-llm", action="store_true", help="Unused placeholder")
    args = parser.parse_args()

    cases = yaml.safe_load(args.cases.read_text(encoding="utf-8"))
    if args.limit:
        cases = cases[: args.limit]
    args.out_dir.mkdir(parents=True, exist_ok=True)

    base_rows = run_cases(args.baseline, cases)
    cand_rows = run_cases(args.candidate, cases)

    base_by_id = {r["id"]: r for r in base_rows}
    cand_by_id = {r["id"]: r for r in cand_rows}

    def _is_hard_constraint_error(msg: str) -> bool:
        m = msg.lower()
        needles = (
            "child title",
            "not verified child",
            "over budget",
            "forbidden token",
            "too many products",
            "repeated previous",
            "expected child products",
        )
        return any(n in m for n in needles)

    quality = []
    coverage = []
    photo_review = []

    for case in cases:
        cid = case["id"]
        b = base_by_id[cid]
        c = cand_by_id[cid]
        b_err = quality_errors(b)
        c_err = quality_errors(c)
        quality.append(
            {
                "id": cid,
                "baseline_errors": b_err,
                "stage_a_errors": c_err,
                "regressed": bool(c_err) and not b_err,
                "hard_constraint_regression": any(_is_hard_constraint_error(e) for e in c_err)
                and not any(_is_hard_constraint_error(e) for e in b_err),
                "still_failing": bool(c_err) and bool(b_err),
                "improved": bool(b_err) and not c_err,
            }
        )
        coverage.append(
            {
                "id": cid,
                "is_coverage_focus": cid in COVERAGE_CASE_IDS,
                "baseline": coverage_signal(b),
                "stage_a": coverage_signal(c),
                "coverage_gain": coverage_signal(c)["fulfilled"]
                and not coverage_signal(b)["fulfilled"],
            }
        )
        # Paired photo-review checklist entries for failures + sample successes
        if c_err or cid in COVERAGE_CASE_IDS:
            photo_review.append(
                {
                    "id": cid,
                    "review_required": True,
                    "baseline_product_ids": [p.get("productId") for p in b.get("products") or []],
                    "stage_a_product_ids": [p.get("productId") for p in c.get("products") or []],
                    "baseline_titles": [p.get("title") for p in b.get("products") or []],
                    "stage_a_titles": [p.get("title") for p in c.get("products") or []],
                    "stage_a_image_urls": [p.get("imageUrl") for p in c.get("products") or []],
                    "notes": "Inspect actual photographs before treating coverage as quality.",
                }
            )

    hard_regressions = [q for q in quality if q.get("hard_constraint_regression")]
    any_regression = [q for q in quality if q["regressed"]]
    # Activate only when Stage A introduces no new hard-constraint failures.
    # Shared soft dialogue flakiness (both sides fail) does not block.
    hard_fail = bool(hard_regressions)
    gates = {
        "pass": not hard_fail,
        "hard_fail": hard_fail,
        "quality_regressions": any_regression,
        "hard_constraint_regressions": hard_regressions,
        "coverage_gains": [c for c in coverage if c["coverage_gain"]],
        "baseline_snapshot": args.baseline,
        "candidate_snapshot": args.candidate,
        "note": "pass=no new hard-constraint regressions vs baseline; photo review still required",
    }

    (args.out_dir / "baseline_results.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in base_rows) + "\n",
        encoding="utf-8",
    )
    (args.out_dir / "stage_a_results.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in cand_rows) + "\n",
        encoding="utf-8",
    )
    (args.out_dir / "quality_scorecard.json").write_text(
        json.dumps(quality, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (args.out_dir / "coverage_scorecard.json").write_text(
        json.dumps(coverage, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (args.out_dir / "photo_review_checklist.json").write_text(
        json.dumps(photo_review, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    gates_path = args.out_dir / "gates.json"
    gates_path.write_text(json.dumps(gates, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(gates, indent=2))
    print(f"wrote {args.out_dir}")
    raise SystemExit(0 if gates["pass"] else 1)


if __name__ == "__main__":
    main()
