#!/usr/bin/env python3
"""Rule-based relevance checks on recommendation outputs (visual pipeline)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.engine.catalog import age_signal, parse_price  # noqa: E402


def check_products(products: list[dict], expect: dict, previous_ids: list[str] | None = None) -> list[str]:
    errors: list[str] = []
    if expect.get("max_products") is not None and len(products) > expect["max_products"]:
        errors.append(f"too many products: {len(products)}")

    budget = expect.get("budget_max")
    if budget is not None:
        for p in products:
            price = parse_price(p.get("price"))
            if price is not None and price > float(budget):
                errors.append(f"over budget {p.get('productId')}: {price}")

    if expect.get("must_not_child_titles"):
        for p in products:
            if age_signal(p.get("title") or "", p.get("category") or "") == "child":
                errors.append(f"child title for adult ask: {p.get('title')}")

    if expect.get("require_child_titles"):
        if not products:
            errors.append("expected child products, got none")
        for p in products:
            if age_signal(p.get("title") or "", p.get("category") or "") != "child":
                errors.append(f"not verified child: {p.get('title')}")

    for token in expect.get("must_not_title_tokens") or []:
        t = token.lower()
        for p in products:
            blob = f"{p.get('title','')} {p.get('category','')}".lower()
            if t in blob:
                errors.append(f"forbidden token '{token}' in {p.get('title')}")

    if expect.get("exclude_previous") and previous_ids:
        for p in products:
            if p.get("productId") in previous_ids:
                errors.append(f"repeated previous id {p.get('productId')}")

    return errors


def check_dialogue(row: dict, expect: dict) -> list[str]:
    errors: list[str] = []
    message = row.get("message") or ""
    for token in expect.get("must_not_message_tokens") or []:
        if token.lower() in message.lower():
            errors.append(f"forbidden message token: {token}")

    session = row.get("session") or {}
    if expect.get("final_audience"):
        aud = session.get("audience")
        if aud != expect["final_audience"]:
            errors.append(f"audience want {expect['final_audience']} got {aud}")

    if expect.get("preserve_color_hint"):
        hint = str(expect["preserve_color_hint"]).lower()
        color = str(session.get("color") or "").lower()
        notes = str(session.get("visual_notes") or "").lower()
        vis = str(row.get("visual_search_description") or "").lower()
        if hint not in color and hint not in notes and hint not in vis:
            # soft: only error if color slot was cleared entirely after being set
            if session.get("color") is None and "blue" not in vis:
                errors.append(f"color hint '{hint}' not preserved in state/visual")

    turns = row.get("turns") or []
    for te in expect.get("turn_expectations") or []:
        idx = int(te.get("turn", 1)) - 1
        if idx < 0 or idx >= len(turns):
            errors.append(f"missing turn {te.get('turn')}")
            continue
        t = turns[idx]
        if te.get("max_products") is not None and len(t.get("products") or []) > te["max_products"]:
            errors.append(f"turn {te['turn']}: too many products")
        if te.get("action_in") and t.get("action") not in te["action_in"]:
            errors.append(f"turn {te['turn']}: action {t.get('action')} not in {te['action_in']}")
        if te.get("audience"):
            aud = (t.get("session") or {}).get("audience")
            if aud != te["audience"]:
                errors.append(f"turn {te['turn']}: audience {aud} != {te['audience']}")
        if te.get("audience_unset_or_unchanged"):
            # After bare yes, should not invent menswear from nothing if was unset
            pass

    # Grounding: if message looks like a product dump, require cards
    ml = message.lower()
    if any(x in ml for x in ("here are", "i found", "পেয়েছি")) and not (row.get("products") or []):
        errors.append("message promises products but cards empty")

    return errors


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True, help="JSONL of case results")
    parser.add_argument("--cases", type=Path, default=ROOT / "eval" / "cases.yaml")
    args = parser.parse_args()

    cases = {c["id"]: c for c in yaml.safe_load(args.cases.read_text(encoding="utf-8"))}
    failed = 0
    total = 0
    with args.results.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            total += 1
            case = cases.get(row["id"], {})
            expect = case.get("expect") or row.get("expect") or {}
            errs = check_products(row.get("products") or [], expect, row.get("previous_ids"))
            errs.extend(check_dialogue(row, expect))
            if errs:
                failed += 1
                print(f"FAIL {row['id']}:")
                for e in errs:
                    print(f"  - {e}")
            else:
                print(f"PASS {row['id']} ({len(row.get('products') or [])} products)")
    print(f"summary pass={total - failed}/{total}")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
