#!/usr/bin/env python3
"""
Phase 0 diagnostic trace for shopping goals, pending resolution, and recovery.

Generic fields only — not a control-flow template. Writes JSONL turns for offline diagnosis.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.engine.catalog import load_catalog
from backend.engine.pipeline import RecommendationService
from backend.engine.session import SessionStore


def _item_evidence_snapshot(session) -> list[dict[str, Any]]:
    rows = []
    for it in session.outfit_items:
        ev = it.evidence
        ev_d = ev.to_dict() if ev is not None and hasattr(ev, "to_dict") else (ev or {})
        rows.append(
            {
                "item_id": it.item_id,
                "role": it.role,
                "garment": it.garment,
                "evidence": ev_d,
                "anchor_candidate_ids": list(it.anchor_candidate_ids or []),
            }
        )
    return rows


def trace_turn(service: RecommendationService, session_id: str | None, message: str) -> dict[str, Any]:
    before = None
    if session_id:
        st = service.sessions.get(session_id)
        if st:
            before = {
                "state_version": st.state_version,
                "pending": st.pending_question.to_dict() if st.pending_question else None,
                "goal": st.shopping_goal.to_dict() if st.shopping_goal else None,
                "fingerprint": st.last_search_fingerprint,
            }
    result = service.recommend(message, session_id)
    sid = result["session_id"]
    st = service.sessions.get(sid)
    assert st is not None
    return {
        "ts": datetime.now(timezone.utc).isoformat(),
        "session_id": sid,
        "message": message,
        "before": before,
        "after": {
            "state_version": st.state_version,
            "goal": st.shopping_goal.to_dict() if st.shopping_goal else None,
            "goal_outcome": st.last_goal_outcome,
            "pending": st.pending_question.to_dict() if st.pending_question else None,
            "pending_offer": st.pending_offer.to_dict() if st.pending_offer else None,
            "fingerprint": st.last_search_fingerprint,
            "items": _item_evidence_snapshot(st),
            "product_count": len(result.get("products") or []),
            "outfits": result.get("outfits") or [],
            "reply": result.get("message"),
            "recommendation_id": result.get("recommendation_id"),
            "failure_stage": result.get("failure_stage"),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=ROOT / "eval" / "goal_recovery_trace.jsonl",
    )
    parser.add_argument(
        "--turns",
        nargs="*",
        default=[
            "I need an outfit for a daytime event",
            "men",
            "two pieces: upper and lower garments from the catalog",
            "you can choose the color",
        ],
        help="Generic diagnostic turns (not encoded as product control flow)",
    )
    args = parser.parse_args()

    catalog = load_catalog()
    service = RecommendationService(catalog, SessionStore())
    sid = None
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as fh:
        for msg in args.turns:
            row = trace_turn(service, sid, msg)
            sid = row["session_id"]
            fh.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
    print(f"Wrote {len(args.turns)} turns to {args.output}")


if __name__ == "__main__":
    main()
