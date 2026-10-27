#!/usr/bin/env python3
"""
Diagnostic + post-fix replay for outfit composition / recovery.

Baseline turns (date → shirt+pant → casual → sure → yes).
Writes: outfit_recovery_live_replay.json
"""
from __future__ import annotations

import json
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.engine.catalog import load_catalog
from backend.engine import judge_vision
from backend.engine.judge_vision import JudgedProduct, judge_candidates as _orig_judge
from backend.engine.pipeline import RecommendationService
from backend.engine.session import SessionStore
from backend.engine.eligibility import constraints_from_session

OUT_PATH = ROOT / "outfit_recovery_live_replay.json"

PRIMARY_TURNS = [
    "kalk ekta date ase amar, ki porbo?",
    "some menswear suggestions",
    "give me a shirt and a pant",
    "casual",
    "sure",
    "yes",
]

GENERALIZATION = [
    {
        "id": "hoodie_jeans",
        "turns": ["casual hoodie and jeans for men under 4000"],
        "notes": "Unseen combo + total budget",
    },
    {
        "id": "item_specific_correction",
        "turns": [
            "I need a shirt and pants for office",
            "men",
            "make the pants darker",
        ],
        "notes": "Item-scoped correction by item_id",
    },
    {
        "id": "polo_replace_shirt",
        "turns": [
            "shirt and trousers for a dinner",
            "menswear",
            "actually replace the shirt with a polo",
        ],
        "notes": "Replace one outfit item only",
    },
]

_JUDGE_CAPTURE: list[dict[str, Any]] = []


def _capturing_judge(candidates, session, visual_search_description, shopper_message, limit=None):
    judged: list[JudgedProduct] = _orig_judge(
        candidates, session, visual_search_description, shopper_message, limit=limit
    )
    fits: dict[str, int] = {}
    for j in judged:
        fits[j.fit] = fits.get(j.fit, 0) + 1
    _JUDGE_CAPTURE.append(
        {
            "shopper_message": shopper_message,
            "visual_search_description": visual_search_description,
            "fit_counts": fits,
            "judgments": [
                {
                    "productId": j.product.product_id,
                    "title": j.product.title,
                    "category": j.product.category,
                    "fit": j.fit,
                    "reason": j.reason,
                    "retrieval_score": j.retrieval_score,
                }
                for j in judged
            ],
        }
    )
    return judged


def _label_failure(turn: dict[str, Any]) -> str | None:
    """Heuristic label for baseline single-item failures."""
    if turn.get("products") or (turn.get("outfits") or []):
        outfits = turn.get("outfits") or []
        if any(o.get("completeness") == "complete" for o in outfits):
            return None
        if outfits:
            return "partial_or_incomplete_outfit"
    st = turn.get("shopping_state") or {}
    g = (st.get("slots") or {}).get("garment") or {}
    el = ((st.get("slots") or {}).get("eligible_categories") or {}).get("value")
    items = st.get("outfit_items") or []
    mode = st.get("recommendation_mode")
    action = turn.get("action")
    if mode == "outfit" and items:
        return turn.get("failure_stage") or "outfit_path_no_complete"
    if action == "ask":
        return "clarification"
    if g.get("status") == "ambiguous" and el and len(el) > 1:
        cats = {str(c).lower() for c in el}
        if any("shirt" in c for c in cats) and any(
            x in c for c in cats for x in ("pant", "trouser", "jean")
        ):
            return "ambiguous_union_shirt_and_bottom"
    if g.get("status") == "known" and g.get("value"):
        val = str(g["value"]).lower()
        if " and " in val or ("shirt" in val and "pant" in val):
            return "unmapped_compound_garment"
    if not turn.get("products") and action == "search":
        j = turn.get("vision_judge")
        if j and j.get("fit_counts", {}).get("strong", 0) == 0:
            return "no_strong_after_single_pool_judge"
        return "empty_search"
    if action in {"search", "chat"} and not turn.get("products"):
        if "relax" in (turn.get("assistant_message") or "").lower() or "শর্ত" in (
            turn.get("assistant_message") or ""
        ):
            return "prose_only_recovery_invite"
    return None


def run_session(service: RecommendationService, turns: list[str], label: str) -> dict[str, Any]:
    sid = str(uuid.uuid4())
    rows = []
    for i, msg in enumerate(turns, 1):
        before = len(_JUDGE_CAPTURE)
        result = service.recommend(msg, sid)
        sid = result["session_id"]
        judges = _JUDGE_CAPTURE[before:]
        session = result.get("session") or {}
        constraints = None
        try:
            from backend.engine.session import SessionState

            # lightweight constraint snapshot from returned session via service
            st = service.sessions.get(sid)
            if st is not None:
                c = constraints_from_session(st, service.catalog)
                constraints = {
                    "audience": c.audience,
                    "budget_max": c.budget_max,
                    "allowed_categories": c.allowed_categories,
                    "garment_filter_active": c.garment_filter_active,
                }
        except Exception as exc:
            constraints = {"error": str(exc)}

        row = {
            "turn": i,
            "user_message": msg,
            "assistant_message": result.get("message"),
            "action": result.get("action"),
            "visual_search_description": result.get("visual_search_description"),
            "shopping_state": session,
            "constraints": constraints,
            "products": result.get("products") or [],
            "outfits": result.get("outfits") or [],
            "failure_stage": result.get("failure_stage"),
            "pending_offer": (session or {}).get("pending_offer"),
            "vision_judge": judges[-1] if judges else None,
            "vision_judge_calls_this_turn": len(judges),
        }
        row["failure_label"] = _label_failure(row)
        rows.append(row)
        print(
            f"[{label}] T{i} action={row['action']} n={len(row['products'])} "
            f"label={row['failure_label']} stage={row.get('failure_stage')}"
        )
    return {"session_id": sid, "label": label, "turns": rows}


def main() -> None:
    global _JUDGE_CAPTURE
    judge_vision.judge_candidates = _capturing_judge
    import backend.engine.pipeline as pipeline_mod

    pipeline_mod.judge_candidates = _capturing_judge

    catalog = load_catalog()
    if catalog.embeddings is None:
        raise SystemExit("visual index missing")
    service = RecommendationService(catalog, SessionStore())

    print("=== PRIMARY date/shirt+pant recovery ===")
    _JUDGE_CAPTURE.clear()
    primary = run_session(service, PRIMARY_TURNS, "date_shirt_pant_recovery")

    print("=== GENERALIZATION ===")
    gen = []
    for spec in GENERALIZATION:
        _JUDGE_CAPTURE.clear()
        row = run_session(service, spec["turns"], spec["id"])
        row["notes"] = spec["notes"]
        gen.append(row)

    labels = [t.get("failure_label") for t in primary["turns"] if t.get("failure_label")]
    payload = {
        "captured_at": datetime.now(timezone.utc).isoformat(),
        "encoder": catalog.encoder_name,
        "catalog_size": len(catalog),
        "primary_failure_labels": labels,
        "diagnosis_note": (
            "Labels are heuristic. After outfit mode ships, failure_stage from the "
            "pipeline is authoritative."
        ),
        "primary_session": primary,
        "generalization_sessions": gen,
    }
    OUT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {OUT_PATH}")
    print("primary labels:", labels)


if __name__ == "__main__":
    main()
