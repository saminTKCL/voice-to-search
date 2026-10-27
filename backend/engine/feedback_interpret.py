from __future__ import annotations

import json
import logging
from typing import Any, Optional

from backend import config
from backend.engine.openai_client import chat_complete
from backend.engine.session import SessionState

logger = logging.getLogger(__name__)

INTERPRET_PROMPT = """You interpret shopper feedback for Fitting Room into structured shopping-state operations.
A rating is EVIDENCE, not an automatic instruction.

Return ONLY JSON:
{
  "updates": [ { "slot": "...", "operation": "add|replace|remove", "value": ..., "item_id": optional, ... } ],
  "should_refine": false,
  "exclude_product_ids": [],
  "preserve_item_ids": [],
  "reason": "short"
}

Rules:
- Thumbs-up / high rating alone: updates=[], should_refine=false.
- Thumbs-down with NO reasons/comment: updates=[] (or only exclude that product_id), should_refine=false unless request_refinement=true.
- Explanatory feedback (e.g. too formal): emit ops targeting the relevant outfit item_id; exclude the disliked product_id; should_refine=true.
- "Like shirt not pants": preserve shirt item_id; replace/exclude only pants side; should_refine=true.
- Poor outfit rating without blaming a garment: should_refine may be true for reassembly, but do NOT invent which garment failed; do not exclude both products arbitrarily.
- Too expensive: do NOT invent a new hard budget_max number; may set should_refine=true and suggest clarifying budget via a chat-style note in reason; optional remove is wrong.
- Use same slots as converse: outfit_item, excluded_ids, color, style, visual_notes, garment, etc.
- Never create static occasion→product mappings.
"""


def _parse_json(text: str) -> dict[str, Any]:
    text = text.strip()
    if text.startswith("```"):
        lines = [ln for ln in text.splitlines() if not ln.strip().startswith("```")]
        text = "\n".join(lines).strip()
    data = json.loads(text)
    return data if isinstance(data, dict) else {}


def interpret_feedback(
    session: SessionState,
    feedback: dict[str, Any],
    *,
    request_refinement: bool = False,
) -> dict[str, Any]:
    """
    LLM interprets feedback into session ops. Backend must still validate.
    """
    signal = feedback.get("signal_type") or "thumbs"
    rating = feedback.get("rating")
    reasons = feedback.get("reasons") or []
    comment = (feedback.get("comment") or "").strip()
    scope = feedback.get("scope") or "product"

    # Deterministic short-circuit: positive / bare negative without refinement request
    if signal == "thumbs" and rating is not None and int(rating) >= 4 and not reasons and not comment:
        return {
            "updates": [],
            "should_refine": False,
            "exclude_product_ids": [],
            "preserve_item_ids": [],
            "reason": "positive_signal_only",
        }
    if (
        signal == "thumbs"
        and rating is not None
        and int(rating) <= 2
        and not reasons
        and not comment
        and not request_refinement
    ):
        excludes = []
        if feedback.get("product_id"):
            excludes = [feedback["product_id"]]
        return {
            "updates": [],
            "should_refine": False,
            "exclude_product_ids": excludes,
            "preserve_item_ids": [],
            "reason": "negative_without_explanation",
        }
    if scope == "outfit" and not reasons and not comment and not request_refinement:
        if rating is not None and int(rating) <= 2:
            return {
                "updates": [],
                "should_refine": False,
                "exclude_product_ids": [],
                "preserve_item_ids": [],
                "reason": "outfit_negative_no_blame",
            }

    payload = {
        "shopping_state": session.snapshot(),
        "feedback": feedback,
        "request_refinement": request_refinement,
    }
    try:
        response = chat_complete(
            messages=[
                {"role": "system", "content": INTERPRET_PROMPT},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
            max_tokens=700,
            temperature=0.2,
        )
        raw = response.choices[0].message.content or "{}"
        data = _parse_json(raw)
    except Exception as exc:
        logger.warning("feedback interpret failed: %s", exc)
        data = {}

    updates = data.get("updates") if isinstance(data.get("updates"), list) else []
    should_refine = bool(data.get("should_refine")) or request_refinement
    excludes = data.get("exclude_product_ids") or []
    if not isinstance(excludes, list):
        excludes = []
    # Always exclude the explicitly disliked product when negative product feedback
    if scope == "product" and feedback.get("product_id") and rating is not None and int(rating) <= 2:
        if feedback["product_id"] not in excludes:
            excludes.append(feedback["product_id"])

    # Validate: do not invent budget_max from thin air
    safe_updates = []
    for u in updates:
        if not isinstance(u, dict):
            continue
        if u.get("slot") == "budget_max" and u.get("operation") in {"add", "replace"}:
            # Only allow remove, or replace if shopper comment clearly had a number — skip inventing
            if u.get("operation") == "replace" and not comment:
                continue
        # Outfit poor rating: reject ops that exclude multiple products without item targeting
        if scope == "outfit" and u.get("slot") == "excluded_ids" and not reasons and not comment:
            continue
        safe_updates.append(u)

    if excludes:
        safe_updates.append(
            {
                "slot": "excluded_ids",
                "operation": "add",
                "value": excludes,
                "source": "explicit",
            }
        )

    return {
        "updates": safe_updates,
        "should_refine": should_refine and (bool(safe_updates) or request_refinement or bool(reasons or comment)),
        "exclude_product_ids": excludes,
        "preserve_item_ids": data.get("preserve_item_ids") or [],
        "reason": data.get("reason") or "interpreted",
    }
