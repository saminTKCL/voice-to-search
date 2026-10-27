from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Optional

from backend.engine.outfit_retrieve import ItemCandidates
from backend.engine.session import SessionState


FAILURE_STAGES = (
    "no_eligible_for_role",
    "all_rejected_by_product_judge",
    "no_compatible_combination",
    "budget_blocks_combinations",
    "soft_preference_overconstrained",
    "unsupported_requirement",
)


@dataclass
class SearchDiagnosis:
    stage: Optional[str] = None
    details: dict[str, Any] = field(default_factory=dict)
    fingerprint: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "details": dict(self.details),
            "fingerprint": self.fingerprint,
        }


def search_fingerprint(session: SessionState, extra: Optional[dict] = None) -> str:
    """
    Include soft prefs and effective visual description so removing color
    changes the fingerprint even when hard catalog filters are unchanged.
    """
    item_soft = [
        {
            "item_id": it.item_id,
            "garment": it.garment,
            "color": it.color,
            "style": it.style,
            "eligible_categories": it.eligible_categories,
        }
        for it in session.outfit_items
    ]
    payload = {
        "mode": session.recommendation_mode,
        "audience": session.scalar("audience"),
        "occasion": session.scalar("occasion"),
        "budget_max": session.scalar("budget_max"),
        "color": session.scalar("color"),
        "style": session.scalar("style"),
        "garment": session.scalar("garment"),
        "requested_garment": session.requested_garment,
        "eligible_categories": session.scalar("eligible_categories"),
        "visual_notes": session.scalar("visual_notes"),
        "visual_search_description": getattr(session, "last_visual_search_description", None),
        "search_interpretation": session.search_interpretation,
        "items": item_soft,
        "excluded_ids": list(session.excluded_ids),
        "extra": extra or {},
    }
    blob = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def diagnose_outfit_failure(
    item_candidates: list[ItemCandidates],
    assemble_failure: Optional[str],
    *,
    had_combinations: bool,
    strong_combo_count: int,
) -> SearchDiagnosis:
    details: dict[str, Any] = {
        "per_item": [
            {
                "item_id": ic.item_id,
                "role": ic.role,
                "eligible_count": ic.eligible_count,
                "retrieved": len(ic.retrieved),
                "strong": len(ic.strong),
                "failure": ic.failure,
            }
            for ic in item_candidates
        ],
        "had_combinations": had_combinations,
        "strong_combo_count": strong_combo_count,
    }

    for ic in item_candidates:
        if ic.failure == "no_eligible_for_role":
            return SearchDiagnosis(stage="no_eligible_for_role", details=details)
    for ic in item_candidates:
        if ic.failure == "all_rejected_by_product_judge":
            return SearchDiagnosis(stage="all_rejected_by_product_judge", details=details)

    if assemble_failure:
        return SearchDiagnosis(stage=assemble_failure, details=details)

    if had_combinations and strong_combo_count == 0:
        return SearchDiagnosis(stage="no_compatible_combination", details=details)

    return SearchDiagnosis(stage="no_compatible_combination", details=details)


def diagnose_single_failure(
    *,
    eligible_count: int,
    retrieved_count: int,
    strong_count: int,
) -> SearchDiagnosis:
    if eligible_count == 0:
        return SearchDiagnosis(stage="no_eligible_for_role", details={"eligible_count": 0})
    if retrieved_count == 0:
        return SearchDiagnosis(stage="no_eligible_for_role", details={"retrieved": 0})
    if strong_count == 0:
        return SearchDiagnosis(
            stage="all_rejected_by_product_judge",
            details={"retrieved": retrieved_count, "strong": 0},
        )
    return SearchDiagnosis(stage=None, details={})
