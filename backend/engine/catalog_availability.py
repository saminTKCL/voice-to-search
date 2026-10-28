from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from backend.engine.catalog import CatalogIndex
from backend.engine.category_resolver import (
    equivalent_categories_from_relationships,
    normalize_category_key,
    resolve_to_catalog_categories,
)
from backend.engine.eligibility import Constraints, count_eligible, is_eligible
from backend.engine.session import SessionState, SlotValue

logger = logging.getLogger(__name__)

RESOLUTION_STATUSES = {
    "verified_match",
    "possible_match",
    "alternative_only",
    "no_verified_match",
    "verification_failed",
}

# Cache: key → resolution dict
_RESOLUTION_CACHE: dict[str, dict[str, Any]] = {}


@dataclass
class AuthorizedAlternative:
    offer_id: str
    original_requirement: str
    proposed_alternative: str
    status: str = "pending"  # pending|accepted|rejected|consumed
    goal_id: Optional[str] = None
    item_id: Optional[str] = None
    state_version: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "offer_id": self.offer_id,
            "goal_id": self.goal_id,
            "item_id": self.item_id,
            "original_requirement": self.original_requirement,
            "proposed_alternative": self.proposed_alternative,
            "status": self.status,
            "state_version": self.state_version,
        }

    @classmethod
    def from_dict(cls, data: Any) -> Optional["AuthorizedAlternative"]:
        if not isinstance(data, dict) or not data.get("offer_id"):
            return None
        return cls(
            offer_id=str(data["offer_id"]),
            original_requirement=str(data.get("original_requirement") or ""),
            proposed_alternative=str(data.get("proposed_alternative") or ""),
            status=str(data.get("status") or "pending"),
            goal_id=data.get("goal_id"),
            item_id=data.get("item_id"),
            state_version=int(data.get("state_version") or 0),
        )


def _catalog_fp(catalog: CatalogIndex) -> str:
    cats = "|".join(sorted(catalog.categories or []))
    n = len(catalog.products or [])
    return hashlib.sha256(f"{cats}|{n}".encode()).hexdigest()[:16]


def _cache_key(
    catalog: CatalogIndex,
    requested: str,
    broader: list[str],
    budget: Any,
    audience: Any,
    item_id: Optional[str],
) -> str:
    raw = "|".join(
        [
            _catalog_fp(catalog),
            normalize_category_key(requested),
            ",".join(sorted(broader)),
            str(budget),
            str(audience),
            item_id or "",
        ]
    )
    return hashlib.sha256(raw.encode()).hexdigest()[:24]


def ensure_requested_garment(
    session: SessionState,
    uttered: Optional[str] = None,
    *,
    force: bool = False,
) -> Optional[str]:
    """
    Authoritative shopper request.
    force=True on explicit new garment / goal replace (stop sticky-once across goals).
    Does not treat unauthorized parent remaps as the request (see demote_*).
    """
    if uttered and str(uttered).strip():
        new_val = str(uttered).strip()
        if force or not session.requested_garment:
            if session.requested_garment and session.requested_garment != new_val:
                # Preference-affecting requirement change
                goal = session.shopping_goal
                if goal is not None and hasattr(goal, "bump_preference_revision"):
                    goal.bump_preference_revision()
            session.requested_garment = new_val
        elif normalize_category_key(session.requested_garment) != normalize_category_key(new_val):
            # Distinct new wording — update (new shopping intent within turn)
            goal = session.shopping_goal
            if goal is not None and hasattr(goal, "bump_preference_revision"):
                goal.bump_preference_revision()
            session.requested_garment = new_val
        return session.requested_garment
    if session.requested_garment:
        return session.requested_garment
    g = session.get("garment")
    if g.status == "known" and g.value:
        session.requested_garment = str(g.value).strip()
        return session.requested_garment
    return None


def demote_unauthorized_garment_remap(
    session: SessionState,
    updates: list[dict[str, Any]],
    catalog_index: dict[str, str],
) -> tuple[list[dict[str, Any]], list[str]]:
    """
    If LLM replaces garment with a different exact catalog label than requested_garment
    without scoped authorization, demote to broader_candidate_categories.
    """
    broader: list[str] = []
    out: list[dict[str, Any]] = []
    requested = session.requested_garment
    auth = session.authorized_alternative
    auth_ok = (
        isinstance(auth, dict)
        and auth.get("status") == "accepted"
        and auth.get("proposed_alternative")
    )

    for u in updates:
        if not isinstance(u, dict):
            out.append(u)
            continue
        if u.get("slot") != "garment" or u.get("operation") not in {"add", "replace"}:
            # Collect explicit broader hints
            if u.get("slot") == "broader_candidate_categories" and isinstance(u.get("value"), list):
                for c in u["value"]:
                    if c and str(c) not in broader:
                        broader.append(str(c))
                continue
            out.append(u)
            continue

        new_val = u.get("value")
        if new_val is None:
            out.append(u)
            continue

        # First time setting request
        if not requested:
            session.requested_garment = str(new_val).strip()
            out.append(u)
            continue

        # Same meaning / same string
        if normalize_category_key(str(new_val)) == normalize_category_key(requested):
            out.append(u)
            continue

        resolved_new = resolve_to_catalog_categories(
            garment_value=str(new_val),
            candidates=None,
            catalog_index=catalog_index,
        ) or []
        resolved_req = resolve_to_catalog_categories(
            garment_value=requested,
            candidates=None,
            catalog_index=catalog_index,
        ) or []

        # Exact equivalent (both resolve to same canonical set)
        if resolved_new and resolved_req and set(resolved_new) == set(resolved_req):
            out.append(u)
            continue

        # Authorized scoped substitute
        if auth_ok and normalize_category_key(str(new_val)) == normalize_category_key(
            str(auth.get("proposed_alternative"))
        ):
            out.append(u)
            continue

        # Unauthorized remap to a catalog parent/other label → exploratory only
        if resolved_new:
            for c in resolved_new:
                if c not in broader:
                    broader.append(c)
            logger.info(
                "Demoted unauthorized garment remap %r → %s (requested=%r)",
                new_val,
                resolved_new,
                requested,
            )
            continue

        # Keep non-catalog garment string as requested (no remap)
        out.append(
            {
                **u,
                "value": requested,
                "status": u.get("status") or "known",
                "source": u.get("source") or "explicit",
            }
        )

    # Also pull from session data field if present on updates list as side channel
    return out, broader


def _base_constraints(session: SessionState, allowed: Optional[list[str]]) -> Constraints:
    return Constraints(
        audience=session.scalar("audience"),
        budget_max=session.scalar("budget_max"),
        brand=session.scalar("brand"),
        exclude_ids=list(session.excluded_ids),
        require_apparel=True,
        allowed_categories=allowed,
        garment_filter_active=allowed is not None,
    )


def resolve_catalog_availability(
    session: SessionState,
    catalog: CatalogIndex,
    *,
    broader_candidates: Optional[list[str]] = None,
    item_id: Optional[str] = None,
    run_visual_probe: bool = False,
    visual_probe_fn: Optional[Callable[..., dict[str, Any]]] = None,
    use_cache: bool = True,
) -> dict[str, Any]:
    """
    Structured catalog resolution. Does not invent availability.
    Visual probe only when relationship is uncertain (possible_match).
    """
    requested = ensure_requested_garment(session)
    if not requested:
        result = {
            "requested_garment": None,
            "status": "no_verified_match",
            "exact_category_exists": False,
            "resolved_categories": [],
            "verified_matching_products": 0,
            "exploratory_categories": [],
            "broader_candidates": [],
            "relationship": "unverified",
            "can_claim_available": False,
            "can_silently_substitute": False,
            "constraint_miss": False,
            "message_key": "no_garment_intent",
        }
        session.last_catalog_resolution = result
        return result

    broader = [str(c) for c in (broader_candidates or []) if c]
    # Filter broader to catalog-existing labels
    present = set(catalog.categories or [])
    broader = [c for c in broader if c in present]

    ck = _cache_key(
        catalog,
        requested,
        broader,
        session.scalar("budget_max"),
        session.scalar("audience"),
        item_id,
    )
    if use_cache and ck in _RESOLUTION_CACHE and not run_visual_probe:
        cached = dict(_RESOLUTION_CACHE[ck])
        session.last_catalog_resolution = cached
        _apply_search_interpretation(session, cached)
        return cached

    exact = resolve_to_catalog_categories(
        garment_value=requested,
        candidates=None,
        catalog_index=catalog.category_index,
    ) or []
    exact_exists = bool(exact)
    rel_label = "exact"
    # Cross-language / synonym: honor understand equivalent proposals (no extra LLM)
    if not exact_exists:
        equiv = equivalent_categories_from_relationships(
            getattr(session, "last_semantic_relationships", None),
            catalog_categories=catalog.categories or [],
            catalog_index=catalog.category_index,
        )
        if equiv:
            exact = list(equiv)
            exact_exists = True
            rel_label = "equivalent"
            session.slots["eligible_categories"] = SlotValue(
                value=list(exact),
                source="inferred",
                status="known",
                candidates=[],
            )

    try:
        if exact_exists:
            c_exact = _base_constraints(session, exact)
            n_exact = count_eligible(catalog, c_exact)
            # Unconstrained-by-budget check for wording
            c_cat_only = Constraints(
                require_apparel=True,
                allowed_categories=exact,
                garment_filter_active=True,
                exclude_ids=list(session.excluded_ids),
            )
            n_cat = count_eligible(catalog, c_cat_only)
            if n_exact > 0:
                result = _ok_verified(requested, exact, n_exact, relationship=rel_label)
            elif n_cat > 0:
                result = {
                    "requested_garment": requested,
                    "status": "no_verified_match",
                    "exact_category_exists": rel_label == "exact",
                    "resolved_categories": exact,
                    "verified_matching_products": 0,
                    "exploratory_categories": exact,
                    "broader_candidates": [],
                    "relationship": rel_label,
                    "can_claim_available": False,
                    "can_silently_substitute": False,
                    "constraint_miss": True,
                    "message_key": "constraint_miss",
                }
            else:
                result = {
                    "requested_garment": requested,
                    "status": "no_verified_match",
                    "exact_category_exists": rel_label == "exact",
                    "resolved_categories": exact,
                    "verified_matching_products": 0,
                    "exploratory_categories": [],
                    "broader_candidates": broader,
                    "relationship": rel_label,
                    "can_claim_available": False,
                    "can_silently_substitute": False,
                    "constraint_miss": False,
                    "message_key": "no_verified_match",
                }
        else:
            # No exact category — exploratory broader labels
            exploratory = list(broader)
            n_explore = 0
            if exploratory:
                c_ex = _base_constraints(session, exploratory)
                n_explore = count_eligible(catalog, c_ex)

            if n_explore > 0:
                result = {
                    "requested_garment": requested,
                    "status": "possible_match",
                    "exact_category_exists": False,
                    "resolved_categories": [],
                    "verified_matching_products": 0,
                    "exploratory_categories": exploratory,
                    "broader_candidates": exploratory,
                    "relationship": "possible_subtype",
                    "can_claim_available": False,
                    "can_silently_substitute": False,
                    "constraint_miss": False,
                    "message_key": "possible_match",
                }
                if run_visual_probe and visual_probe_fn is not None:
                    try:
                        probe = visual_probe_fn(
                            session=session,
                            catalog=catalog,
                            requested_garment=requested,
                            exploratory_categories=exploratory,
                        )
                        result = _merge_probe(result, probe)
                    except Exception as exc:
                        logger.warning("visual subtype probe failed: %s", exc)
                        result["status"] = "verification_failed"
                        result["message_key"] = "verification_failed"
            elif broader:
                # Broader labels proposed but zero eligible under constraints
                c_loose = Constraints(
                    require_apparel=True,
                    allowed_categories=broader,
                    garment_filter_active=True,
                )
                n_loose = count_eligible(catalog, c_loose)
                if n_loose > 0:
                    result = {
                        "requested_garment": requested,
                        "status": "alternative_only",
                        "exact_category_exists": False,
                        "resolved_categories": [],
                        "verified_matching_products": 0,
                        "exploratory_categories": [],
                        "broader_candidates": broader,
                        "relationship": "alternative",
                        "can_claim_available": False,
                        "can_silently_substitute": False,
                        "constraint_miss": True,
                        "message_key": "alternative_only",
                    }
                else:
                    result = {
                        "requested_garment": requested,
                        "status": "no_verified_match",
                        "exact_category_exists": False,
                        "resolved_categories": [],
                        "verified_matching_products": 0,
                        "exploratory_categories": [],
                        "broader_candidates": broader,
                        "relationship": "unverified",
                        "can_claim_available": False,
                        "can_silently_substitute": False,
                        "constraint_miss": False,
                        "message_key": "no_verified_match",
                    }
            else:
                result = {
                    "requested_garment": requested,
                    "status": "no_verified_match",
                    "exact_category_exists": False,
                    "resolved_categories": [],
                    "verified_matching_products": 0,
                    "exploratory_categories": [],
                    "broader_candidates": [],
                    "relationship": "unverified",
                    "can_claim_available": False,
                    "can_silently_substitute": False,
                    "constraint_miss": False,
                    "message_key": "no_verified_match",
                }
    except Exception as exc:
        logger.warning("catalog availability resolve failed: %s", exc)
        result = {
            "requested_garment": requested,
            "status": "verification_failed",
            "exact_category_exists": exact_exists,
            "resolved_categories": exact,
            "verified_matching_products": 0,
            "exploratory_categories": [],
            "broader_candidates": broader,
            "relationship": "unverified",
            "can_claim_available": False,
            "can_silently_substitute": False,
            "constraint_miss": False,
            "message_key": "verification_failed",
        }

    result["cache_key"] = ck
    if use_cache:
        _RESOLUTION_CACHE[ck] = dict(result)
    session.last_catalog_resolution = result
    _apply_search_interpretation(session, result)
    return result


def _ok_verified(
    requested: str, categories: list[str], n: int, *, relationship: str
) -> dict[str, Any]:
    return {
        "requested_garment": requested,
        "status": "verified_match",
        "exact_category_exists": relationship == "exact",
        "resolved_categories": list(categories),
        "verified_matching_products": n,
        "exploratory_categories": list(categories),
        "broader_candidates": [],
        "relationship": relationship,
        "can_claim_available": True,
        "can_silently_substitute": False,
        "constraint_miss": False,
        "message_key": "verified_match",
    }


def _merge_probe(base: dict[str, Any], probe: dict[str, Any]) -> dict[str, Any]:
    """
    probe: {
      supported_match_count, alternative_count, uncertain_count,
      relationship_outcome: match|alternative|uncertain|failed
    }
    """
    out = dict(base)
    outcome = str(probe.get("relationship_outcome") or "uncertain")
    supported = int(probe.get("supported_match_count") or 0)
    alternatives = int(probe.get("alternative_count") or 0)
    if outcome == "failed":
        out["status"] = "verification_failed"
        out["message_key"] = "verification_failed"
        out["can_claim_available"] = False
        return out
    if supported > 0 and outcome == "match":
        out["status"] = "verified_match"
        out["verified_matching_products"] = supported
        out["can_claim_available"] = True
        out["relationship"] = "possible_subtype"
        out["message_key"] = "verified_match"
        # Keep requested_garment; exploratory categories stay for search
        return out
    if alternatives > 0 or outcome == "alternative":
        out["status"] = "alternative_only"
        out["relationship"] = "alternative"
        out["can_claim_available"] = False
        out["message_key"] = "alternative_only"
        return out
    out["status"] = "no_verified_match"
    out["message_key"] = "no_verified_match"
    out["can_claim_available"] = False
    return out


def _apply_search_interpretation(session: SessionState, result: dict[str, Any]) -> None:
    cats = list(result.get("exploratory_categories") or result.get("resolved_categories") or [])
    session.search_interpretation = {
        "catalog_categories": cats,
        "relationship": result.get("relationship") or "unverified",
        "confidence": result.get("confidence"),
        "status": result.get("status"),
    }


def run_default_visual_subtype_probe(
    *,
    session: SessionState,
    catalog: CatalogIndex,
    requested_garment: str,
    exploratory_categories: list[str],
    encoder=None,
    top_k: int = 6,
) -> dict[str, Any]:
    """
    Reuse retrieve + product judge. Judge must assess whether the image satisfies
    requested_garment (match vs alternative vs uncertain). Not a weaker pipeline.
    """
    from backend.engine.judge_vision import judge_candidates
    from backend.engine.retrieve_visual import retrieve_visual

    constraints = _base_constraints(session, exploratory_categories)
    visual = f"{requested_garment}"
    audience = session.scalar("audience")
    if audience:
        visual = f"{audience} {visual}"
    try:
        ranked = retrieve_visual(
            catalog, visual, constraints, top_k=top_k, encoder=encoder
        )
    except Exception as exc:
        logger.warning("subtype retrieve failed: %s", exc)
        return {
            "relationship_outcome": "failed",
            "supported_match_count": 0,
            "alternative_count": 0,
            "uncertain_count": 0,
        }
    if not ranked:
        return {
            "relationship_outcome": "uncertain",
            "supported_match_count": 0,
            "alternative_count": 0,
            "uncertain_count": 0,
        }

    # Temporarily bias shopper message so judge evaluates the original request
    judged = judge_candidates(
        ranked[:top_k],
        session=session,
        visual_search_description=visual,
        shopper_message=(
            f"Shopper requested specifically: {requested_garment}. "
            f"Judge whether each product image is that garment type (strong=true match), "
            f"a related but different garment (weak), or unclear (reject/unjudged)."
        ),
        limit=top_k,
    )
    supported = sum(1 for j in judged if (j.fit or "").lower() == "strong")
    weak = sum(1 for j in judged if (j.fit or "").lower() == "weak")
    uncertain = sum(1 for j in judged if (j.fit or "").lower() in {"reject", "unjudged", ""})
    if supported > 0:
        outcome = "match"
    elif weak > 0:
        outcome = "alternative"
    else:
        outcome = "uncertain"
    return {
        "relationship_outcome": outcome,
        "supported_match_count": supported,
        "alternative_count": weak,
        "uncertain_count": uncertain,
    }


def availability_blocks_optional_clarify(session: SessionState) -> bool:
    res = session.last_catalog_resolution or {}
    status = res.get("status")
    if status in {
        "possible_match",
        "no_verified_match",
        "verification_failed",
        "alternative_only",
    }:
        return True
    if status == "verified_match" and res.get("can_claim_available"):
        return False
    # Unmapped garment with known request but no resolution yet
    if session.requested_garment and not res:
        return True
    return False


def honest_availability_message(session: SessionState, language: str = "en") -> str:
    """
    Fact-only limitation / uncertainty copy.
    Recovery authorization questions are owned by validated pending_offer.prompt.
    """
    res = session.last_catalog_resolution or {}
    key = res.get("message_key") or res.get("status")
    requested = res.get("requested_garment") or session.requested_garment or "that item"
    bn = language == "bn"

    if key == "constraint_miss":
        if bn:
            return (
                f"'{requested}' ক্যাটাগরিতে জিনিস আছে, কিন্তু আপনার শর্তে মিল পাইনি।"
            )
        return (
            f"I found catalog products in that category, but none match your current "
            f"constraints for {requested}."
        )
    if key == "alternative_only" or res.get("status") == "alternative_only":
        if bn:
            return f"'{requested}' হিসেবে নিশ্চিত মিল পাইনি।"
        return f"I couldn't verify matching products for {requested} in the catalog."
    if key == "verification_failed":
        if bn:
            return "এখনই নিশ্চিত করে বলতে পারছি না—ক্যাটালগ চেক শেষ হয়নি।"
        return (
            "I couldn't reliably verify catalog matches for that request, "
            "so I can't confirm whether matching products are present."
        )
    if key == "possible_match":
        if bn:
            return f"'{requested}' অন্য ক্যাটাগরিতেও থাকতে পারে—একটু চেক করছি।"
        return (
            f"I'm checking whether any catalog products match {requested} "
            f"(they may be listed under a broader category)."
        )
    # no_verified_match and default
    if bn:
        return f"'{requested}' এর মতো যাচাই করা মিল ক্যাটালগে পাইনি।"
    return (
        f"I couldn't find any verified matching {requested} in the current catalog."
    )


def strip_unverified_availability_claims(text: str, can_claim: bool) -> str:
    if can_claim or not text:
        return text
    lower = text.lower()
    banned = [
        "is available",
        "are available",
        "we have",
        "category is available",
        "in stock",
        "আছে আমাদের",
        "ক্যাটাগরি আছে",
        "পাওয়া যাবে",
    ]
    if any(b in lower for b in banned):
        return ""
    return text


def accept_scoped_alternative(
    session: SessionState,
    *,
    offer_id: str,
    proposed_alternative: str,
    item_id: Optional[str] = None,
) -> dict[str, Any]:
    """Record scoped authorization; does not broaden future unrelated garments."""
    original = session.requested_garment or session.scalar("garment") or ""
    goal_id = None
    if session.shopping_goal and hasattr(session.shopping_goal, "goal_id"):
        goal_id = session.shopping_goal.goal_id
    record = AuthorizedAlternative(
        offer_id=offer_id,
        original_requirement=str(original),
        proposed_alternative=str(proposed_alternative),
        status="accepted",
        goal_id=goal_id,
        item_id=item_id,
        state_version=session.state_version,
    )
    session.authorized_alternative = record.to_dict()
    # Apply alternative as searchable garment while preserving original request field
    session.apply_operations(
        [
            {
                "slot": "garment",
                "operation": "replace",
                "value": proposed_alternative,
                "source": "explicit",
                "status": "known",
            }
        ]
    )
    # Keep requested_garment as original for history
    session.requested_garment = str(original) if original else session.requested_garment
    return record.to_dict()


def clear_resolution_cache() -> None:
    _RESOLUTION_CACHE.clear()
