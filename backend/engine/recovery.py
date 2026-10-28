from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional

from backend.engine.catalog import CatalogIndex
from backend.engine.category_resolver import resolve_to_catalog_categories
from backend.engine.eligibility import count_eligible
from backend.engine.outfit_assemble import assemble_combinations
from backend.engine.outfit_plan import total_budget
from backend.engine.outfit_retrieve import retrieve_for_items
from backend.engine.outfit_plan import build_item_plans
from backend.engine.search_diagnosis import SearchDiagnosis, search_fingerprint
from backend.engine.session import (
    RECOVERY_HISTORY_MAX,
    OutfitItem,
    PendingOffer,
    PendingQuestion,
    SessionState,
)
from backend.engine.visual_encoder import VisualEncoder

logger = logging.getLogger(__name__)

# Soft preference slots — require retrieve+judge for CF proof (not eligible-only)
_SOFT_PREF_SLOTS = {"color", "style"}
_HARD_FILTER_SLOTS = {"budget_max", "garment", "eligible_categories", "brand", "audience"}
_CF_CACHE: dict[str, dict[str, Any]] = {}
_MAX_CF_CANDIDATES = 4


def _session_lang(session: SessionState) -> str:
    lang = str(session.scalar("language") or "en").lower()
    return "bn" if lang.startswith("bn") else "en"


def recovery_offer_prompt(
    kind: str,
    *,
    language: str = "en",
    role: str = "",
    req: str = "",
    alt: str = "",
    label: str = "",
) -> str:
    """
    Spoken companion CTA for recovery offers — match shopper register.
    bn = colloquial BD Bangla; en = natural short English (not stiff templates).
    """
    bn = language == "bn"
    role = (role or "item").strip() or "item"
    req = (req or "that").strip() or "that"
    alt = (alt or "").strip()
    label = (label or "").strip()

    if kind == "color_remove":
        return (
            "এই কালারে মিল পাইনি—কালার বাদ দিয়ে আবার খুঁজি?"
            if bn
            else "No match in that color — try without the color filter?"
        )
    if kind == "style_remove":
        return (
            "স্টাইল শর্তটা শিথিল করে আবার দেখি?"
            if bn
            else "Want to loosen the style and search again?"
        )
    if kind == "budget_remove":
        return (
            "বাজেটের জন্য আটকে যাচ্ছে মনে হচ্ছে—বাজেট ছাড়া খুঁজব?"
            if bn
            else "Budget might be blocking it — search without that cap?"
        )
    if kind == "complement_add":
        return (
            f"{label}ও সাথে দেখব? বদলে নয়, অ্যাড করে।"
            if bn
            else f"Also look for {label} to go with this (not instead)?"
        )
    if kind == "substitute":
        return (
            f"'{req}' এ মিল পাইনি—'{alt}' দেখি?"
            if bn
            else f"Couldn't verify {req} — try {alt} instead?"
        )
    if kind == "item_color_remove":
        return (
            f"আপনার {role} এর কালার শর্ত খুলে আবার চেষ্টা করি?"
            if bn
            else f"Widen color on your {role} and try again?"
        )
    if kind == "item_style_remove":
        return (
            f"{role} এর স্টাইল শর্ত শিথিল করি?"
            if bn
            else f"Loosen style on your {role} and try again?"
        )
    # default adjust
    return "সার্চ একটু বদলে আবার চেষ্টা করি?" if bn else "Adjust the search and try again?"


@dataclass
class CounterfactualResult:
    change: dict[str, Any]
    prompt: str
    evidence: dict[str, Any]
    improved: bool
    fingerprint_after: str
    recovery_class: str = "constraint_relaxation"
    evidence_gate: dict[str, Any] = field(default_factory=dict)


def json_key(change: dict[str, Any]) -> str:
    import json

    return json.dumps(change, sort_keys=True, default=str)


def append_recovery_history(
    session: SessionState,
    *,
    change_key: Optional[str],
    baseline_fingerprint: Optional[str],
    outcome: str,
    evidence: Optional[dict[str, Any]] = None,
) -> None:
    goal = session.shopping_goal
    entry = {
        "goal_id": goal.goal_id if goal else None,
        "change_key": change_key or "",
        "baseline_search_fingerprint": baseline_fingerprint,
        "preference_revision": int(getattr(goal, "preference_revision", 0) or 0) if goal else 0,
        "outcome": outcome,
        "evidence": dict(evidence or {}),
    }
    hist = list(session.recovery_history or [])
    hist.append(entry)
    session.recovery_history = hist[-RECOVERY_HISTORY_MAX:]


def history_blocks_change(
    session: SessionState,
    change_key: str,
    baseline_fingerprint: str,
) -> bool:
    """Block re-offer of materially identical unsuccessful attempts under same conditions."""
    goal = session.shopping_goal
    gid = goal.goal_id if goal else None
    pref = int(getattr(goal, "preference_revision", 0) or 0) if goal else 0
    for row in session.recovery_history or []:
        if row.get("goal_id") != gid:
            continue
        if row.get("change_key") != change_key:
            continue
        if row.get("outcome") not in {"failed_search", "declined", "invalidated"}:
            continue
        if row.get("baseline_search_fingerprint") == baseline_fingerprint:
            return True
        # Failed under same preference revision → prevent A→B→A cycle
        if row.get("outcome") == "failed_search" and int(
            row.get("preference_revision") or 0
        ) == pref:
            return True
    return False


def _related_catalog_labels(
    garment: Optional[str],
    catalog: CatalogIndex,
    *,
    proposed: Optional[list[str]] = None,
) -> list[str]:
    present = set(catalog.categories or [])
    out: list[str] = []
    for c in proposed or []:
        if c and c in present and c not in out:
            out.append(c)
    if not garment:
        return out
    resolved = resolve_to_catalog_categories(
        garment_value=str(garment),
        candidates=None,
        catalog_index=catalog.category_index,
    ) or []
    for c in resolved:
        if c in present and c not in out:
            out.append(c)
    return out


def _shadow_session(session: SessionState) -> SessionState:
    from backend.engine.shopping_goal import ShoppingGoal

    snap = session.snapshot()
    shadow = SessionState(session_id=f"{session.session_id}:shadow")
    shadow.recommendation_mode = session.recommendation_mode
    shadow.outfit_items = [
        OutfitItem.from_dict(it.to_dict())  # type: ignore[misc]
        for it in session.outfit_items
        if OutfitItem.from_dict(it.to_dict()) is not None
    ]
    shadow.excluded_ids = list(session.excluded_ids)
    shadow.working_assumption = session.working_assumption
    shadow.requested_garment = session.requested_garment
    shadow.search_interpretation = (
        dict(session.search_interpretation) if session.search_interpretation else None
    )
    shadow.last_visual_search_description = session.last_visual_search_description
    for k, v in (snap.get("slots") or {}).items():
        from backend.engine.session import SlotValue

        shadow.slots[k] = SlotValue.from_dict(v)
    shadow.state_version = session.state_version
    if session.shopping_goal is not None:
        shadow.shopping_goal = ShoppingGoal.from_dict(session.shopping_goal.to_dict())
    shadow.delegated_slots = list(session.delegated_slots)
    shadow.delegated_scope = session.delegated_scope
    return shadow


def _apply_change_to_shadow(shadow: SessionState, change: dict[str, Any], catalog: CatalogIndex) -> None:
    scope = change.get("scope") or "global"
    op = change.get("operation") or "remove"
    slot = change.get("slot")
    value = change.get("value")
    item_id = change.get("item_id")

    if scope == "item" and item_id:
        item = shadow.get_item(str(item_id))
        if not item:
            return
        if slot == "garment" and op == "replace" and value:
            item.garment = str(value)
            item.status = "known"
            item.candidates = []
            resolved = resolve_to_catalog_categories(
                garment_value=str(value),
                candidates=None,
                catalog_index=catalog.category_index,
            )
            item.eligible_categories = list(resolved or [])
            from backend.engine.shopping_goal import ensure_item_evidence

            ev = ensure_item_evidence(item)
            ev.qualified = []
            ev.displayed = []
            item.anchor_candidate_ids = ev.revalidation_ids()
        elif slot == "color" and op == "remove":
            item.color = None
        elif slot == "style" and op == "remove":
            item.style = None
        elif slot == "eligible_categories" and op == "replace" and isinstance(value, list):
            item.eligible_categories = list(value)
            if value:
                item.garment = str(value[0])
                item.status = "known"
        return

    if slot and op == "remove":
        shadow.apply_operations([{"slot": slot, "operation": "remove"}])
    elif slot and op == "replace":
        shadow.apply_operations(
            [{"slot": slot, "operation": "replace", "value": value, "source": "assumption"}]
        )


def _recovery_class_for_change(change: dict[str, Any]) -> str:
    if change.get("relationship") == "alternative" or (
        change.get("slot") == "garment" and change.get("operation") == "replace"
    ):
        return "scoped_alternative"
    if change.get("scope") == "item" and change.get("slot") in _SOFT_PREF_SLOTS:
        return "combination_recovery"
    return "constraint_relaxation"


def _constraint_present(session: SessionState, change: dict[str, Any]) -> bool:
    slot = change.get("slot")
    scope = change.get("scope") or "global"
    if scope == "item" and change.get("item_id"):
        item = session.get_item(str(change["item_id"]))
        if not item:
            return False
        if slot == "color":
            return bool(item.color)
        if slot == "style":
            return bool(item.style)
        if slot == "garment":
            return bool(item.garment)
        return True
    if slot in {"color", "style", "budget_max", "brand", "audience"}:
        return session.scalar(slot) is not None
    if slot == "garment":
        return bool(session.scalar("garment") or session.requested_garment)
    return True


def generate_counterfactual_candidates(
    session: SessionState,
    diagnosis: SearchDiagnosis,
    catalog: CatalogIndex,
) -> list[tuple[dict[str, Any], str]]:
    """
    Propose plausible recovery actions from structured failure evidence.
    Not a static if-no-products tree — install requires CF goal-outcome proof.
    """
    alts: list[tuple[dict[str, Any], str]] = []
    details = diagnosis.details or {}
    per_item = details.get("per_item") or []
    res = session.last_catalog_resolution or {}
    lang = _session_lang(session)

    # LLM / diagnosis-proposed recovery actions (validated later by CF)
    for raw in details.get("proposed_recovery_actions") or []:
        if isinstance(raw, dict) and raw.get("slot") and raw.get("operation"):
            prompt = str(
                raw.get("prompt") or recovery_offer_prompt("default", language=lang)
            )
            change = {k: v for k, v in raw.items() if k != "prompt"}
            if _constraint_present(session, change) or change.get("operation") != "remove":
                alts.append((change, prompt))

    # Soft preference removals only when the preference is actually present
    if session.scalar("color"):
        alts.append(
            (
                {"scope": "global", "slot": "color", "operation": "remove"},
                recovery_offer_prompt("color_remove", language=lang),
            )
        )
    if session.scalar("style"):
        alts.append(
            (
                {"scope": "global", "slot": "style", "operation": "remove"},
                recovery_offer_prompt("style_remove", language=lang),
            )
        )

    # Hard budget when constraint_miss telemetry suggests it
    if session.scalar("budget_max") and res.get("constraint_miss"):
        alts.append(
            (
                {"scope": "global", "slot": "budget_max", "operation": "remove"},
                recovery_offer_prompt("budget_remove", language=lang),
            )
        )

    # Scoped alternatives from broader labels (relationship evidence)
    # Skip previously rejected suggestion labels; complements use add-item, not replace.
    from backend.engine.semantic_suggestions import label_was_rejected, normalize_relationship

    proposed_session: list[str] = []
    details_prop = details.get("proposed_alternative_categories")
    if isinstance(details_prop, list):
        proposed_session.extend(str(x) for x in details_prop)
    if session.pending_broader_candidates:
        proposed_session.extend(session.pending_broader_candidates)
    for c in res.get("broader_candidates") or []:
        proposed_session.append(str(c))
    # Prefer verified substitute proposals from last_semantic_relationships
    for rel_row in session.last_semantic_relationships or []:
        lab = str(rel_row.get("catalog_label") or "")
        rel = normalize_relationship(rel_row.get("relationship"))
        if not lab:
            continue
        if rel == "complement":
            # Complement ≠ substitute — propose add-item, never garment replace
            alts.append(
                (
                    {
                        "scope": "outfit",
                        "slot": "outfit_item",
                        "operation": "add",
                        "garment": lab,
                        "role": "item",
                        "relationship": "complement",
                    },
                    recovery_offer_prompt("complement_add", language=lang, label=lab),
                )
            )
            continue
        if rel in {"equivalent", "substitute"} and lab not in proposed_session:
            proposed_session.append(lab)
    if proposed_session and not session.outfit_items:
        req = session.requested_garment or session.scalar("garment")
        family = _related_catalog_labels(req, catalog, proposed=proposed_session)
        current = set()
        if req:
            resolved = resolve_to_catalog_categories(
                garment_value=str(req),
                candidates=None,
                catalog_index=catalog.category_index,
            )
            current |= set(resolved or [])
        for alt_garment in family:
            if alt_garment in current:
                continue
            if label_was_rejected(session, alt_garment):
                continue
            alts.append(
                (
                    {
                        "scope": "global",
                        "slot": "garment",
                        "operation": "replace",
                        "value": alt_garment,
                        "relationship": "substitute",
                    },
                    recovery_offer_prompt(
                        "substitute",
                        language=lang,
                        req=str(req or "that"),
                        alt=alt_garment,
                    ),
                )
            )

    for row in per_item:
        item_id = row.get("item_id")
        item = session.get_item(item_id) if item_id else None
        if not item:
            continue
        if row.get("failure") in {
            "no_eligible_for_role",
            "all_rejected_by_product_judge",
            None,
        } or diagnosis.stage in {
            "no_compatible_combination",
            "all_rejected_by_product_judge",
            "no_eligible_for_role",
        }:
            proposed = list(proposed_session)
            family = _related_catalog_labels(item.garment, catalog, proposed=proposed)
            current = set(item.eligible_categories or [])
            if item.garment:
                resolved = resolve_to_catalog_categories(
                    garment_value=item.garment,
                    candidates=None,
                    catalog_index=catalog.category_index,
                )
                current |= set(resolved or [])
            req = session.requested_garment or item.garment
            for alt_garment in family:
                if alt_garment in current:
                    continue
                alts.append(
                    (
                        {
                            "scope": "item",
                            "item_id": item.item_id,
                            "slot": "garment",
                            "operation": "replace",
                            "value": alt_garment,
                            "relationship": "alternative",
                        },
                        recovery_offer_prompt(
                            "substitute",
                            language=lang,
                            req=str(req or item.role or "that"),
                            alt=alt_garment,
                        ),
                    )
                )
        if item.color:
            alts.append(
                (
                    {
                        "scope": "item",
                        "item_id": item.item_id,
                        "slot": "color",
                        "operation": "remove",
                    },
                    recovery_offer_prompt(
                        "item_color_remove", language=lang, role=str(item.role or "item")
                    ),
                )
            )
        if item.style:
            alts.append(
                (
                    {
                        "scope": "item",
                        "item_id": item.item_id,
                        "slot": "style",
                        "operation": "remove",
                    },
                    recovery_offer_prompt(
                        "item_style_remove", language=lang, role=str(item.role or "item")
                    ),
                )
            )

    seen = set()
    unique = []
    for change, prompt in alts:
        if change.get("operation") == "remove" and not _constraint_present(session, change):
            continue
        key = json_key(change)
        if key in seen:
            continue
        seen.add(key)
        unique.append((change, prompt))
    return unique[:_MAX_CF_CANDIDATES]


def _score_outfit_shadow(
    shadow: SessionState,
    catalog: CatalogIndex,
    shopper_message: str,
    encoder: VisualEncoder | None,
) -> dict[str, Any]:
    plans = build_item_plans(shadow, catalog)
    cands = retrieve_for_items(
        catalog=catalog,
        session=shadow,
        plans=plans,
        shopper_message=shopper_message,
        encoder=encoder,
        per_item_top_k=4,
    )
    strong_total = sum(len(c.strong) for c in cands)
    combos, fail = assemble_combinations(
        cands, budget_max=total_budget(shadow), max_per_role=3, max_combinations=6
    )
    return {
        "eligible": sum(c.eligible_count for c in cands),
        "strong_total": strong_total,
        "qualified": strong_total,
        "combo_count": len(combos),
        "assemble_failure": fail,
        "per_item_strong": {c.item_id: len(c.strong) for c in cands},
    }


def _score_single_shadow(
    shadow: SessionState,
    catalog: CatalogIndex,
    shopper_message: str,
    encoder: VisualEncoder | None,
    *,
    change: dict[str, Any],
    need_visual: bool,
) -> dict[str, Any]:
    from backend.engine.dialog_policy import build_visual_search_description
    from backend.engine.eligibility import constraints_from_session
    from backend.engine.judge_vision import judge_candidates
    from backend.engine.retrieve_visual import retrieve_visual

    c = constraints_from_session(shadow, catalog)
    el = count_eligible(catalog, c)
    metrics: dict[str, Any] = {
        "eligible": el,
        "strong_total": 0,
        "qualified": 0,
        "combo_count": 0,
        "retrieved": 0,
    }
    if el == 0:
        return metrics
    # Hard-filter-only cheap path: when change is budget/garment and diagnosis was eligibility
    if not need_visual and change.get("slot") in _HARD_FILTER_SLOTS:
        # Eligibility improvement is meaningful for hard filters; still not "strong" proof
        metrics["strong_total"] = 0
        metrics["qualified"] = 0
        metrics["eligible_only"] = True
        return metrics

    visual = build_visual_search_description(shadow, shadow.last_visual_search_description)
    shadow.last_visual_search_description = visual
    try:
        ranked = retrieve_visual(
            catalog, visual, c, top_k=6, encoder=encoder
        )
    except Exception as exc:
        logger.warning("CF retrieve failed: %s", exc)
        metrics["retrieve_failed"] = True
        return metrics
    metrics["retrieved"] = len(ranked)
    if not ranked:
        return metrics
    try:
        judged = judge_candidates(
            ranked[:6],
            session=shadow,
            visual_search_description=visual,
            shopper_message=shopper_message
            or f"Shopper requested: {shadow.requested_garment or shadow.scalar('garment')}",
            limit=6,
        )
    except Exception as exc:
        logger.warning("CF judge failed: %s", exc)
        metrics["judge_failed"] = True
        return metrics
    strong = sum(1 for j in judged if (j.fit or "").lower() == "strong")
    metrics["strong_total"] = strong
    metrics["qualified"] = strong
    return metrics


def evaluate_counterfactual(
    session: SessionState,
    catalog: CatalogIndex,
    change: dict[str, Any],
    shopper_message: str,
    *,
    encoder: VisualEncoder | None = None,
    baseline: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """
    Goal-outcome CF: eligibility → retrieve → judge (→ outfit when relevant).
    Eligible-only is insufficient for soft visual preferences.
    """
    baseline = baseline or {}
    fp_before = search_fingerprint(session)
    shadow = _shadow_session(session)
    _apply_change_to_shadow(shadow, change, catalog)
    fp_after = search_fingerprint(shadow)
    if fp_after == fp_before:
        return {
            "improved": False,
            "fingerprint_after": fp_after,
            "metrics": {"eligible": 0, "strong_total": 0, "combo_count": 0},
            "reason": "fingerprint_unchanged",
        }

    slot = change.get("slot")
    need_visual = slot in _SOFT_PREF_SLOTS or slot == "garment"
    cache_key = f"{getattr(session.shopping_goal, 'goal_id', '')}|{json_key(change)}|{fp_before}"
    if cache_key in _CF_CACHE:
        return dict(_CF_CACHE[cache_key])

    if session.recommendation_mode == "outfit" and shadow.outfit_items:
        metrics = _score_outfit_shadow(shadow, catalog, shopper_message, encoder)
        base_combos = int(baseline.get("combo_count") or 0)
        base_strong = int(baseline.get("strong_total") or 0)
        # Complete-goal oriented: combo improvement preferred; strong alone is not enough
        improved = metrics["combo_count"] > base_combos or (
            base_combos == 0
            and metrics["combo_count"] > 0
        ) or (
            metrics["combo_count"] >= base_combos
            and metrics["strong_total"] > base_strong
            and metrics["combo_count"] > 0
        )
    else:
        metrics = _score_single_shadow(
            shadow,
            catalog,
            shopper_message,
            encoder,
            change=change,
            need_visual=need_visual,
        )
        base_strong = int(baseline.get("strong_total") or baseline.get("qualified") or 0)
        base_el = int(baseline.get("eligible") or 0)
        if need_visual or metrics.get("eligible_only") is not True:
            # Soft prefs / visual: require strong product improvement
            improved = int(metrics.get("strong_total") or 0) > base_strong
        else:
            # Hard filter: eligible delta can justify offering constraint change
            improved = int(metrics.get("eligible") or 0) > base_el and int(
                metrics.get("eligible") or 0
            ) > 0

    out = {
        "improved": bool(improved),
        "fingerprint_after": fp_after,
        "metrics": metrics,
        "reason": "ok" if improved else "no_goal_outcome_improvement",
    }
    _CF_CACHE[cache_key] = dict(out)
    return out


def run_counterfactual_recovery(
    session: SessionState,
    diagnosis: SearchDiagnosis,
    catalog: CatalogIndex,
    shopper_message: str,
    *,
    encoder: VisualEncoder | None = None,
    baseline_strong: int = 0,
    baseline_combos: int = 0,
    baseline_eligible: int = 0,
) -> Optional[CounterfactualResult]:
    """
    Test alternate searches without mutating committed state.
    Install only when CF shows goal-outcome improvement and fingerprint changes.
    """
    if not diagnosis.stage:
        return None

    fp_before = diagnosis.fingerprint or search_fingerprint(session)
    baseline = {
        "strong_total": baseline_strong,
        "qualified": baseline_strong,
        "combo_count": baseline_combos,
        "eligible": baseline_eligible,
    }
    candidates = generate_counterfactual_candidates(session, diagnosis, catalog)
    best: Optional[CounterfactualResult] = None

    for change, prompt in candidates:
        ck = json_key(change)
        if history_blocks_change(session, ck, fp_before):
            continue
        if not _constraint_present(session, change) and change.get("operation") == "remove":
            continue

        # Cheap prune: soft remove when hard garment filter already empty and no exploratory cats
        res = session.last_catalog_resolution or {}
        if (
            change.get("slot") in _SOFT_PREF_SLOTS
            and change.get("operation") == "remove"
            and res.get("status") == "no_verified_match"
            and not res.get("exact_category_exists")
            and not (res.get("exploratory_categories") or res.get("broader_candidates"))
        ):
            # Still allow CF — soft prefs might not be the cause; skip only if no garment path
            pass

        try:
            scored = evaluate_counterfactual(
                session,
                catalog,
                change,
                shopper_message,
                encoder=encoder,
                baseline=baseline,
            )
        except Exception:
            logger.exception("counterfactual evaluate failed")
            continue

        if scored.get("reason") == "fingerprint_unchanged":
            continue

        metrics = scored.get("metrics") or {}
        rclass = _recovery_class_for_change(change)
        # Soft visual: never install on eligible-only without strong
        if change.get("slot") in _SOFT_PREF_SLOTS and int(metrics.get("strong_total") or 0) <= baseline_strong:
            continue
        # Substitute/equivalent: require product-backed suitability vs original request
        # (eligible-count / roles_compatible alone is insufficient)
        suitability_ev: dict[str, Any] = {}
        if (
            change.get("slot") == "garment"
            and change.get("operation") == "replace"
            and change.get("value")
        ):
            from backend.engine.relationship_gate import gate_substitute_change

            gate_res = gate_substitute_change(
                session,
                catalog,
                change,
                shopper_message=shopper_message,
                encoder=encoder,
            )
            if not gate_res.get("allow"):
                continue
            suitability_ev = dict(gate_res.get("evidence") or {})
            # Verified substitute: require strong suitability evidence
            if int(suitability_ev.get("strong_vs_original") or 0) <= 0 and int(
                metrics.get("strong_total") or 0
            ) <= 0:
                continue
            improved = True
            rclass = "scoped_alternative"
        elif rclass == "scoped_alternative":
            improved = scored.get("improved") or int(metrics.get("eligible") or 0) > 0
        else:
            improved = bool(scored.get("improved"))

        if not improved:
            continue

        gate = {
            "constraint_present": _constraint_present(session, change),
            "baseline_qualified": baseline_strong,
            "baseline_eligible": baseline_eligible,
            "baseline_combos": baseline_combos,
            "counterfactual_qualified": int(metrics.get("qualified") or metrics.get("strong_total") or 0),
            "counterfactual_eligible": int(metrics.get("eligible") or 0),
            "counterfactual_combos": int(metrics.get("combo_count") or 0),
            "fingerprint_after": scored.get("fingerprint_after"),
            "suitability": suitability_ev,
        }
        result = CounterfactualResult(
            change=change,
            prompt=prompt,
            evidence={
                "metrics": metrics,
                "baseline_strong": baseline_strong,
                "baseline_combos": baseline_combos,
                "baseline_eligible": baseline_eligible,
            },
            improved=True,
            fingerprint_after=str(scored.get("fingerprint_after") or ""),
            recovery_class=rclass,
            evidence_gate=gate,
        )
        if best is None:
            best = result
        else:
            # Prefer combo then strong
            b_m = best.evidence.get("metrics") or {}
            if int(metrics.get("combo_count") or 0) > int(b_m.get("combo_count") or 0):
                best = result
            elif int(metrics.get("strong_total") or 0) > int(b_m.get("strong_total") or 0):
                best = result
        if int(metrics.get("combo_count") or 0) > baseline_combos:
            return result

    return best


def install_recovery_offer(
    session: SessionState,
    diagnosis: SearchDiagnosis,
    cf: CounterfactualResult,
) -> Optional[PendingOffer]:
    if not cf.improved:
        return None
    from backend.engine.shopping_goal import sync_shopping_goal

    goal = session.shopping_goal or sync_shopping_goal(session, goal_intent="continue")
    ck = json_key(cf.change)
    fp_before = diagnosis.fingerprint or search_fingerprint(session)
    if history_blocks_change(session, ck, fp_before):
        return None
    if cf.fingerprint_after == fp_before:
        return None

    res = session.last_catalog_resolution or {}
    offer = PendingOffer(
        offer_id=session.new_offer_id(),
        type=cf.recovery_class or "constraint_relaxation",
        proposed_change=dict(cf.change),
        failure_stage=diagnosis.stage,
        expected_search_change=cf.fingerprint_after,
        evidence={
            **cf.evidence,
            "preview_strong_count": cf.evidence_gate.get("counterfactual_qualified"),
            "preview_combo_count": cf.evidence_gate.get("counterfactual_combos"),
            "affected_item_id": (cf.change or {}).get("item_id"),
        },
        state_version=session.state_version,
        search_fingerprint_before=fp_before,
        requires_confirmation=True,
        consumed=False,
        prompt=cf.prompt,
        goal_id=goal.goal_id if goal else None,
        goal_preference_revision=int(getattr(goal, "preference_revision", 0) or 0) if goal else 0,
        requested_garment_at_offer=session.requested_garment,
        catalog_status_at_offer=res.get("status"),
        recovery_class=cf.recovery_class,
        change_key=ck,
        evidence_gate=dict(cf.evidence_gate),
        txn_status="proposed",
    )
    session.pending_offer = offer
    session.set_pending(
        PendingQuestion(
            id=session.new_question_id(),
            type="yes_no",
            slot="pending_offer",
            prompt=cf.prompt,
            options=[],
        )
    )
    session.last_failure_stage = diagnosis.stage
    # Ground recovery offer labels as assistant_suggestions for deixis
    label = None
    if (cf.change or {}).get("slot") == "garment" and (cf.change or {}).get("value"):
        label = str(cf.change["value"])
    elif (cf.change or {}).get("garment"):
        label = str(cf.change["garment"])
    if label:
        from backend.engine.semantic_suggestions import register_suggestions

        register_suggestions(
            session,
            [label],
            source="recovery",
            relationship=str((cf.change or {}).get("relationship") or "substitute"),
        )
    append_recovery_history(
        session,
        change_key=ck,
        baseline_fingerprint=fp_before,
        outcome="offered",
        evidence=dict(cf.evidence_gate),
    )
    return offer


def accept_pending_offer(session: SessionState, catalog: CatalogIndex) -> dict[str, Any]:
    """
    Transactional accept: goal-bound gates → apply once → consumed → applied.
    Success is determined later by pipeline evaluation (evaluated/succeeded/failed).
    """
    from backend.engine.shopping_goal import sync_shopping_goal, validate_recovery_action

    offer = session.pending_offer
    if not offer or offer.consumed:
        return {"ok": False, "reason": "no_active_offer"}
    if offer.txn_status not in {"proposed", "accepted"}:
        session.invalidate_offer("bad_txn_status")
        return {"ok": False, "reason": "bad_txn_status"}

    change = offer.proposed_change or {}
    cats = set(catalog.categories or [])
    check = validate_recovery_action(
        session, change, catalog_categories=cats, authorized=True, offer=offer
    )
    if not check.get("ok"):
        session.invalidate_offer(check.get("reason") or "invariant_failed")
        return {"ok": False, "reason": check.get("reason") or "invariant_failed"}

    # Prefer preference_revision over coarse state_version for applicability;
    # still reject obvious session forks when revision matches but offer is ancient
    goal = session.shopping_goal
    if offer.goal_id and goal and offer.goal_id != goal.goal_id:
        session.invalidate_offer("stale_goal")
        return {"ok": False, "reason": "stale_goal"}

    fp_before = search_fingerprint(session)
    if (
        offer.search_fingerprint_before
        and offer.expected_search_change
        and offer.expected_search_change == fp_before
        and offer.search_fingerprint_before == fp_before
    ):
        offer.consumed = True
        offer.txn_status = "failed"
        session.pending_question = None
        append_recovery_history(
            session,
            change_key=offer.change_key,
            baseline_fingerprint=offer.search_fingerprint_before,
            outcome="failed_search",
            evidence={"reason": "noop_unchanged_search"},
        )
        return {"ok": False, "reason": "noop_unchanged_search"}

    offer.txn_status = "accepted"
    ids_before = {it.item_id for it in session.outfit_items}
    shadow = _shadow_session(session)
    _apply_change_to_shadow(shadow, change, catalog)
    ids_after = {it.item_id for it in shadow.outfit_items}
    if ids_before and not ids_before.issubset(ids_after) and change.get("scope") == "item":
        session.invalidate_offer("goal_continuity_broken")
        return {"ok": False, "reason": "goal_continuity_broken"}

    session.outfit_items = shadow.outfit_items
    for name in ("color", "style", "budget_max", "garment", "eligible_categories"):
        session.slots[name] = shadow.slots.get(name, session.get(name))
    session.recommendation_mode = shadow.recommendation_mode

    if change.get("slot") == "garment" and change.get("operation") == "replace" and change.get("value"):
        from backend.engine.catalog_availability import AuthorizedAlternative

        original = session.requested_garment or session.scalar("garment") or ""
        goal_id = goal.goal_id if goal else None
        session.authorized_alternative = AuthorizedAlternative(
            offer_id=offer.offer_id,
            original_requirement=str(original),
            proposed_alternative=str(change["value"]),
            status="accepted",
            goal_id=goal_id,
            item_id=change.get("item_id"),
            state_version=session.state_version,
        ).to_dict()
        if original:
            session.requested_garment = str(original)

    offer.txn_status = "applied"
    offer.consumed = True
    session.pending_offer = offer
    session.pending_question = None
    session.offer_just_accepted = True
    if goal is not None and hasattr(goal, "bump_preference_revision"):
        goal.bump_preference_revision()
    session.bump_version()
    session.commit_integrity()
    sync_shopping_goal(session, goal_intent="continue")
    goal = session.shopping_goal
    return {
        "ok": True,
        "change": change,
        "offer_id": offer.offer_id,
        "goal_id": goal.goal_id if goal else None,
        "affected_item_id": change.get("item_id"),
        "authorized_alternative": session.authorized_alternative,
        "txn_status": offer.txn_status,
    }


def mark_recovery_evaluation(
    session: SessionState,
    *,
    succeeded: bool,
    evidence: Optional[dict[str, Any]] = None,
) -> None:
    offer = session.pending_offer
    if offer is None:
        return
    offer.txn_status = "evaluated"
    offer.txn_status = "succeeded" if succeeded else "failed"
    append_recovery_history(
        session,
        change_key=offer.change_key,
        baseline_fingerprint=offer.search_fingerprint_before,
        outcome="succeeded" if succeeded else "failed_search",
        evidence=evidence or {},
    )


def apply_offer_change_direct(session: SessionState, change: dict[str, Any], catalog: CatalogIndex) -> None:
    _apply_change_to_shadow(session, change, catalog)
    session.bump_version()


def clear_cf_cache() -> None:
    _CF_CACHE.clear()
