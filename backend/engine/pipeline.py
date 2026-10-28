from __future__ import annotations

import base64
import logging
import time
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Optional

from backend import config
from backend.engine.catalog import CatalogIndex
from backend.engine.converse import converse_turn, reconsider_action
from backend.engine.dialog_policy import (
    build_visual_search_description,
    compose_ask_message,
    compose_chat_message,
    compose_search_message,
    finalize_recommend_response,
    validated_live_offer,
)
from backend.engine.eligibility import constraints_from_session, count_eligible, is_eligible
from backend.engine.judge_outfit import judge_outfits, select_best_outfit
from backend.engine.judge_vision import judge_candidates
from backend.engine.outfit_assemble import assemble_combinations, partial_from_strong
from backend.engine.outfit_plan import build_item_plans, total_budget
from backend.engine.outfit_retrieve import retrieve_for_items
from backend.engine.recovery import install_recovery_offer, run_counterfactual_recovery
from backend.engine.retrieve_visual import retrieve_visual
from backend.engine.search_diagnosis import (
    diagnose_outfit_failure,
    diagnose_single_failure,
    search_fingerprint,
)
from backend.engine.select import select_recommendations
from backend.engine.session import SessionStore

logger = logging.getLogger(__name__)

# Overlap TTS with retrieve/judge when reply_draft is already known (same voice_tts path)
_TTS_POOL = ThreadPoolExecutor(max_workers=2, thread_name_prefix="fr_tts")


def _has_ungrouped_items(session) -> bool:
    """True when some outfit items are outside all coordination_groups."""
    if not session.outfit_items:
        return False
    if not session.coordination_groups:
        return True
    grouped: set[str] = set()
    for g in session.coordination_groups:
        for iid in g.get("item_ids") or []:
            grouped.add(str(iid))
    return any(it.item_id not in grouped for it in session.outfit_items)


class RecommendationService:
    def __init__(self, catalog: CatalogIndex, sessions: SessionStore | None = None) -> None:
        self.catalog = catalog
        self.sessions = sessions or SessionStore()
        self._encoder = None

    def encoder(self):
        if self._encoder is None:
            key = self.catalog.encoder_name
            from backend import config as cfg

            if key not in cfg.ENCODER_MODELS:
                key = cfg.VISUAL_ENCODER
            from backend.engine.visual_encoder import get_encoder

            self._encoder = get_encoder(key)
        return self._encoder

    def recommend(self, message: str, session_id: Optional[str] = None) -> dict[str, Any]:
        """Blocking recommend — returns the final payload (same as stream `final` event)."""
        final: dict[str, Any] | None = None
        for event in self.recommend_events(message, session_id):
            if event.get("type") == "final":
                final = event.get("payload")
        if final is None:
            raise RuntimeError("recommend_events did not yield a final payload")
        return final

    def recommend_events(self, message: str, session_id: Optional[str] = None):
        """
        Progressive recommend:
          1) yield {type: companion} after converse (shopper hears/sees line while search runs)
          2) yield {type: final, payload: RecommendResponse-shaped dict} after judge/finalize
        Quality path unchanged — only delivery is staged.
        """
        from backend.engine.recommendation_log import log_recommendation
        from backend.engine.session_auth import mint_recommendation_id

        t_total = time.perf_counter()
        session, issued_token = self.sessions.get_or_create(session_id)
        session.add_turn("user", message)

        t_understand = time.perf_counter()
        decision = converse_turn(
            session,
            message,
            catalog_categories=self.catalog.categories,
            category_index=self.catalog.category_index,
            catalog=self.catalog,
        )
        converse_ms = int((time.perf_counter() - t_understand) * 1000)
        action = decision["action"]
        visual_desc = build_visual_search_description(
            session, decision.get("visual_search_description")
        )
        session.last_visual_search_description = visual_desc

        # Evidence-driven subtype probe when relationship is uncertain
        action, visual_desc, decision = self._maybe_run_subtype_probe(
            session, action, visual_desc, decision
        )
        session.last_visual_search_description = visual_desc

        # Affirmation-only + no validated recovery offer → do not empty-search loop.
        # Substantive new shopping intent is detected in converse (updates); skip here only
        # when the utterance itself is bare affirmation.
        if (
            action == "search"
            and not decision.get("offer_accepted")
            and validated_live_offer(session) is None
            and _is_bare_affirmation(message)
            and not decision.get("substantive_updates")
        ):
            from backend.engine.catalog_availability import honest_availability_message

            action = "chat"
            draft = (decision.get("reply_draft") or "").strip()
            decision = {
                **decision,
                "reply_draft": draft
                or honest_availability_message(
                    session, language=str(session.scalar("language") or "en")
                ),
            }

        products: list[dict[str, Any]] = []
        outfits: list[dict[str, Any]] = []
        failure_stage: Optional[str] = None
        mode = session.recommendation_mode or "single_item"
        considered: list[dict[str, Any]] = []
        offer_was_accepted = bool(decision.get("offer_accepted") or session.offer_just_accepted)
        did_search = False
        language = str(session.scalar("language") or "en")

        will_search = action == "search"
        companion_text = (decision.get("reply_draft") or "").strip()
        if not will_search:
            # Ask/chat: companion is the real reply (no cards coming)
            live_offer_early = validated_live_offer(session)
            if (
                not offer_was_accepted
                and live_offer_early is None
                and action == "ask"
            ):
                companion_text = compose_ask_message(session, decision.get("reply_draft"))
            elif (
                not offer_was_accepted
                and live_offer_early is None
                and action == "chat"
                and not session.last_catalog_resolution
            ):
                companion_text = compose_chat_message(decision.get("reply_draft"), language)
            else:
                companion_text = (decision.get("reply_draft") or "").strip() or companion_text

        companion_payload: dict[str, Any] = {
            "session_id": session.session_id,
            "message": companion_text,
            "language": language,
            "searching": will_search,
            "action": action,
        }
        if issued_token:
            companion_payload["session_token"] = issued_token
        yield {"type": "companion", "payload": companion_payload}

        # Prefetch spoken audio while search/judge runs (quality unchanged; hides TTS latency)
        tts_future: Future | None = None
        tts_source = companion_text if will_search else ""
        if will_search and tts_source:
            try:
                from backend.engine.voice_tts import synthesize_speech

                tts_future = _TTS_POOL.submit(synthesize_speech, tts_source)
            except Exception as exc:  # noqa: BLE001
                logger.debug("TTS prefetch skip: %s", exc)
                tts_future = None

        if action == "search" and mode == "outfit" and session.outfit_items:
            # Pure outfit: one coordination group spanning all items (preserve path)
            if not session.coordination_groups:
                session.coordination_groups = [
                    {
                        "group_id": "cg_all",
                        "item_ids": [it.item_id for it in session.outfit_items],
                    }
                ]
            did_search = True
            if _has_ungrouped_items(session):
                products, outfits, failure_stage, action, decision, visual_desc = (
                    self._recommend_multi_item(session, message, decision, visual_desc)
                )
            else:
                products, outfits, failure_stage, action, decision, visual_desc = (
                    self._recommend_outfit(session, message, decision, visual_desc)
                )
                session.last_combination_judge_invoked = True
        elif (
            action == "search"
            and mode == "multiple_independent_items"
            and session.outfit_items
        ):
            did_search = True
            products, outfits, failure_stage, action, decision, visual_desc = (
                self._recommend_multi_item(session, message, decision, visual_desc)
            )
        elif action == "search" and session.outfit_items and session.coordination_groups:
            did_search = True
            products, outfits, failure_stage, action, decision, visual_desc = (
                self._recommend_multi_item(session, message, decision, visual_desc)
            )
        elif action == "search":
            did_search = True
            products, failure_stage, action, decision, visual_desc = self._recommend_single(
                session, message, decision, visual_desc
            )
            session.last_combination_judge_invoked = False

        # Evaluate accepted recovery against the original goal
        if offer_was_accepted:
            from backend.engine.recovery import mark_recovery_evaluation

            ok = bool(products) or any(
                o.get("completeness") == "complete" for o in (outfits or [])
            )
            mark_recovery_evaluation(
                session,
                succeeded=ok,
                evidence={
                    "product_count": len(products),
                    "outfit_count": len(outfits),
                    "failure_stage": failure_stage,
                },
            )

        live_offer = validated_live_offer(session)
        if (
            not did_search
            and not offer_was_accepted
            and live_offer is None
            and action == "ask"
        ):
            # Ordinary clarification — not recovery finalization
            reply = compose_ask_message(session, decision.get("reply_draft"))
        elif (
            not did_search
            and not offer_was_accepted
            and live_offer is None
            and action == "chat"
            and not session.last_catalog_resolution
        ):
            reply = compose_chat_message(decision.get("reply_draft"), language)
        else:
            # Single finalization after search/recovery (and availability-driven chat)
            action, reply, products, outfits = finalize_recommend_response(
                session,
                action=action,
                products=products,
                outfits=outfits,
                failure_stage=failure_stage or session.last_failure_stage,
                reply_draft=decision.get("reply_draft"),
            )

        session.add_turn("assistant", reply)
        recommendation_id = mint_recommendation_id()
        try:
            log_recommendation(
                recommendation_id=recommendation_id,
                session=session,
                catalog=self.catalog,
                action=action,
                visual_search_description=visual_desc
                if action == "search"
                else decision.get("visual_search_description"),
                failure_stage=failure_stage or session.last_failure_stage,
                products=products,
                outfits=outfits,
                considered=considered,
            )
        except Exception as exc:  # noqa: BLE001 — logging must not break recommend
            import logging

            logging.getLogger(__name__).warning("recommendation log failed: %s", exc)

        turn_trace = {
            "goal_id": getattr(session.shopping_goal, "goal_id", None),
            "goal_intent": decision.get("goal_intent"),
            "recommendation_mode": session.recommendation_mode,
            "requested_items": [
                {"item_id": it.item_id, "garment": it.garment}
                for it in session.outfit_items
            ]
            if session.outfit_items
            else [{"garment": session.requested_garment or session.scalar("garment")}],
            "correction_target": (session.last_correction_trace or {}).get("correction"),
            "rejected_suggestion_ids": (session.last_correction_trace or {}).get(
                "rejected_ids"
            )
            or [],
            "proposed_alternatives": [
                s.get("label")
                for s in (session.assistant_suggestions or [])
                if not s.get("rejected")
            ],
            "semantic_relationships": list(session.last_semantic_relationships or []),
            "per_item_outcomes": list(session.last_per_item_outcomes or []),
            "combination_judge_invoked": bool(session.last_combination_judge_invoked),
            "response_action": action,
        }
        out: dict[str, Any] = {
            "session_id": session.session_id,
            "recommendation_id": recommendation_id,
            "message": reply,
            "products": products,
            "outfits": outfits,
            "goal_outcome": session.last_goal_outcome,
            "session": session.snapshot(),
            "visual_search_description": visual_desc
            if action == "search"
            else decision.get("visual_search_description"),
            "action": action,
            "failure_stage": failure_stage or session.last_failure_stage,
            "recommendation_mode": session.recommendation_mode,
            "turn_trace": turn_trace,
            "per_item_outcomes": list(session.last_per_item_outcomes or []),
            "combination_judge_invoked": bool(session.last_combination_judge_invoked),
        }
        if issued_token:
            out["session_token"] = issued_token

        if tts_future is not None:
            try:
                if (reply or "").strip() == tts_source:
                    audio = tts_future.result(timeout=45)
                    if audio:
                        out["speech_mp3_base64"] = base64.b64encode(audio).decode("ascii")
                else:
                    tts_future.cancel()
            except Exception as exc:  # noqa: BLE001
                logger.debug("TTS prefetch unused: %s", exc)

        total_ms = int((time.perf_counter() - t_total) * 1000)
        logger.info(
            "recommend_timing converse_ms=%s total_ms=%s action=%s products=%s tts_prefetch=%s",
            converse_ms,
            total_ms,
            action,
            len(products),
            bool(out.get("speech_mp3_base64")),
        )
        out.setdefault("turn_trace", {})
        if isinstance(out["turn_trace"], dict):
            out["turn_trace"]["converse_ms"] = converse_ms
            out["turn_trace"]["total_ms"] = total_ms
        yield {"type": "final", "payload": out}

    def _recommend_single(
        self,
        session,
        message: str,
        decision: dict[str, Any],
        visual_desc: str,
    ) -> tuple[list, Optional[str], str, dict, str]:
        action = "search"
        products: list[dict[str, Any]] = []
        failure_stage = None
        constraints = constraints_from_session(session, self.catalog)
        fp = search_fingerprint(session)
        session.last_search_fingerprint = fp

        eligible_n = count_eligible(self.catalog, constraints)
        if eligible_n == 0:
            decision = reconsider_action(
                session,
                message,
                decision,
                {"eligible_count": 0, "reason": "no_eligible_products"},
                catalog_categories=self.catalog.categories,
                category_index=self.catalog.category_index,
            )
            action = decision["action"]
            visual_desc = build_visual_search_description(
                session, decision.get("visual_search_description")
            )
            constraints = constraints_from_session(session, self.catalog)
            if action != "search":
                diag = diagnose_single_failure(
                    eligible_count=0, retrieved_count=0, strong_count=0
                )
                diag.fingerprint = fp
                self._maybe_offer_recovery(
                    session, diag, message, baseline_strong=0, baseline_eligible=0
                )
                return [], diag.stage, action, decision, visual_desc

        try:
            t_ret = time.perf_counter()
            ranked = retrieve_visual(
                self.catalog,
                visual_desc,
                constraints,
                encoder=self.encoder(),
            )
            retrieve_ms = int((time.perf_counter() - t_ret) * 1000)
            if not ranked:
                decision = reconsider_action(
                    session,
                    message,
                    decision,
                    {"eligible_count": 0, "retrieved": 0, "reason": "empty_retrieval"},
                    catalog_categories=self.catalog.categories,
                    category_index=self.catalog.category_index,
                )
                action = decision["action"]
                visual_desc = build_visual_search_description(
                    session, decision.get("visual_search_description")
                )
                constraints = constraints_from_session(session, self.catalog)
                if action == "search":
                    t_ret = time.perf_counter()
                    ranked = retrieve_visual(
                        self.catalog,
                        visual_desc,
                        constraints,
                        encoder=self.encoder(),
                    )
                    retrieve_ms += int((time.perf_counter() - t_ret) * 1000)

            judge_ms = 0
            if action == "search" and ranked:
                t_judge = time.perf_counter()
                judged = judge_candidates(
                    ranked,
                    session=session,
                    visual_search_description=visual_desc,
                    shopper_message=message,
                )
                judge_ms = int((time.perf_counter() - t_judge) * 1000)
                logger.info(
                    "search_timing retrieve_ms=%s judge_ms=%s ranked=%s",
                    retrieve_ms,
                    judge_ms,
                    len(ranked),
                )
                judged = [j for j in judged if is_eligible(j.product, constraints)[0]]
                chosen = select_recommendations(judged)
                products = [self._ground_card(j.product.to_card()) for j in chosen]
                products = [p for p in products if p is not None]
                final = []
                for p in products:
                    prod = self.catalog.get(p["productId"])
                    if prod and is_eligible(prod, constraints)[0]:
                        final.append(p)
                products = final
                session.remember_shown([p["productId"] for p in products])
                if not products:
                    strong_n = sum(1 for j in judged if (j.fit or "").lower() == "strong")
                    diag = diagnose_single_failure(
                        eligible_count=eligible_n,
                        retrieved_count=len(ranked),
                        strong_count=strong_n,
                    )
                    diag.fingerprint = fp
                    failure_stage = diag.stage
                    self._maybe_offer_recovery(
                        session,
                        diag,
                        message,
                        baseline_strong=strong_n,
                        baseline_eligible=eligible_n,
                    )
                    if session.pending_offer and not session.pending_offer.consumed:
                        action = "ask"
                    elif not products:
                        from backend.engine.catalog_availability import honest_availability_message

                        draft = (decision.get("reply_draft") or "").strip()
                        decision = {
                            **decision,
                            "reply_draft": draft
                            or honest_availability_message(
                                session, language=str(session.scalar("language") or "en")
                            ),
                        }
                        action = "chat"
            elif action == "search":
                diag = diagnose_single_failure(
                    eligible_count=eligible_n, retrieved_count=0, strong_count=0
                )
                diag.fingerprint = fp
                failure_stage = diag.stage
                self._maybe_offer_recovery(
                    session,
                    diag,
                    message,
                    baseline_strong=0,
                    baseline_eligible=eligible_n,
                )
                if session.pending_offer and not session.pending_offer.consumed:
                    action = "ask"
                else:
                    from backend.engine.catalog_availability import honest_availability_message

                    draft = (decision.get("reply_draft") or "").strip()
                    decision = {
                        **decision,
                        "reply_draft": draft
                        or honest_availability_message(
                            session, language=str(session.scalar("language") or "en")
                        ),
                    }
                    action = "chat"
        except Exception:
            logger.exception("Visual recommendation failed")
            action = "chat"
            products = []
            decision["reply_draft"] = (
                "I hit a problem searching the visual catalog. Please try again in a moment."
            )

        return products, failure_stage, action, decision, visual_desc

    def _recommend_outfit(
        self,
        session,
        message: str,
        decision: dict[str, Any],
        visual_desc: str,
    ) -> tuple[list, list, Optional[str], str, dict, str]:
        from backend.engine.shopping_goal import (
            compute_goal_outcome,
            merge_search_evidence,
            new_attempt_id,
            sync_shopping_goal,
        )

        action = "search"
        products: list[dict[str, Any]] = []
        outfits: list[dict[str, Any]] = []
        failure_stage = None
        fp = search_fingerprint(session)
        # Block duplicate no-op search after accepted offer with unchanged fingerprint
        if (
            session.offer_just_accepted
            and session.last_search_fingerprint
            and session.last_search_fingerprint == fp
            and session.last_goal_outcome
            and session.last_goal_outcome.get("outcome") != "completed"
        ):
            # Still allow search once after accept — clear flag and proceed
            pass
        session.last_search_fingerprint = fp
        sync_shopping_goal(session, goal_intent="continue")
        if session.shopping_goal:
            session.shopping_goal.search_attempt_id = new_attempt_id()

        # Cap outfit size at MAX_PRODUCTS garments
        if len(session.outfit_items) > config.MAX_PRODUCTS:
            session.outfit_items = session.outfit_items[: config.MAX_PRODUCTS]

        plans = build_item_plans(session, self.catalog)
        try:
            item_cands = retrieve_for_items(
                catalog=self.catalog,
                session=session,
                plans=plans,
                shopper_message=message,
                encoder=self.encoder(),
            )
            budget = total_budget(session)
            combos, assemble_fail = assemble_combinations(
                item_cands,
                budget_max=budget,
                max_per_role=4,
                max_combinations=12,
            )
            judged_outfits = []
            best = None
            if combos:
                judged_outfits = judge_outfits(
                    combos, session=session, shopper_message=message
                )
                best = select_best_outfit(judged_outfits)

            per_item_strong: dict[str, list[str]] = {}
            for ic in item_cands:
                per_item_strong[ic.item_id] = [
                    j.product.product_id for j in ic.strong if getattr(j.product, "product_id", None)
                ]

            if best is not None:
                combo = best.combination
                pieces = combo.pieces[: config.MAX_PRODUCTS]
                cards = []
                displayed_by: dict[str, list[str]] = {}
                for item_id, role, j in pieces:
                    card = self._ground_card(j.product.to_card())
                    if card:
                        card = dict(card)
                        card["role"] = role
                        card["item_id"] = item_id
                        card["outfitId"] = "outfit_1"
                        cards.append(card)
                        displayed_by.setdefault(item_id, []).append(j.product.product_id)
                products = cards
                meta = {
                    "outfitId": "outfit_1",
                    "completeness": "complete",
                    "items": [
                        {
                            "item_id": item_id,
                            "role": role,
                            "productId": j.product.product_id,
                        }
                        for item_id, role, j in pieces
                    ],
                    "total_price": combo.total_price,
                    "compatibility": best.compatibility,
                    "situational": best.situational,
                }
                outfits = [meta]
                session.remember_shown([p["productId"] for p in products])
                merge_search_evidence(
                    session,
                    per_item_strong=per_item_strong,
                    displayed_by_item=displayed_by,
                )
                session.last_failure_stage = None
                met = [it.item_id for it in session.outfit_items]
                session.last_goal_outcome = compute_goal_outcome(
                    session,
                    complete_outfit=True,
                    partial_products=False,
                    requirements_met=met,
                    requirements_unmet=[],
                )
            else:
                strong_combo = sum(1 for j in judged_outfits if j.fit == "strong")
                diag = diagnose_outfit_failure(
                    item_cands,
                    assemble_fail,
                    had_combinations=bool(combos),
                    strong_combo_count=strong_combo,
                )
                diag.fingerprint = fp
                failure_stage = diag.stage
                session.last_failure_stage = failure_stage

                displayed_by = {}
                partial = partial_from_strong(item_cands, max_cards=config.MAX_PRODUCTS)
                if partial:
                    cards = []
                    for item_id, role, j in partial.pieces:
                        card = self._ground_card(j.product.to_card())
                        if card:
                            card = dict(card)
                            card["role"] = role
                            card["item_id"] = item_id
                            card["outfitId"] = "partial_1"
                            cards.append(card)
                            displayed_by.setdefault(item_id, []).append(j.product.product_id)
                    products = cards
                    outfits = [
                        {
                            **partial.to_meta("partial_1", completeness="partial"),
                        }
                    ]
                    session.remember_shown([p["productId"] for p in products])

                merge_search_evidence(
                    session,
                    per_item_strong=per_item_strong,
                    displayed_by_item=displayed_by,
                )
                met = [iid for iid, ids in per_item_strong.items() if ids]
                unmet = [
                    it.item_id
                    for it in session.outfit_items
                    if it.item_id not in met
                ]
                # Combination existed but none strong → unmet all for completeness
                if combos and not best:
                    unmet = [it.item_id for it in session.outfit_items]
                    met = []
                session.last_goal_outcome = compute_goal_outcome(
                    session,
                    complete_outfit=False,
                    partial_products=bool(products),
                    failure_stages={"primary": failure_stage, "details": diag.details},
                    requirements_met=met,
                    requirements_unmet=unmet,
                )

                baseline_strong = sum(len(c.strong) for c in item_cands)
                self._maybe_offer_recovery(
                    session,
                    diag,
                    message,
                    baseline_strong=baseline_strong,
                    baseline_combos=strong_combo,
                )
                if validated_live_offer(session) is not None:
                    action = "ask" if not products else "search"
                elif not products:
                    # Parity with single-item: no orphan search CTA without an offer
                    action = "chat"
        except Exception:
            logger.exception("Outfit recommendation failed")
            action = "chat"
            decision["reply_draft"] = (
                "I hit a problem building an outfit from the catalog. Please try again."
            )
            session.last_goal_outcome = compute_goal_outcome(
                session,
                complete_outfit=False,
                partial_products=False,
                failure_stages={"primary": "exception"},
            )

        session.offer_just_accepted = False
        session.last_combination_judge_invoked = True
        return products, outfits, failure_stage, action, decision, visual_desc

    def _recommend_multi_item(
        self,
        session,
        message: str,
        decision: dict[str, Any],
        visual_desc: str,
    ) -> tuple[list, list, Optional[str], str, dict, str]:
        """
        Shared items + optional coordination_groups.
        Ungrouped: per-item retrieve/judge/select; combination_judge_invoked=false.
        Each group: assemble + judge_outfits for members only.
        Recovery stays item-scoped (failed item_id only).
        """
        from backend.engine.shopping_goal import (
            compute_multi_item_outcome,
            grouped_item_ids,
            independent_item_ids,
            merge_search_evidence,
            new_attempt_id,
            sync_shopping_goal,
        )

        action = "search"
        products: list[dict[str, Any]] = []
        outfits: list[dict[str, Any]] = []
        failure_stage = None
        fp = search_fingerprint(session)
        session.last_search_fingerprint = fp
        sync_shopping_goal(session, goal_intent="continue")
        if session.shopping_goal:
            session.shopping_goal.search_attempt_id = new_attempt_id()

        if len(session.outfit_items) > config.MAX_PRODUCTS:
            session.outfit_items = session.outfit_items[: config.MAX_PRODUCTS]

        per_item_outcomes: list[dict[str, Any]] = []
        group_outcomes: list[dict[str, Any]] = []
        combo_judge = False
        displayed_by: dict[str, list[str]] = {}
        per_item_strong: dict[str, list[str]] = {}

        # --- Independent (ungrouped) items ---
        indep_ids = set(independent_item_ids(session))
        if indep_ids or not session.coordination_groups:
            # If no groups at all, all items are independent
            if not session.coordination_groups:
                indep_ids = {it.item_id for it in session.outfit_items}
            indep_items = [it for it in session.outfit_items if it.item_id in indep_ids]
            if indep_items:
                # Temporarily scope session items for plan/retrieve
                saved = list(session.outfit_items)
                session.outfit_items = indep_items
                try:
                    plans = build_item_plans(session, self.catalog)
                    item_cands = retrieve_for_items(
                        catalog=self.catalog,
                        session=session,
                        plans=plans,
                        shopper_message=message,
                        encoder=self.encoder(),
                    )
                finally:
                    session.outfit_items = saved

                for ic in item_cands:
                    strong_ids = [
                        j.product.product_id
                        for j in ic.strong
                        if getattr(j.product, "product_id", None)
                    ]
                    per_item_strong[ic.item_id] = strong_ids
                    if strong_ids:
                        # Select top strong card for this item
                        j = ic.strong[0]
                        card = self._ground_card(j.product.to_card())
                        if card:
                            card = dict(card)
                            card["role"] = ic.role
                            card["item_id"] = ic.item_id
                            products.append(card)
                            displayed_by.setdefault(ic.item_id, []).append(
                                j.product.product_id
                            )
                        per_item_outcomes.append(
                            {
                                "item_id": ic.item_id,
                                "status": "fulfilled",
                                "product_ids": strong_ids[:3],
                            }
                        )
                    else:
                        per_item_outcomes.append(
                            {
                                "item_id": ic.item_id,
                                "status": "miss",
                                "product_ids": [],
                                "failure_stage": ic.failure or "no_strong",
                            }
                        )
                        if failure_stage is None:
                            failure_stage = ic.failure or "no_strong_for_item"

                # Item-scoped recovery for first failed independent item only
                failed_indep = [
                    o for o in per_item_outcomes if o.get("status") != "fulfilled"
                ]
                if failed_indep and not products:
                    diag = diagnose_outfit_failure(
                        item_cands,
                        None,
                        had_combinations=False,
                        strong_combo_count=0,
                    )
                    diag.fingerprint = fp
                    # Scope CF to failed item
                    diag.details = {
                        **(diag.details or {}),
                        "per_item": [
                            {"item_id": failed_indep[0]["item_id"], "failure": "no_strong"}
                        ],
                    }
                    self._maybe_offer_recovery(
                        session,
                        diag,
                        message,
                        baseline_strong=sum(len(c.strong) for c in item_cands),
                    )

        # --- Coordination groups ---
        for group in session.coordination_groups or []:
            gids = [str(x) for x in (group.get("item_ids") or [])]
            members = [it for it in session.outfit_items if it.item_id in gids]
            if len(members) < 2:
                # Single-member "group" → treat as independent
                continue
            combo_judge = True
            saved = list(session.outfit_items)
            saved_mode = session.recommendation_mode
            session.outfit_items = members
            session.recommendation_mode = "outfit"
            try:
                plans = build_item_plans(session, self.catalog)
                item_cands = retrieve_for_items(
                    catalog=self.catalog,
                    session=session,
                    plans=plans,
                    shopper_message=message,
                    encoder=self.encoder(),
                )
                budget = total_budget(session)
                combos, assemble_fail = assemble_combinations(
                    item_cands,
                    budget_max=budget,
                    max_per_role=4,
                    max_combinations=12,
                )
                best = None
                judged_outfits = []
                if combos:
                    judged_outfits = judge_outfits(
                        combos, session=session, shopper_message=message
                    )
                    best = select_best_outfit(judged_outfits)
                for ic in item_cands:
                    per_item_strong[ic.item_id] = [
                        j.product.product_id
                        for j in ic.strong
                        if getattr(j.product, "product_id", None)
                    ]
                gid = str(group.get("group_id") or "cg")
                if best is not None:
                    pieces = best.combination.pieces[: config.MAX_PRODUCTS]
                    for item_id, role, j in pieces:
                        card = self._ground_card(j.product.to_card())
                        if card:
                            card = dict(card)
                            card["role"] = role
                            card["item_id"] = item_id
                            card["outfitId"] = gid
                            products.append(card)
                            displayed_by.setdefault(item_id, []).append(
                                j.product.product_id
                            )
                        per_item_outcomes.append(
                            {
                                "item_id": item_id,
                                "status": "fulfilled",
                                "product_ids": [j.product.product_id],
                            }
                        )
                    outfits.append(
                        {
                            "outfitId": gid,
                            "completeness": "complete",
                            "group_id": gid,
                            "items": [
                                {
                                    "item_id": iid,
                                    "role": role,
                                    "productId": j.product.product_id,
                                }
                                for iid, role, j in pieces
                            ],
                            "total_price": best.combination.total_price,
                            "compatibility": best.compatibility,
                        }
                    )
                    group_outcomes.append(
                        {"group_id": gid, "status": "fulfilled", "item_ids": gids}
                    )
                else:
                    for iid in gids:
                        if not any(o.get("item_id") == iid for o in per_item_outcomes):
                            per_item_outcomes.append(
                                {
                                    "item_id": iid,
                                    "status": "miss",
                                    "product_ids": per_item_strong.get(iid) or [],
                                    "failure_stage": assemble_fail or "combo_weak",
                                }
                            )
                    group_outcomes.append(
                        {
                            "group_id": gid,
                            "status": "miss",
                            "item_ids": gids,
                            "failure_stage": assemble_fail or "combo_weak",
                        }
                    )
                    failure_stage = failure_stage or assemble_fail or "combo_weak"
                    # Partial cards from strong members without claiming combo success
                    partial = partial_from_strong(
                        item_cands, max_cards=config.MAX_PRODUCTS
                    )
                    if partial:
                        for item_id, role, j in partial.pieces:
                            if any(p.get("item_id") == item_id for p in products):
                                continue
                            card = self._ground_card(j.product.to_card())
                            if card:
                                card = dict(card)
                                card["role"] = role
                                card["item_id"] = item_id
                                products.append(card)
            finally:
                session.outfit_items = saved
                session.recommendation_mode = saved_mode

        # Deduplicate per_item_outcomes by item_id (last wins)
        by_id: dict[str, dict[str, Any]] = {}
        for row in per_item_outcomes:
            by_id[str(row["item_id"])] = row
        per_item_outcomes = list(by_id.values())

        if products:
            session.remember_shown([p["productId"] for p in products if p.get("productId")])
        merge_search_evidence(
            session,
            per_item_strong=per_item_strong,
            displayed_by_item=displayed_by,
        )
        compute_multi_item_outcome(
            session,
            per_item_outcomes=per_item_outcomes,
            combination_judge_invoked=combo_judge,
            coordination_group_outcomes=group_outcomes,
        )
        session.last_combination_judge_invoked = combo_judge
        session.last_failure_stage = failure_stage

        if validated_live_offer(session) is not None and not all(
            o.get("status") == "fulfilled" for o in per_item_outcomes
        ):
            action = "ask" if not products else "search"
        elif not products:
            action = "chat"

        session.offer_just_accepted = False
        return products, outfits, failure_stage, action, decision, visual_desc

    def _maybe_run_subtype_probe(
        self,
        session,
        action: str,
        visual_desc: str,
        decision: dict[str, Any],
    ) -> tuple[str, str, dict[str, Any]]:
        """
        When availability is possible_match, run relationship-specific visual judgment
        (same retrieve+judge path). Gate search on verified vs alternative vs miss.
        """
        from backend.engine.catalog_availability import (
            honest_availability_message,
            resolve_catalog_availability,
            run_default_visual_subtype_probe,
        )

        res = session.last_catalog_resolution or {}
        if res.get("status") != "possible_match":
            # Block unverified recommend claims
            if action == "search" and res.get("status") in {
                "no_verified_match",
                "verification_failed",
                "alternative_only",
            } and not res.get("can_claim_available"):
                lang = session.scalar("language") or "en"
                draft = (decision.get("reply_draft") or "").strip()
                decision = {
                    **decision,
                    "reply_draft": draft
                    or honest_availability_message(session, language=str(lang)),
                }
                return "chat", visual_desc, decision
            return action, visual_desc, decision

        broader = list(
            res.get("exploratory_categories")
            or res.get("broader_candidates")
            or session.pending_broader_candidates
            or []
        )

        def _probe_fn(**kwargs):
            return run_default_visual_subtype_probe(
                encoder=self.encoder(),
                **kwargs,
            )

        probed = resolve_catalog_availability(
            session,
            self.catalog,
            broader_candidates=broader,
            run_visual_probe=True,
            visual_probe_fn=_probe_fn,
            use_cache=False,
        )
        status = probed.get("status")
        if status == "verified_match" and probed.get("can_claim_available"):
            visual_desc = build_visual_search_description(
                session, decision.get("visual_search_description")
            )
            return "search", visual_desc, decision
        lang = session.scalar("language") or "en"
        draft = (decision.get("reply_draft") or "").strip()
        decision = {
            **decision,
            "reply_draft": draft
            or honest_availability_message(session, language=str(lang)),
        }
        # Offer scoped alternative when related-but-different
        if status == "alternative_only":
            from backend.engine.search_diagnosis import SearchDiagnosis

            diag = SearchDiagnosis(
                stage="all_rejected_by_product_judge",
                details={
                    "proposed_alternative_categories": broader,
                    "requested_garment": session.requested_garment,
                },
            )
            self._maybe_offer_recovery(session, diag, session.requested_garment or "", baseline_strong=0)
            if session.pending_offer and not session.pending_offer.consumed:
                return "ask", visual_desc, decision
        return "chat", visual_desc, decision

    def _maybe_offer_recovery(
        self,
        session,
        diag,
        message: str,
        *,
        baseline_strong: int = 0,
        baseline_combos: int = 0,
        baseline_eligible: int = 0,
    ) -> None:
        if session.pending_offer and not session.pending_offer.consumed:
            return
        cf = run_counterfactual_recovery(
            session,
            diag,
            self.catalog,
            message,
            encoder=self.encoder(),
            baseline_strong=baseline_strong,
            baseline_combos=baseline_combos,
            baseline_eligible=baseline_eligible,
        )
        if cf and cf.improved:
            installed = install_recovery_offer(session, diag, cf)
            if installed is None:
                session.last_failure_stage = diag.stage
                session.last_goal_outcome = {
                    **(session.last_goal_outcome or {}),
                    "recovery": {
                        "proposed_action": None,
                        "pending_offer": None,
                        "outcome": "unresolved",
                        "failure_stage": diag.stage,
                    },
                }
        else:
            session.last_failure_stage = diag.stage
            session.last_goal_outcome = {
                **(session.last_goal_outcome or {}),
                "recovery": {
                    "proposed_action": None,
                    "pending_offer": None,
                    "outcome": "unresolved",
                    "failure_stage": diag.stage,
                    "goal_id": session.shopping_goal.goal_id if session.shopping_goal else None,
                },
            }

    def _ground_card(self, card: dict[str, Any]) -> Optional[dict[str, Any]]:
        pid = card.get("productId")
        if not pid or self.catalog.get(pid) is None:
            return None
        product = self.catalog.get(pid)
        assert product is not None
        return product.to_card()


def _is_bare_affirmation(text: str) -> bool:
    t = (text or "").strip().lower()
    return t in {
        "yes",
        "y",
        "sure",
        "ok",
        "okay",
        "haan",
        "ha",
        "হ্যাঁ",
        "no",
        "n",
        "না",
    }


def _looks_like_product_promise(text: str) -> bool:
    t = text.lower()
    cues = [
        "here are",
        "here is",
        "i found",
        "i'll show",
        "showing you",
        "পেয়েছি",
        "দেখালাম",
        "এগুলো",
    ]
    return any(c in t for c in cues)
