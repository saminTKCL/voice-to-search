from __future__ import annotations

import base64
import json
import logging
import re
from dataclasses import dataclass
from typing import Any, Optional

from backend import config
from backend.engine.openai_client import chat_complete
from backend.engine.outfit_assemble import OutfitCombination
from backend.engine.session import SessionState

logger = logging.getLogger(__name__)


@dataclass
class JudgedOutfit:
    combination: OutfitCombination
    fit: str  # strong | weak | reject | unjudged
    compatibility: str = ""
    situational: str = ""
    reason: str = ""
    preference_fit: float = 0.0  # 0-1 from model if provided


def _image_data_url(product) -> Optional[str]:
    path = product.local_image_path()
    if path and path.exists():
        data = path.read_bytes()
        mime = "image/jpeg"
        if path.suffix.lower() == ".png":
            mime = "image/png"
        elif path.suffix.lower() == ".webp":
            mime = "image/webp"
        b64 = base64.b64encode(data).decode("ascii")
        return f"data:{mime};base64,{b64}"
    return product.primary_image_url or None


def _parse_json(text: str) -> Any:
    text = text.strip()
    if text.startswith("```"):
        lines = [ln for ln in text.splitlines() if not ln.strip().startswith("```")]
        text = "\n".join(lines).strip()
    return json.loads(text)


def _salvage_outfits(raw: str) -> list[dict[str, Any]]:
    found = []
    for m in re.finditer(
        r'\{\s*"outfit_index"\s*:\s*(\d+)\s*,\s*"fit"\s*:\s*"(strong|weak|reject)"',
        raw,
    ):
        found.append(
            {
                "outfit_index": int(m.group(1)),
                "fit": m.group(2),
                "reason": "salvaged",
                "compatibility": "",
                "situational": "",
                "preference_fit": 0.5 if m.group(2) == "strong" else 0.2,
            }
        )
    return found


def judge_outfits(
    combinations: list[OutfitCombination],
    *,
    session: SessionState,
    shopper_message: str,
) -> list[JudgedOutfit]:
    """
    Combination-level vision judge: compatibility + situational suitability.
    Does not re-check catalog eligibility (already enforced).
    Ranking uses preference_fit from the judge — not mean SigLIP.
    """
    if not combinations:
        return []

    content: list[dict[str, Any]] = [
        {
            "type": "text",
            "text": (
                "You judge complete clothing outfits for Fitting Room.\n"
                "Each candidate is a set of product photographs that already passed "
                "individual suitability gates.\n"
                "For each outfit evaluate THREE aspects:\n"
                "1) product roles are present as labeled\n"
                "2) outfit compatibility: color harmony, styling, decoration, formality match\n"
                "3) situational suitability: occasion and shopper preferences\n"
                "Return ONLY JSON:\n"
                '{"judgments":[{"outfit_index":0,"fit":"strong|weak|reject",'
                '"compatibility":"...","situational":"...","preference_fit":0.0,'
                '"reason":"short"}]}\n'
                "preference_fit is 0-1 how well the combo matches the request.\n"
                "Do not invent prices or stock. Keep reasons under 15 words.\n"
                f"Shopper message: {shopper_message}\n"
                f"Occasion: {session.scalar('occasion')}\n"
                f"Audience: {session.scalar('audience')}\n"
                f"Style notes: {session.scalar('style') or session.scalar('visual_notes')}\n"
                f"Budget max (total outfit BDT): {session.scalar('budget_max')}\n"
            ),
        }
    ]

    for idx, combo in enumerate(combinations):
        content.append(
            {
                "type": "text",
                "text": f"--- outfit_index={idx} total_price={combo.total_price} ---",
            }
        )
        for item_id, role, judged in combo.pieces:
            p = judged.product
            content.append(
                {
                    "type": "text",
                    "text": (
                        f"item_id={item_id} role={role} productId={p.product_id}\n"
                        f"title={p.title} category={p.category} price={p.price_raw}"
                    ),
                }
            )
            image = _image_data_url(p)
            if image:
                content.append({"type": "image_url", "image_url": {"url": image}})
            else:
                content.append({"type": "text", "text": "(no image)"})

    response = chat_complete(
        messages=[
            {
                "role": "system",
                "content": "You evaluate outfit photographs together. JSON only.",
            },
            {"role": "user", "content": content},
        ],
        max_tokens=max(config.OPENAI_MAX_OUTPUT_TOKENS, 1500),
        temperature=0.2,
        model=config.OPENAI_JUDGE_MODEL,
        reasoning_effort=config.OPENAI_JUDGE_REASONING_EFFORT,
    )
    raw = response.choices[0].message.content or "{}"
    judgments: list[dict[str, Any]] = []
    try:
        parsed = _parse_json(raw)
        judgments = parsed.get("judgments") if isinstance(parsed, dict) else parsed
        if not isinstance(judgments, list):
            judgments = []
    except Exception as exc:
        logger.warning("Outfit judge parse failed: %s | %s", exc, raw[:400])
        judgments = _salvage_outfits(raw)

    by_idx = {
        int(j.get("outfit_index")): j
        for j in judgments
        if isinstance(j, dict) and j.get("outfit_index") is not None
    }

    out: list[JudgedOutfit] = []
    for idx, combo in enumerate(combinations):
        j = by_idx.get(idx)
        if not j:
            out.append(
                JudgedOutfit(
                    combination=combo,
                    fit="unjudged",
                    reason="missing_outfit_judge_output",
                )
            )
            continue
        fit = str(j.get("fit") or "").lower()
        if fit not in {"strong", "weak", "reject"}:
            fit = "unjudged"
        try:
            pref = float(j.get("preference_fit") if j.get("preference_fit") is not None else 0.5)
        except (TypeError, ValueError):
            pref = 0.5
        out.append(
            JudgedOutfit(
                combination=combo,
                fit=fit,
                compatibility=str(j.get("compatibility") or ""),
                situational=str(j.get("situational") or ""),
                reason=str(j.get("reason") or ""),
                preference_fit=pref,
            )
        )
    return out


def select_best_outfit(judged: list[JudgedOutfit]) -> Optional[JudgedOutfit]:
    strong = [j for j in judged if j.fit == "strong"]
    if not strong:
        return None
    strong.sort(key=lambda j: j.preference_fit, reverse=True)
    return strong[0]
