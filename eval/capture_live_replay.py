#!/usr/bin/env python3
"""
Capture a live multi-turn Fitting Room session with shopping state,
products, and vision-judge decisions. Also runs generalization probes.

Writes: dynamic_intelligence_live_replay.json (project root)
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
from backend.engine.openai_client import get_client
from backend.engine.pipeline import RecommendationService
from backend.engine.session import SessionStore
from backend import config

OUT_PATH = ROOT / "dynamic_intelligence_live_replay.json"

# Primary six-turn session: Banglish genji → resolve → retrieve → darker → simpler
PRIMARY_TURNS = [
    "ami ki kono blue typer genji dekte pari?",
    "yes",
    "men",
    "t-shirt",
    "egu onek light mone hocche, aro dark blue dekhaw",
    "simpler, not too fancy",
]

GENERALIZATION_SESSIONS = [
    {
        "id": "unseen_banglish_jama",
        "turns": [
            "kalke office e jabo, sober jama lagbe under 2500",
            "men",
        ],
        "notes": "Unseen Banglish 'jama' (clothes) + budget; not in implementation examples",
    },
    {
        "id": "paraphrase_blue_tee",
        "turns": [
            "Need a navy tee for a guy, casual",
        ],
        "notes": "English paraphrase of blue men's T-shirt intent",
    },
    {
        "id": "paraphrase_banglish_tee",
        "turns": [
            "ekta nil rang er tshirt chai for men",
        ],
        "notes": "Banglish paraphrase (nil = blue)",
    },
    {
        "id": "unrelated_while_pending",
        "turns": [
            "wedding e ki porbo jani na, garment undecided",
            "budget max 4000 taka",
            "menswear",
        ],
        "notes": "Unrelated numeric budget while garment still open; then audience",
    },
    {
        "id": "ambiguous_yes_on_choice",
        "turns": [
            "show me something traditional for a festival",
            "yes",
        ],
        "notes": "Bare yes when a choice/clarify is likely pending",
    },
]


_JUDGE_CAPTURE: list[dict[str, Any]] = []


def _capturing_judge(candidates, session, visual_search_description, shopper_message, limit=None):
    judged: list[JudgedProduct] = _orig_judge(
        candidates, session, visual_search_description, shopper_message, limit=limit
    )
    _JUDGE_CAPTURE.append(
        {
            "shopper_message": shopper_message,
            "visual_search_description": visual_search_description,
            "session_snapshot": session.snapshot(),
            "judgments": [
                {
                    "productId": j.product.product_id,
                    "title": j.product.title,
                    "category": j.product.category,
                    "brandName": j.product.brand_name,
                    "price": j.product.price_raw,
                    "fit": j.fit,
                    "reason": j.reason,
                    "retrieval_score": j.retrieval_score,
                    "imageUrl": j.product.primary_image_url,
                    "localImage": str(j.product.local_image_path() or ""),
                }
                for j in judged
            ],
        }
    )
    return judged


def _product_summary(products: list[dict]) -> list[dict]:
    out = []
    for p in products or []:
        out.append(
            {
                "productId": p.get("productId"),
                "title": p.get("title"),
                "category": p.get("category"),
                "brandName": p.get("brandName"),
                "price": p.get("price"),
                "currency": p.get("currency"),
                "imageUrl": p.get("imageUrl"),
                "url": p.get("url"),
                "localImagePath": p.get("localImagePath"),
            }
        )
    return out


def run_session(service: RecommendationService, turns: list[str], label: str) -> dict[str, Any]:
    sid = str(uuid.uuid4())
    turn_rows = []
    for i, msg in enumerate(turns, 1):
        before_judge = len(_JUDGE_CAPTURE)
        result = service.recommend(msg, sid)
        sid = result["session_id"]
        new_judges = _JUDGE_CAPTURE[before_judge:]
        turn_rows.append(
            {
                "turn": i,
                "user_message": msg,
                "assistant_message": result.get("message"),
                "action": result.get("action"),
                "visual_search_description": result.get("visual_search_description"),
                "shopping_state": result.get("session"),
                "products": _product_summary(result.get("products") or []),
                "vision_judge": new_judges[-1] if new_judges else None,
                "vision_judge_calls_this_turn": len(new_judges),
            }
        )
        print(
            f"[{label}] turn {i}: action={result.get('action')} "
            f"products={len(result.get('products') or [])} "
            f"judge_calls={len(new_judges)}"
        )
    return {"session_id": sid, "label": label, "turns": turn_rows}


def visual_blue_audit(products: list[dict], requirement: str) -> list[dict]:
    """Ask vision model whether each final card visibly meets a color/style requirement."""
    if not products:
        return []
    client = get_client()
    audits = []
    for p in products:
        local = p.get("localImagePath")
        image_url = None
        if local and Path(local).exists():
            import base64

            b64 = base64.b64encode(Path(local).read_bytes()).decode("ascii")
            image_url = f"data:image/jpeg;base64,{b64}"
        elif p.get("imageUrl") and str(p["imageUrl"]).startswith("http"):
            image_url = p["imageUrl"]
        elif p.get("productId"):
            # try cache
            cache = config.IMAGE_CACHE_DIR / f"{p['productId']}.jpg"
            if cache.exists():
                import base64

                b64 = base64.b64encode(cache.read_bytes()).decode("ascii")
                image_url = f"data:image/jpeg;base64,{b64}"

        if not image_url:
            audits.append(
                {
                    "productId": p.get("productId"),
                    "title": p.get("title"),
                    "meets_requirement": None,
                    "reason": "no image available for audit",
                }
            )
            continue

        content = [
            {
                "type": "text",
                "text": (
                    f"Requirement: {requirement}\n"
                    f"Product title: {p.get('title')}\n"
                    "Does this garment photograph visibly satisfy the requirement "
                    "(especially color: blue / darker blue as requested)? "
                    'Reply JSON only: {"meets_requirement": true|false, "visible_color": "...", "reason": "..."}'
                ),
            },
            {"type": "image_url", "image_url": {"url": image_url}},
        ]
        try:
            resp = client.chat.completions.create(
                model=config.OPENAI_MODEL,
                messages=[
                    {"role": "system", "content": "You audit clothing photos. JSON only."},
                    {"role": "user", "content": content},
                ],
                max_tokens=200,
                temperature=0,
            )
            raw = (resp.choices[0].message.content or "").strip()
            if raw.startswith("```"):
                raw = "\n".join(ln for ln in raw.splitlines() if not ln.strip().startswith("```"))
            data = json.loads(raw)
        except Exception as exc:
            data = {"meets_requirement": None, "reason": f"audit_failed: {exc}"}
        audits.append(
            {
                "productId": p.get("productId"),
                "title": p.get("title"),
                "imageUrl": p.get("imageUrl"),
                "localImagePath": p.get("localImagePath"),
                **data,
            }
        )
    return audits


def main() -> None:
    global _JUDGE_CAPTURE
    judge_vision.judge_candidates = _capturing_judge
    # pipeline imports judge_candidates by name — patch module used at call time
    import backend.engine.pipeline as pipeline_mod

    pipeline_mod.judge_candidates = _capturing_judge

    catalog = load_catalog()
    if catalog.embeddings is None:
        raise SystemExit("visual index missing")

    service = RecommendationService(catalog, SessionStore())

    print("=== PRIMARY six-turn live session ===")
    _JUDGE_CAPTURE.clear()
    primary = run_session(service, PRIMARY_TURNS, "primary_genji_blue_darker_simpler")

    # Final products from last turn that returned cards, else last turn
    final_products = []
    for t in reversed(primary["turns"]):
        if t["products"]:
            final_products = t["products"]
            break

    print("=== Visual blue/darker audit on final cards ===")
    audit = visual_blue_audit(
        final_products,
        "Men's blue or darker blue T-shirt / casual top; should look blue (preferably darker), not light pastel mismatch or unrelated garment like jeans-only",
    )

    print("=== GENERALIZATION sessions ===")
    generalization = []
    for spec in GENERALIZATION_SESSIONS:
        _JUDGE_CAPTURE.clear()
        row = run_session(service, spec["turns"], spec["id"])
        row["notes"] = spec["notes"]
        # attach judge traces that occurred in this session from turn payloads
        generalization.append(row)

    # Live deployment health ping
    live_health = None
    try:
        import ssl
        import urllib.request

        ctx = ssl._create_unverified_context()
        live_health = json.load(
            urllib.request.urlopen("https://127.0.0.1:8444/health", context=ctx, timeout=5)
        )
    except Exception as exc:
        live_health = {"error": str(exc)}

    payload = {
        "captured_at": datetime.now(timezone.utc).isoformat(),
        "deployment_health": live_health,
        "encoder": catalog.encoder_name,
        "catalog_size": len(catalog),
        "caveat": (
            "Twelve unit tests and a single genji dialogue do not establish dynamic generalization. "
            "This replay captures one primary multi-turn path plus separate generalization probes. "
            "End-to-end recommendation quality depends on vision-judge and visual audit fields below."
        ),
        "primary_session": primary,
        "final_product_visual_audit": {
            "requirement": "blue / darker blue men's top after follow-ups",
            "products_audited": audit,
            "summary": {
                "n_audited": len(audit),
                "n_meet": sum(1 for a in audit if a.get("meets_requirement") is True),
                "n_fail": sum(1 for a in audit if a.get("meets_requirement") is False),
                "n_unknown": sum(1 for a in audit if a.get("meets_requirement") is None),
            },
        },
        "generalization_sessions": generalization,
    }

    OUT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {OUT_PATH}")
    print("visual audit summary:", payload["final_product_visual_audit"]["summary"])


if __name__ == "__main__":
    main()
