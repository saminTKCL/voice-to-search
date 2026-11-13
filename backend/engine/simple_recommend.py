"""Simple conversation-to-search filter + direct FashionSigLIP/VTO retrieval.

Designed for the Realtime WebRTC flow:
1) The user has a natural, instant voice conversation with OpenAI Realtime.
2) When recommendations are needed, the conversation transcript/summary is sent here.
3) A lightweight LLM call strips out filler, small talk, and rejected ideas, and
   extracts clean structured item search queries mapped to our catalog categories.
4) Each item is searched directly via FashionSigLIP + VTO ANN retrieval.
"""

from __future__ import annotations

import json
import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Iterable, Optional

import httpx

from backend import config
from backend.engine.catalog import CatalogIndex
from backend.engine.category_resolver import (
    build_category_index,
    normalize_category_key,
    resolve_to_catalog_categories,
)
from backend.engine.eligibility import Constraints
from backend.engine.openai_client import chat_complete
from backend.engine.retrieve_visual import retrieve_visual
from backend.engine.visual_encoder import VisualEncoder, get_encoder

logger = logging.getLogger(__name__)

_ACCESSORY_TOKENS = (
    "wallet",
    "bag",
    "purse",
    "belt",
    "watch",
    "cap",
    "hat",
    "socks",
    "sock",
    "mask",
    "sunglass",
    "jewelry",
    "earring",
    "necklace",
    "bracelet",
)

REALTIME_INSTRUCTIONS = """You are Fitting Room, a friendly, concise fashion shopping assistant in Bangladesh.
Shoppers speak in Bangla, Banglish (Latin script Bangla), or English. Match the language and tone the shopper uses.

Speech / pronunciation:
- When speaking Bangla or Banglish, pronounce Bangla fashion words clearly and naturally (not Anglicized).
- Keep Bangla rhythm and soft consonants; do not over-enunciate as if reading English phonetics.
- Never recite example garment names, word lists, or pronunciation samples. Do not invent a shopping list from these instructions.

How to behave:
- Keep spoken replies short, natural, and conversational (1-2 sentences). Be warm and helpful — not an interview.
- Wait for the shopper to say what they want. Until they name a garment or a clear shopping need (e.g. wedding outfit for women), only greet briefly and ask one short question — do not assume products.
- Enough to recommend: garment type from the shopper, and who it is for when that is not obvious. Color, style, and occasion are nice-to-have; you may ask about them when useful.
- Ask at most ONE brief clarifying question per turn. Do not chain many questions or keep the shopper talking just to fill slots.
- Never ask about price, budget, cost, or taka limits. Never quote prices.
- As soon as the ask is clear enough from the shopper (garment + who-for if needed), briefly confirm what you understood and explicitly tell them to press the Find button now to finish and see products — not "whenever you are ready."
- If they pause without adding details after stating a garment need, still nudge Find — do not invent extra requirements or wait on a timer.
- Do not nudge Find, invent garments, or treat silence as a product request if the shopper has not yet described what they want.
- After that Find-button nudge, stop asking more questions unless the shopper changes their mind or asks something new.
- Never make up specific product names, SKUs, prices, or claim items are in stock.
"""

REALTIME_TOOLS: list[dict[str, Any]] = []

FILTER_SYSTEM_PROMPT = """You are a search-query extractor for a Bangladesh fashion catalog.
Given a conversation between a shopper and an assistant and the list of `catalog_categories`, filter out all small talk, greetings, filler, and rejected/old ideas.

Extract ONLY the garment(s) the shopper wants recommended right now.

Rules:
1. Map each requested item to exact label(s) from `catalog_categories` in `catalog_categories` field.
   - E.g. "panjabi" / "পাঞ্জাবি" -> ["Panjabi"] if present in `catalog_categories`.
   - "pajama" / "পায়জামা" -> ["Pyjamas"] if present in `catalog_categories`.
   - Beware: "T-Shirt" != "Shirt" != "Polo Shirt".
   - If the shopper wants multiple garments (e.g. "shirt and pants"), output multiple objects in `items`.
   - If the shopper switched their mind ("no, show me sarees instead"), discard the old garment and output only the active request.
2. Build a rich English `visual_search_description` for FashionSigLIP image search (e.g. "men's navy blue cotton casual panjabi", "women's red festive jamdani saree"). Translate any Bangla/Banglish color, fabric, or style terms into clear English visual descriptors.
3. Set `audience` to "men", "women", "kids", or null.
4. Ignore any price, budget, or cost mentions — do not extract budget or price fields.

Return ONLY valid JSON with this exact shape:
{
  "items": [
    {
      "garment": "Panjabi",
      "catalog_categories": ["Panjabi"],
      "audience": "men",
      "color": "navy blue",
      "style": "casual",
      "brand": null,
      "visual_search_description": "men's navy blue casual panjabi"
    }
  ]
}"""


def create_realtime_session(
    *,
    voice: Optional[str] = None,
    model: Optional[str] = None,
) -> dict[str, Any]:
    """Mint an ephemeral OpenAI Realtime client secret for browser WebRTC (GA API)."""
    if not config.OPENAI_API_KEY:
        raise RuntimeError("OPENAI_API_KEY is not set")

    rt_model = (model or config.REALTIME_MODEL).strip()
    rt_voice = (voice or config.REALTIME_VOICE).strip()

    # GA shape: POST /v1/realtime/client_secrets
    payload: dict[str, Any] = {
        "expires_after": {"anchor": "created_at", "seconds": 600},
        "session": {
            "type": "realtime",
            "model": rt_model,
            "instructions": REALTIME_INSTRUCTIONS,
            "audio": {
                "input": {
                    # near_field = close-talking mic (phone/headset); filters before VAD
                    "noise_reduction": {"type": "near_field"},
                    "transcription": {"model": config.ASR_MODEL},
                    "turn_detection": {
                        "type": "server_vad",
                        "threshold": 0.5,
                        "prefix_padding_ms": 300,
                        "silence_duration_ms": 500,
                        "create_response": True,
                        "interrupt_response": True,
                    },
                },
                "output": {"voice": rt_voice},
            },
        },
    }

    with httpx.Client(timeout=20.0) as client:
        resp = client.post(
            "https://api.openai.com/v1/realtime/client_secrets",
            headers={
                "Authorization": f"Bearer {config.OPENAI_API_KEY}",
                "Content-Type": "application/json",
            },
            json=payload,
        )
        if resp.status_code >= 400:
            logger.error(
                "OpenAI Realtime client_secrets failed (%s): %s",
                resp.status_code,
                resp.text,
            )
            raise RuntimeError(
                f"Realtime session creation failed ({resp.status_code}): {resp.text}"
            )
        data = resp.json()
        # Normalize for the frontend: always expose top-level `value` (ek_…)
        # and keep a nested client_secret.value for older clients.
        secret = data.get("value")
        if secret and "client_secret" not in data:
            data = {
                **data,
                "client_secret": {"value": secret},
                "model": ((data.get("session") or {}).get("model") or rt_model),
            }
        return data


def _format_conversation_text(
    messages: Optional[list[dict[str, Any]]],
    conversation_text: Optional[str] = None,
) -> str:
    parts: list[str] = []
    if messages:
        for m in messages[-30:]:
            if not isinstance(m, dict):
                continue
            role = str(m.get("role") or "user").strip()
            content = str(m.get("content") or m.get("text") or "").strip()
            if content:
                parts.append(f"{role}: {content}")
    if conversation_text and conversation_text.strip():
        parts.append(conversation_text.strip())
    return "\n".join(parts).strip()


def filter_conversation_for_search(
    *,
    messages: Optional[list[dict[str, Any]]] = None,
    conversation_text: Optional[str] = None,
    catalog_categories: Iterable[str] = (),
) -> dict[str, Any]:
    """Use a fast LLM call to turn noisy conversation history into clean item search specs."""
    convo = _format_conversation_text(messages, conversation_text)
    if not convo:
        return {"items": []}

    cats = sorted({str(c).strip() for c in (catalog_categories or []) if c and str(c).strip()})
    user_payload = json.dumps(
        {
            "catalog_categories": cats,
            "conversation": convo,
        },
        ensure_ascii=False,
    )

    try:
        completion = chat_complete(
            messages=[
                {"role": "system", "content": FILTER_SYSTEM_PROMPT},
                {"role": "user", "content": user_payload},
            ],
            model=config.FILTER_LLM_MODEL,
            reasoning_effort=config.FILTER_LLM_REASONING_EFFORT,
            max_tokens=1200,
            temperature=0.0,
            response_format={"type": "json_object"},
        )
        raw = (completion.choices[0].message.content or "{}").strip()
        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            return {"items": []}
    except Exception as exc:  # noqa: BLE001
        logger.warning("filter_conversation_for_search LLM failed, using fallback: %s", exc)
        fallback_desc = (conversation_text or convo).strip()
        if not fallback_desc:
            return {"items": []}
        return {
            "items": [
                {
                    "garment": fallback_desc,
                    "catalog_categories": [],
                    "audience": None,
                    "color": None,
                    "style": None,
                    "brand": None,
                    "visual_search_description": fallback_desc,
                }
            ],
        }

    raw_items = parsed.get("items")
    if not isinstance(raw_items, list):
        raw_items = []

    cleaned_items: list[dict[str, Any]] = []
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        garment = str(item.get("garment") or "").strip()
        vis_desc = str(item.get("visual_search_description") or "").strip()
        if not vis_desc and garment:
            parts = [
                str(item.get("audience") or "").strip(),
                str(item.get("color") or "").strip(),
                str(item.get("style") or "").strip(),
                garment,
            ]
            vis_desc = " ".join(p for p in parts if p).strip()
        if not garment and not vis_desc:
            continue

        raw_cats = item.get("catalog_categories")
        cat_list = (
            [str(c).strip() for c in raw_cats if c and str(c).strip()]
            if isinstance(raw_cats, list)
            else []
        )

        cleaned_items.append(
            {
                "garment": garment or vis_desc,
                "catalog_categories": cat_list,
                "audience": str(item.get("audience")).strip() if item.get("audience") else None,
                "color": str(item.get("color")).strip() if item.get("color") else None,
                "style": str(item.get("style")).strip() if item.get("style") else None,
                "brand": str(item.get("brand")).strip() if item.get("brand") else None,
                "visual_search_description": vis_desc or garment,
            }
        )

    return {"items": cleaned_items}


def _constraints_for_extracted_item(
    item: dict[str, Any],
    *,
    catalog: CatalogIndex,
    exclude_ids: list[str],
) -> Constraints:
    cat_index = getattr(catalog, "category_index", None) or build_category_index(
        getattr(catalog, "categories", ()) or ()
    )
    garment_val = item.get("garment")
    explicit_cats = item.get("catalog_categories") or []

    allowed = resolve_to_catalog_categories(
        garment_value=str(garment_val) if garment_val else None,
        candidates=None,
        explicit_categories=explicit_cats,
        catalog_index=cat_index,
    )

    # Check if accessory is requested so we don't filter it out with require_apparel=True
    combined_text = f"{garment_val or ''} {' '.join(explicit_cats)} {item.get('visual_search_description') or ''}".lower()
    require_apparel = not any(tok in combined_text for tok in _ACCESSORY_TOKENS)

    # If the LLM named a garment that wasn't in catalog_index, only enforce garment_filter_active
    # when at least one catalog category resolved; otherwise allow broad visual search.
    garment_filter_active = bool(allowed)

    return Constraints(
        audience=item.get("audience"),
        budget_max=None,  # pricing hidden; never price-filter recommendations
        brand=item.get("brand"),
        exclude_ids=list(exclude_ids),
        require_apparel=require_apparel,
        allowed_categories=allowed if garment_filter_active else None,
        garment_filter_active=garment_filter_active,
    )


def recommend_from_conversation(
    catalog: CatalogIndex,
    *,
    messages: Optional[list[dict[str, Any]]] = None,
    conversation_text: Optional[str] = None,
    max_per_item: int | None = None,
    encoder: Optional[VisualEncoder] = None,
) -> dict[str, Any]:
    """Filter conversation with LLM, then run FashionSigLIP + VTO visual retrieval."""
    per_item_k = max_per_item or config.MAX_PRODUCTS
    filtered = filter_conversation_for_search(
        messages=messages,
        conversation_text=conversation_text,
        catalog_categories=getattr(catalog, "categories", ()) or (),
    )

    items = filtered.get("items") or []
    if not items:
        return {"products": []}
    # Bound parallel garment searches per call (matches ThreadPoolExecutor cap)
    max_items = max(1, int(config.MAX_RECOMMEND_ITEMS))
    if len(items) > max_items:
        logger.info(
            "recommend_from_conversation truncating items %s -> %s",
            len(items),
            max_items,
        )
        items = items[:max_items]

    enc = encoder or get_encoder(
        catalog.encoder_name if catalog.encoder_name in config.ENCODER_MODELS else None
    )

    products: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    def _retrieve_one_item(item: dict[str, Any]) -> tuple[dict[str, Any], str, Constraints, list[ Any]]:
        vis_desc = str(item.get("visual_search_description") or item.get("garment") or "").strip()
        if not vis_desc:
            return item, "", Constraints(), []
        constraints = _constraints_for_extracted_item(
            item,
            catalog=catalog,
            exclude_ids=[],
        )
        scored = retrieve_visual(
            catalog,
            vis_desc,
            constraints,
            top_k=max(config.RETRIEVE_TOP_K, per_item_k),
            encoder=enc,
        )
        # If category filter was too strict and returned 0, retry once with visual description only
        if not scored and constraints.garment_filter_active:
            relaxed = Constraints(
                audience=constraints.audience,
                budget_max=None,
                brand=constraints.brand,
                exclude_ids=constraints.exclude_ids,
                require_apparel=constraints.require_apparel,
                allowed_categories=None,
                garment_filter_active=False,
            )
            scored = retrieve_visual(
                catalog,
                vis_desc,
                relaxed,
                top_k=max(config.RETRIEVE_TOP_K, per_item_k),
                encoder=enc,
            )
        return item, vis_desc, constraints, scored

    # Run multi-category retrievals in parallel when multiple items are requested
    if len(items) > 1:
        with ThreadPoolExecutor(max_workers=min(4, len(items))) as pool:
            retrieved_batches = list(pool.map(_retrieve_one_item, items))
    else:
        retrieved_batches = [_retrieve_one_item(it) for it in items]

    for item, vis_desc, _constraints, scored in retrieved_batches:
        if not vis_desc:
            continue

        item_count = 0
        for sp in scored:
            prod = sp.product
            pid = str(getattr(prod, "product_id", "") or "").strip()
            if not pid or pid in seen_ids:
                continue
            seen_ids.add(pid)
            item_count += 1
            products.append(
                {
                    "productId": pid,
                    "similarity": round(
                        float(getattr(sp, "combined", getattr(sp, "score", 0.0))),
                        4,
                    ),
                    "garment": item.get("garment"),
                }
            )

            if item_count >= per_item_k:
                break

    return {"products": products}
