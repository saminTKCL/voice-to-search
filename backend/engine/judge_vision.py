from __future__ import annotations

import base64
import json
import logging
import re
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from io import BytesIO
from typing import Any, Optional

from backend import config
from backend.engine.catalog import Product
from backend.engine.openai_client import chat_complete
from backend.engine.retrieve_visual import ScoredProduct
from backend.engine.session import SessionState

logger = logging.getLogger(__name__)

# Vision judge needs enough tokens for ~12 short judgment objects
_JUDGE_MAX_TOKENS = max(int(getattr(config, "OPENAI_MAX_OUTPUT_TOKENS", 1200)), 2500)
_CHUNK_SIZE = 4
# Longest edge for judge uploads — clear enough for fit/color; much smaller payloads
_JUDGE_MAX_EDGE = 768
_JUDGE_JPEG_QUALITY = 85
_JUDGE_IMAGE_CACHE: OrderedDict[str, str] = OrderedDict()
_JUDGE_IMAGE_CACHE_MAX = 256


@dataclass
class JudgedProduct:
    product: Product
    fit: str  # strong | weak | reject | unjudged
    reason: str
    retrieval_score: float


def _cache_judge_image(product_id: str, data_url: str) -> str:
    _JUDGE_IMAGE_CACHE[product_id] = data_url
    _JUDGE_IMAGE_CACHE.move_to_end(product_id)
    while len(_JUDGE_IMAGE_CACHE) > _JUDGE_IMAGE_CACHE_MAX:
        _JUDGE_IMAGE_CACHE.popitem(last=False)
    return data_url


def _image_data_url(product: Product) -> Optional[str]:
    """Local images: JPEG thumbnail for faster vision upload; same judge model/prompt."""
    cached = _JUDGE_IMAGE_CACHE.get(product.product_id)
    if cached:
        _JUDGE_IMAGE_CACHE.move_to_end(product.product_id)
        return cached

    path = product.local_image_path()
    if path and path.exists():
        try:
            from PIL import Image

            with Image.open(path) as im:
                im = im.convert("RGB")
                w, h = im.size
                scale = min(1.0, float(_JUDGE_MAX_EDGE) / float(max(w, h) or 1))
                if scale < 1.0:
                    im = im.resize(
                        (max(1, int(w * scale)), max(1, int(h * scale))),
                        Image.Resampling.LANCZOS,
                    )
                buf = BytesIO()
                im.save(buf, format="JPEG", quality=_JUDGE_JPEG_QUALITY, optimize=True)
                b64 = base64.b64encode(buf.getvalue()).decode("ascii")
                return _cache_judge_image(product.product_id, f"data:image/jpeg;base64,{b64}")
        except Exception as exc:
            logger.debug("judge image resize failed (%s); using raw bytes", exc)
            data = path.read_bytes()
            mime = "image/jpeg"
            if path.suffix.lower() == ".png":
                mime = "image/png"
            elif path.suffix.lower() == ".webp":
                mime = "image/webp"
            b64 = base64.b64encode(data).decode("ascii")
            return _cache_judge_image(product.product_id, f"data:{mime};base64,{b64}")
    url = product.primary_image_url
    return url or None


def _parse_json_block(text: str) -> Any:
    text = text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        lines = [ln for ln in lines if not ln.strip().startswith("```")]
        text = "\n".join(lines).strip()
    return json.loads(text)


def _salvage_judgments(raw: str) -> list[dict[str, Any]]:
    """Extract complete judgment objects even from truncated JSON."""
    found: list[dict[str, Any]] = []
    for m in re.finditer(
        r'\{\s*"productId"\s*:\s*"([^"]+)"\s*,\s*"fit"\s*:\s*"(strong|weak|reject)"\s*,\s*"reason"\s*:\s*"((?:[^"\\]|\\.)*)"\s*\}',
        raw,
        flags=re.DOTALL,
    ):
        found.append(
            {
                "productId": m.group(1),
                "fit": m.group(2),
                "reason": m.group(3),
            }
        )
    if found:
        return found
    # Alternate key order: fit before productId etc. — looser scan
    for m in re.finditer(
        r'\{\s*[^{}]*"productId"\s*:\s*"([^"]+)"[^{}]*"fit"\s*:\s*"(strong|weak|reject)"[^{}]*\}',
        raw,
        flags=re.DOTALL,
    ):
        chunk = m.group(0)
        try:
            obj = json.loads(chunk)
            if isinstance(obj, dict) and obj.get("productId"):
                found.append(obj)
        except Exception:
            found.append(
                {
                    "productId": m.group(1),
                    "fit": m.group(2),
                    "reason": "salvaged_partial",
                }
            )
    return found


def _extract_judgments(raw: str) -> list[dict[str, Any]]:
    try:
        parsed = _parse_json_block(raw)
        judgments = parsed.get("judgments") if isinstance(parsed, dict) else parsed
        if isinstance(judgments, list):
            return [j for j in judgments if isinstance(j, dict)]
    except Exception as exc:
        logger.warning("Vision judge JSON parse failed: %s | raw=%s", exc, raw[:500])
    salvaged = _salvage_judgments(raw)
    if salvaged:
        logger.info("Salvaged %d judgments from truncated judge output", len(salvaged))
    return salvaged


def _build_content(
    batch: list[ScoredProduct],
    session: SessionState,
    visual_search_description: str,
    shopper_message: str,
) -> list[dict[str, Any]]:
    content: list[dict[str, Any]] = [
        {
            "type": "text",
            "text": (
                "You are a fashion visual judge for Fitting Room. "
                "Inspect each product photograph and decide how well it fits the shopper request. "
                "Ignore misleading titles; trust the image for appearance. "
                "Reject nightwear/pajamas for a night-out social occasion. "
                "Reject flashy/ornate looks when the shopper asked for simple/understated. "
                "Do not invent price, stock, fabric, or size. "
                "Keep each reason under 12 words. "
                "Return ONLY JSON: "
                '{"judgments":[{"productId":"...","fit":"strong|weak|reject","reason":"..."}]}'
                f"\n\nShopper message: {shopper_message}"
                f"\nVisual search description: {visual_search_description}"
                f"\nOccasion: {session.scalar('occasion')}"
                f"\nAudience: {session.scalar('audience')}"
                f"\nStyle notes: {session.scalar('style') or session.scalar('visual_notes')}"
                f"\nBudget max BDT: {session.scalar('budget_max')}"
                f"\nColor: {session.scalar('color')}"
                f"\nGarment: {session.scalar('garment')}"
                f"\nWorking assumption: {session.working_assumption}"
                "\n\nCandidates follow as images with metadata."
            ),
        }
    ]
    for scored in batch:
        p = scored.product
        content.append(
            {
                "type": "text",
                "text": (
                    f"productId={p.product_id}\n"
                    f"title={p.title}\nbrand={p.brand_name}\ncategory={p.category}\n"
                    f"price={p.price_raw} {p.currency}\n"
                    f"retrieval_score={scored.combined:.4f}"
                ),
            }
        )
        image = _image_data_url(p)
        if image:
            # Default detail; resized JPEG already limits tokens/transfer without detail=low
            content.append({"type": "image_url", "image_url": {"url": image}})
        else:
            content.append(
                {"type": "text", "text": "(no image available — reject unless title clearly fits)"}
            )
    return content


def _judge_batch(
    batch: list[ScoredProduct],
    session: SessionState,
    visual_search_description: str,
    shopper_message: str,
) -> list[JudgedProduct]:
    content = _build_content(batch, session, visual_search_description, shopper_message)
    response = chat_complete(
        messages=[
            {
                "role": "system",
                "content": "You evaluate clothing photos for shopping relevance. Reply with JSON only.",
            },
            {"role": "user", "content": content},
        ],
        max_tokens=_JUDGE_MAX_TOKENS,
        temperature=0.2,
        model=config.OPENAI_JUDGE_MODEL,
        reasoning_effort=config.OPENAI_JUDGE_REASONING_EFFORT,
    )
    raw = response.choices[0].message.content or "{}"
    judgments = _extract_judgments(raw)
    by_id = {j.get("productId"): j for j in judgments if j.get("productId")}

    out: list[JudgedProduct] = []
    for scored in batch:
        j = by_id.get(scored.product.product_id)
        if not j:
            out.append(
                JudgedProduct(
                    product=scored.product,
                    fit="unjudged",
                    reason="missing_or_malformed_judge_output",
                    retrieval_score=scored.combined,
                )
            )
            continue
        fit = str(j.get("fit") or "").lower()
        if fit not in {"strong", "weak", "reject"}:
            fit = "unjudged"
            reason = "invalid_fit_label"
        else:
            reason = str(j.get("reason") or "no judge reason")
        out.append(
            JudgedProduct(
                product=scored.product,
                fit=fit,
                reason=reason,
                retrieval_score=scored.combined,
            )
        )
    return out


def judge_candidates(
    candidates: list[ScoredProduct],
    session: SessionState,
    visual_search_description: str,
    shopper_message: str,
    limit: int | None = None,
) -> list[JudgedProduct]:
    import time

    limit = limit or config.JUDGE_TOP_K
    batch = candidates[:limit]
    if not batch:
        return []

    t0 = time.perf_counter()
    # First try full batch; if too many unjudged, retry missing in small chunks
    out = _judge_batch(batch, session, visual_search_description, shopper_message)
    strong_n = sum(1 for j in out if (j.fit or "").lower() == "strong")
    unjudged_ids = {j.product.product_id for j in out if j.fit == "unjudged"}
    # Enough strong picks for MAX_PRODUCTS — skip expensive retry round-trips
    if not unjudged_ids or strong_n >= config.MAX_PRODUCTS:
        logger.info(
            "judge_ms=%s batch=%s strong=%s retry=skipped model=%s effort=%s",
            int((time.perf_counter() - t0) * 1000),
            len(batch),
            strong_n,
            config.OPENAI_JUDGE_MODEL,
            config.OPENAI_JUDGE_REASONING_EFFORT,
        )
        return out

    by_id = {j.product.product_id: j for j in out}
    missing = [s for s in batch if s.product.product_id in unjudged_ids]
    chunks = [
        missing[i : i + _CHUNK_SIZE] for i in range(0, len(missing), _CHUNK_SIZE)
    ]

    def _merge_retry(retried: list[JudgedProduct]) -> None:
        for j in retried:
            if j.fit != "unjudged" or by_id[j.product.product_id].fit == "unjudged":
                by_id[j.product.product_id] = j

    if len(chunks) <= 1:
        for chunk in chunks:
            _merge_retry(
                _judge_batch(chunk, session, visual_search_description, shopper_message)
            )
    else:
        # Same model/prompt per chunk — parallelize only the retry round-trips
        with ThreadPoolExecutor(max_workers=min(3, len(chunks))) as pool:
            futs = [
                pool.submit(
                    _judge_batch,
                    chunk,
                    session,
                    visual_search_description,
                    shopper_message,
                )
                for chunk in chunks
            ]
            for fut in as_completed(futs):
                _merge_retry(fut.result())

    logger.info(
        "judge_ms=%s batch=%s strong=%s retry=yes model=%s effort=%s",
        int((time.perf_counter() - t0) * 1000),
        len(batch),
        strong_n,
        config.OPENAI_JUDGE_MODEL,
        config.OPENAI_JUDGE_REASONING_EFFORT,
    )
    return [by_id[s.product.product_id] for s in batch]
