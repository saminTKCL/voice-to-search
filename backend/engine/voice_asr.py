from __future__ import annotations

import json
import logging
import os
import re
import tempfile
from pathlib import Path
from typing import Any

from backend import config
from backend.engine.openai_client import chat_complete, get_client

logger = logging.getLogger(__name__)

_BN_RE = re.compile(r"[\u0980-\u09FF]")

ASR_MODEL = os.getenv("ASR_MODEL", "gpt-transcribe")
ASR_NORMALIZE = os.getenv("ASR_NORMALIZE", "0").strip() in {"1", "true", "yes"}

FASHION_PROMPT = (
    "Bangladesh fashion shopping voice note. "
    "May mix English, Bengali, and Banglish. "
    "Clothing terms may include genji, panjabi, kamiz, saree, salwar, t-shirt, shirt, jeans. "
    "Colors, occasions, menswear, womenswear, kids. "
    "Transcribe faithfully; do not translate away Bangla or Banglish."
)


def _language_from_text(text: str, whisper_language: str | None = None) -> str:
    if _BN_RE.search(text):
        return "bn"
    if whisper_language:
        code = str(whisper_language).lower()
        if code.startswith("bn") or "bengali" in code:
            return "bn"
        if code.startswith("en"):
            return "en"
    return "en"


def transcribe_audio(payload: bytes, filename: str | None = None) -> dict[str, Any]:
    suffix = Path(filename or "audio.webm").suffix or ".webm"
    client = get_client()
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=True) as tmp:
        tmp.write(payload)
        tmp.flush()
        with open(tmp.name, "rb") as audio_f:
            # gpt-transcribe supports json|text (not verbose_json)
            kwargs: dict[str, Any] = {
                "model": ASR_MODEL,
                "file": audio_f,
                "response_format": "json",
                "prompt": FASHION_PROMPT,
            }
            try:
                result = client.audio.transcriptions.create(**kwargs)
            except Exception as exc:
                logger.warning("gpt-transcribe with prompt failed (%s); retrying plain", exc)
                audio_f.seek(0)
                result = client.audio.transcriptions.create(
                    model=ASR_MODEL,
                    file=audio_f,
                    response_format="json",
                )

    if isinstance(result, dict):
        transcript_raw = (result.get("text") or "").strip()
        whisper_lang = result.get("language")
    else:
        transcript_raw = (getattr(result, "text", None) or "").strip()
        whisper_lang = getattr(result, "language", None)
    language = _language_from_text(transcript_raw, whisper_lang)

    transcript_normalized = None
    transcript = transcript_raw
    if ASR_NORMALIZE and transcript_raw:
        transcript_normalized = _conservative_normalize(transcript_raw, language)
        if transcript_normalized:
            transcript = transcript_normalized

    return {
        "transcript": transcript,
        "transcript_raw": transcript_raw,
        "transcript_normalized": transcript_normalized,
        "language": language,
        "asr_model": ASR_MODEL,
    }


def _conservative_normalize(raw: str, language: str) -> str | None:
    """Repair obvious ASR noise only; must not invent shopping constraints."""
    prompt = {
        "raw_transcript": raw,
        "language_hint": language,
        "rules": [
            "Fix only clear speech-to-text garbling.",
            "Do not add garment, color, gender, age, brand, price, or occasion not supported by the raw text.",
            "If a critical word is unclear, leave it as in the raw transcript.",
            "Return JSON {normalized: string|null}. null means keep raw unchanged.",
        ],
    }
    try:
        resp = chat_complete(
            messages=[
                {
                    "role": "system",
                    "content": "You conservatively repair ASR text for BD fashion shopping. JSON only.",
                },
                {"role": "user", "content": json.dumps(prompt, ensure_ascii=False)},
            ],
            max_tokens=300,
            temperature=0,
            # ASR repair is latency-sensitive; keep thinking off even if global default is on
            reasoning_effort="none",
        )
        text = (resp.choices[0].message.content or "").strip()
        if text.startswith("```"):
            text = "\n".join(ln for ln in text.splitlines() if not ln.strip().startswith("```"))
        data = json.loads(text)
        norm = data.get("normalized")
        if not norm or not str(norm).strip():
            return None
        return str(norm).strip()
    except Exception as exc:
        logger.warning("ASR normalize skipped: %s", exc)
        return None
