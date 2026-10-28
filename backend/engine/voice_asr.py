from __future__ import annotations

import io
import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any

from backend import config
from backend.engine.openai_client import chat_complete, get_client

logger = logging.getLogger(__name__)

_BN_RE = re.compile(r"[\u0980-\u09FF]")

ASR_MODEL = os.getenv("ASR_MODEL", "").strip() or config.ASR_MODEL
ASR_NORMALIZE = str(os.getenv("ASR_NORMALIZE", config.ASR_NORMALIZE)).strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}

# Keep fashion bias — quality for BD clothing terms; do not remove for speed.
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


def _audio_file_tuple(payload: bytes, filename: str | None) -> tuple[str, io.BytesIO, str]:
    name = Path(filename or "speech.webm").name or "speech.webm"
    if not Path(name).suffix:
        name = f"{name}.webm"
    suffix = Path(name).suffix.lower()
    mime = {
        ".webm": "audio/webm",
        ".wav": "audio/wav",
        ".mp3": "audio/mpeg",
        ".m4a": "audio/mp4",
        ".ogg": "audio/ogg",
        ".mp4": "audio/mp4",
    }.get(suffix, "application/octet-stream")
    return (name, io.BytesIO(payload), mime)


def transcribe_audio(payload: bytes, filename: str | None = None) -> dict[str, Any]:
    """Transcribe with fashion prompt; in-memory upload (no disk) — same ASR quality, less I/O."""
    client = get_client()
    t0 = time.perf_counter()
    name, buf, mime = _audio_file_tuple(payload, filename)

    def _call(*, with_prompt: bool):
        buf.seek(0)
        kwargs: dict[str, Any] = {
            "model": ASR_MODEL,
            "file": (name, buf, mime),
            "response_format": "json",
        }
        if with_prompt:
            kwargs["prompt"] = FASHION_PROMPT
        return client.audio.transcriptions.create(**kwargs)

    try:
        result = _call(with_prompt=True)
    except Exception as exc:
        logger.warning("ASR with prompt failed (%s); retrying plain once", exc)
        result = _call(with_prompt=False)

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

    asr_ms = int((time.perf_counter() - t0) * 1000)
    logger.info(
        "asr_ms=%s model=%s bytes=%s chars=%s lang=%s",
        asr_ms,
        ASR_MODEL,
        len(payload or b""),
        len(transcript_raw or ""),
        language,
    )
    return {
        "transcript": transcript,
        "transcript_raw": transcript_raw,
        "transcript_normalized": transcript_normalized,
        "language": language,
        "asr_model": ASR_MODEL,
        "asr_ms": asr_ms,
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
            reasoning_effort="minimal",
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
