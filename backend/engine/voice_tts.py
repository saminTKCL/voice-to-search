from __future__ import annotations

import logging
import re
import time

from backend import config
from backend.engine.openai_client import get_client

logger = logging.getLogger(__name__)

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?।؟!])\s+")
last_tts_ms: int | None = None


def speakable_excerpt(text: str, *, max_chars: int = 220, max_sentences: int = 2) -> str:
    """Shorten reply for faster TTS; full message still shown in the UI."""
    raw = (text or "").strip()
    if not raw:
        return ""
    parts = [p.strip() for p in _SENTENCE_SPLIT.split(raw) if p.strip()]
    if not parts:
        excerpt = raw
    else:
        excerpt = " ".join(parts[: max(1, max_sentences)])
    if len(excerpt) > max_chars:
        excerpt = excerpt[: max_chars - 1].rstrip() + "…"
    return excerpt


def synthesize_speech(text: str, model: str | None = None, voice: str | None = None) -> bytes:
    global last_tts_ms
    client = get_client()
    spoken = speakable_excerpt(text)
    if not spoken:
        last_tts_ms = 0
        return b""
    t0 = time.perf_counter()
    base = {
        "model": model or config.TTS_MODEL,
        "voice": voice or config.TTS_VOICE,
        "input": spoken,
        "response_format": "mp3",
    }
    try:
        response = client.audio.speech.create(**base, speed=1.05)
    except Exception as exc:
        logger.debug("tts with speed failed (%s); retrying plain", exc)
        response = client.audio.speech.create(**base)
    audio = response.content
    last_tts_ms = int((time.perf_counter() - t0) * 1000)
    logger.info(
        "tts_ms=%s model=%s chars_in=%s chars_spoken=%s bytes=%s",
        last_tts_ms,
        base["model"],
        len(text or ""),
        len(spoken),
        len(audio or b""),
    )
    return audio
