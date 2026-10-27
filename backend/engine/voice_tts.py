from __future__ import annotations

from backend import config
from backend.engine.openai_client import get_client


def synthesize_speech(text: str, model: str | None = None, voice: str | None = None) -> bytes:
    client = get_client()
    response = client.audio.speech.create(
        model=model or config.TTS_MODEL,
        voice=voice or config.TTS_VOICE,
        input=text,
        response_format="mp3",
    )
    return response.content
