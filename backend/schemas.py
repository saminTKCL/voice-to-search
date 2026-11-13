from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field


class HealthResponse(BaseModel):
    status: str = Field(description="ok when ready to serve; starting otherwise")

    model_config = ConfigDict(json_schema_extra={"example": {"status": "ok"}})



class RealtimeSessionRequest(BaseModel):
    voice: Optional[str] = Field(
        default=None,
        description="Realtime output voice override (server default if omitted)",
        examples=["marin"],
    )
    model: Optional[str] = Field(
        default=None,
        description="Realtime model override (server default if omitted)",
        examples=["gpt-realtime"],
    )

    model_config = ConfigDict(json_schema_extra={"example": {}})


class RealtimeSessionResponse(BaseModel):
    """Ephemeral OpenAI Realtime client secret (normalized)."""

    value: Optional[str] = Field(
        default=None,
        description="Ephemeral key ek_… (preferred)",
        examples=["ek_..."],
    )
    client_secret: Optional[dict[str, Any]] = Field(
        default=None,
        description="Legacy nested shape; use client_secret.value",
        examples=[{"value": "ek_..."}],
    )
    expires_at: Optional[int] = Field(
        default=None,
        description="Unix expiry time for the ephemeral key",
    )
    model: Optional[str] = Field(default=None, description="Realtime model id")
    session: Optional[dict[str, Any]] = Field(
        default=None,
        description="OpenAI session object (type, model, instructions, …)",
    )

    model_config = ConfigDict(
        extra="allow",
        json_schema_extra={
            "example": {
                "value": "ek_...",
                "client_secret": {"value": "ek_..."},
                "expires_at": 1730000000,
                "model": "gpt-realtime",
                "session": {"type": "realtime", "model": "gpt-realtime"},
            }
        },
    )


class ConversationRecommendRequest(BaseModel):
    model_config = ConfigDict(
        extra="allow",
        json_schema_extra={
            "example": {
                "messages": [
                    {
                        "role": "user",
                        "content": "I need a red kurta for men under 3000",
                    }
                ]
            }
        },
    )

    messages: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Chat turns {role, content}. Preferred input (UI sends this).",
    )
    conversation_text: Optional[str] = Field(
        default=None,
        description="Optional free-form transcript instead of / as well as messages",
    )


class ConversationRecommendResponse(BaseModel):
    products: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Matched products: productId, similarity, garment only",
    )

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "products": [
                    {
                        "productId": "uuid-1",
                        "similarity": 0.81,
                        "garment": "kurta",
                    }
                ],
            }
        }
    )
