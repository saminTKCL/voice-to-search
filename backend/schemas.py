from __future__ import annotations

from typing import Any, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field


class ProductCard(BaseModel):
    model_config = ConfigDict(extra="allow")

    productId: str
    title: str
    brandName: str = ""
    category: str = ""
    price: str = ""
    currency: str = "BDT"
    imageUrl: str = ""
    url: str = ""
    localImagePath: Optional[str] = None
    role: Optional[str] = None
    item_id: Optional[str] = None
    outfitId: Optional[str] = None


class SlotSnapshot(BaseModel):
    value: Any = None
    source: Optional[str] = None
    status: str = "unknown"
    candidates: list[Any] = Field(default_factory=list)


class PendingQuestionSnapshot(BaseModel):
    id: str
    type: str
    slot: str
    prompt: str
    options: list[str] = Field(default_factory=list)


class SessionSnapshot(BaseModel):
    model_config = ConfigDict(extra="allow")

    session_id: str
    slots: dict[str, Any] = Field(default_factory=dict)
    occasion: Optional[str] = None
    audience: Optional[str] = None
    garment: Optional[str] = None
    color: Optional[str] = None
    style: Optional[str] = None
    budget_max: Optional[float] = None
    brand: Optional[str] = None
    visual_notes: Optional[str] = None
    excluded_ids: list[str] = Field(default_factory=list)
    shown_ids: list[str] = Field(default_factory=list)
    pending_question: Optional[Union[PendingQuestionSnapshot, str, dict[str, Any]]] = None
    working_assumption: Optional[str] = None
    language: str = "en"
    recommendation_mode: Optional[str] = None
    outfit_items: list[dict[str, Any]] = Field(default_factory=list)
    pending_offer: Optional[dict[str, Any]] = None
    state_version: Optional[int] = None
    last_failure_stage: Optional[str] = None


class OutfitMeta(BaseModel):
    model_config = ConfigDict(extra="allow")

    outfitId: str
    completeness: str = "complete"
    items: list[dict[str, Any]] = Field(default_factory=list)
    total_price: Optional[float] = None


class RecommendRequest(BaseModel):
    session_id: Optional[str] = None
    message: str


class RecommendResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    session_id: str
    session_token: Optional[str] = None
    recommendation_id: Optional[str] = None
    message: str
    products: list[ProductCard] = Field(default_factory=list)
    outfits: list[dict[str, Any]] = Field(default_factory=list)
    session: SessionSnapshot
    visual_search_description: Optional[str] = None
    action: Literal["ask", "search", "chat"] = "chat"
    failure_stage: Optional[str] = None
    recommendation_mode: Optional[str] = None
    # Prefetched TTS (mp3) overlapped with search/judge — same synthesizer as /v1/speak
    speech_mp3_base64: Optional[str] = None


class ImpressionRequest(BaseModel):
    session_id: str
    session_token: str
    product_ids: list[str] = Field(default_factory=list)
    outfit_ids: list[str] = Field(default_factory=list)


class ImpressionResponse(BaseModel):
    recommendation_id: str
    displayed_marked: int
    rejected_product_ids: list[str] = Field(default_factory=list)


class FeedbackRequest(BaseModel):
    session_id: str
    session_token: str
    recommendation_id: str
    state_version: Optional[int] = None
    idempotency_key: Optional[str] = None
    scope: Literal["product", "outfit", "preference"] = "product"
    product_id: Optional[str] = None
    outfit_id: Optional[str] = None
    item_id: Optional[str] = None
    signal_type: Literal["thumbs", "stars", "preference"] = "thumbs"
    rating: Optional[int] = None
    reasons: list[str] = Field(default_factory=list)
    comment: Optional[str] = None
    preferred_product_id: Optional[str] = None
    less_preferred_product_id: Optional[str] = None
    apply_to_session: bool = True
    request_refinement: bool = False


class FeedbackResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    feedback_id: str
    idempotent_replay: bool = False
    applied: bool = False
    apply_reason: Optional[str] = None
    applied_session_ops: list[Any] = Field(default_factory=list)
    follow_up_recommendation: Optional[dict[str, Any]] = None


class SpeakRequest(BaseModel):
    text: str
    language: str = "en"
    model: Optional[str] = None


class TranscribeResponse(BaseModel):
    transcript: str
    transcript_raw: Optional[str] = None
    transcript_normalized: Optional[str] = None
    language: str = "en"
    asr_model: Optional[str] = None
    asr_ms: Optional[int] = None


class HealthResponse(BaseModel):
    status: str
    catalog_size: int
    visual_index_ready: bool
    encoder: str
    details: dict[str, Any] = Field(default_factory=dict)
