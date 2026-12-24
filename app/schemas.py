import json
import uuid
from datetime import datetime
from typing import Annotated, Generic, TypeVar

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, field_validator
from pydantic.alias_generators import to_camel

T = TypeVar("T")


class CamelModel(BaseModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True, from_attributes=True)


class ApiResponse(CamelModel, Generic[T]):
    success: bool = True
    message: str = "Success"
    data: T


class Location(CamelModel):
    lat: float = Field(ge=-90, le=90)
    lng: float = Field(ge=-180, le=180)


class ChatRequest(CamelModel):
    conversation_id: uuid.UUID | None = None
    message: str = Field(min_length=1, max_length=2000)
    # Optional, sent by the client only when the user allows it. Used by tools, never shown to the model.
    location: Location | None = None

    @field_validator("message")
    @classmethod
    def not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must not be blank")
        return value.strip()


class ToolCallSummary(CamelModel):
    name: str
    ok: bool


class ChatResponse(CamelModel):
    conversation_id: uuid.UUID
    reply: str
    tool_calls: list[ToolCallSummary]
    # Cards (CREATE_BOOKING / CANCEL_BOOKING): the client shows them and calls `request` on Core only after
    # the user confirms, with the user's own token.
    actions: list[dict] = []


class ConversationResponse(CamelModel):
    id: uuid.UUID
    title: str
    created_at: datetime
    updated_at: datetime


class MessageResponse(CamelModel):
    id: uuid.UUID
    role: str
    content: str
    actions: list[dict] = []
    created_at: datetime

    @field_validator("actions", mode="before")
    @classmethod
    def parse_actions(cls, value):
        if value is None:
            return []
        if isinstance(value, str):
            return json.loads(value)
        return value


# ---------- Owner Copilot / admin AI ----------

_TONES = {"friendly", "professional", "youthful"}


def _check_tone(value: str | None) -> str | None:
    if value is not None and value not in _TONES:
        raise ValueError(f"must be one of {sorted(_TONES)}")
    return value


Tone = Annotated[str | None, AfterValidator(_check_tone)]


class ProfileSuggestionRequest(CamelModel):
    notes: str | None = Field(default=None, max_length=1000)
    tone: Tone = None


class PostDraftRequest(CamelModel):
    topic: str = Field(min_length=3, max_length=500)
    tone: Tone = None


class ReplySuggestionRequest(CamelModel):
    tone: Tone = None


class ModerationScoreRequest(CamelModel):
    # Either explicit case ids, or the newest unscored OPEN cases up to `limit`.
    case_ids: list[uuid.UUID] | None = Field(default=None, max_length=20)
    limit: int = Field(default=10, ge=1, le=20)


class AnalyticsQuestionRequest(CamelModel):
    question: str = Field(min_length=3, max_length=1000)

    @field_validator("question")
    @classmethod
    def not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must not be blank")
        return value.strip()
