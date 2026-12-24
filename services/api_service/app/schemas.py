"""Request and response models exposed in OpenAPI."""

from datetime import datetime
from typing import Annotated, Literal, Self

from pydantic import BaseModel, Field, SecretStr, StringConstraints, model_validator

TopK = Annotated[int, Field(ge=1, le=100, strict=True)]
DatasetUserId = Annotated[int, Field(ge=0, le=2**63 - 1, strict=True)]
ItemId = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=255)]
Username = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=64)]


class RegisterRequest(BaseModel):
    username: Username
    password: SecretStr = Field(min_length=8, max_length=128)


class UserResponse(BaseModel):
    id: int
    username: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: Literal["bearer"] = "bearer"


class ForwardRequest(BaseModel):
    top_k: TopK = 20
    user_id: DatasetUserId | None = None
    history: list[ItemId] | None = Field(default=None, min_length=1, max_length=1000)

    @model_validator(mode="after")
    def require_one_input(self) -> Self:
        if (self.user_id is None) == (self.history is None):
            raise ValueError("Передайте ровно одно из полей user_id и history")
        return self


class RefreshRequest(BaseModel):
    user_id: DatasetUserId
    top_k: TopK = 20


class RecommendationItem(BaseModel):
    item_id: str
    score: float


class ForwardResponse(BaseModel):
    prediction_id: int
    model_version: str
    items: list[RecommendationItem]
    skipped_item_ids: list[str] = Field(
        default_factory=list,
        description="Товары из history вне головы модели — не участвовали в расчёте",
    )


class RefreshResponse(ForwardResponse):
    user_id: int
    status: Literal["recommendations refreshed"] = "recommendations refreshed"


class HistoryResponse(BaseModel):
    id: int
    items: list[RecommendationItem]
    latency_ms: float
    created_at: datetime | None


class DeleteHistoryResponse(BaseModel):
    status: Literal["history deleted"] = "history deleted"
    deleted_by: str
    deleted_count: int


class StatsResponse(BaseModel):
    total_calls: int
    avg_latency_ms: float
    p50_latency_ms: float
    p95_latency_ms: float
    p99_latency_ms: float


class RootResponse(BaseModel):
    message: str
    version: str


class InfoResponse(BaseModel):
    service: str
    model: str
    description: str


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"


class ModelInfo(BaseModel):
    name: str
    version: str
    item_count: int
    supports_user_id: bool


class ModelsResponse(BaseModel):
    models: list[ModelInfo]
