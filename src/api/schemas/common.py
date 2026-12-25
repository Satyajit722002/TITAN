"""Shared Pydantic v2 schemas for errors, auth, models, inference, XAI, and evaluation."""
from __future__ import annotations

import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

RoleLiteral = Literal["admin", "operator", "viewer"]
ModelLiteral = Literal["convnext_tiny", "convnext_small", "swin_tiny", "swin_small"]
DeviceLiteral = Literal["cpu", "cuda:0"]
CheckpointLiteral = Literal["best", "latest"]
XAIMethodLiteral = Literal["gradcam", "gradcam_plus_plus", "saliency", "integrated_gradients", "occlusion"]


class ErrorResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    error_code: str
    message: str
    request_id: str | None = None


class LoginRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=256)


class RefreshRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    refresh_token: str | None = Field(default=None, max_length=512)


class UserPublic(BaseModel):
    user_id: str
    username: str
    email: str | None = None
    role: RoleLiteral
    is_active: bool
    created_at: str | None = None
    last_login_at: str | None = None


class TokenResponse(BaseModel):
    access_token: str
    refresh_token: str
    token_type: str = "bearer"
    expires_in: int
    user: UserPublic


class WSTicketResponse(BaseModel):
    ticket: str
    expires_in: int


class ExplainRequest(BaseModel):
    model_name: ModelLiteral
    experiment_id: str = Field(min_length=4, max_length=128)
    method: XAIMethodLiteral = "gradcam"
    device: DeviceLiteral = "cuda:0"
    checkpoint: CheckpointLiteral = "best"
    target_class: int | None = Field(default=None, ge=0, le=99)
    target_layer: str | None = Field(default=None, max_length=128)
    ig_steps: int = Field(default=32, ge=1, le=256)
    internal_batch_size: int = Field(default=8, ge=1, le=32)
    occlusion_patch: int = Field(default=8, ge=1, le=32)
    occlusion_stride: int = Field(default=4, ge=1, le=32)
    compute_quality: bool = True
    export_artifacts: bool = True
    persist_to_db: bool = True
    prediction_id: str | None = Field(default=None, max_length=64)
    allow_partial: bool = False

    @field_validator("experiment_id")
    @classmethod
    def _safe_exp_id(cls, v: str) -> str:
        if any(ch in v for ch in ("/", "\\", "..", "\x00")):
            raise ValueError("Unsafe experiment_id.")
        return v


class PaginatedResponse(BaseModel):
    total: int = Field(ge=0)
    returned: int = Field(ge=0)
    limit: int = Field(ge=1)
    offset: int = Field(ge=0)
    items: list[dict[str, Any]]


def sanitize_floats(value: Any) -> Any:
    """Replace non-finite floats with None so JSON responses always stay RFC-compliant."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: sanitize_floats(v) for k, v in value.items()}
    if isinstance(value, list):
        return [sanitize_floats(v) for v in value]
    return value
