"""Single and batch inference API endpoints reusing CachedInferenceService."""
from __future__ import annotations

import asyncio
from contextlib import nullcontext
from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, UploadFile

from configs.inference_config import InferenceConfig, SUPPORTED_MODELS
from src.api.dependencies import get_current_user, get_state, require_roles
from src.api.exceptions import BadRequestError, PayloadTooLargeError, ServiceUnavailableError
from src.api.lifespan import AppState
from src.api.schemas.common import CheckpointLiteral, DeviceLiteral, ModelLiteral, sanitize_floats
from src.inference.model_cache import CachedInferenceService
from src.inference.prediction_analysis import PredictionAnalyzer
from src.inference.prediction_history import PredictionHistory

router = APIRouter(prefix="/api/v1/inference", tags=["inference"])


def _safe_exp(exp_id: str) -> str:
    if any(ch in exp_id for ch in ("/", "\\", "..", "\x00")):
        raise BadRequestError("Invalid experiment identifier.")
    return exp_id


async def _read_bounded_upload(upload: UploadFile, max_bytes: int) -> bytes:
    data = await upload.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise PayloadTooLargeError(f"Uploaded image exceeds {max_bytes} bytes.")
    if not data:
        raise BadRequestError("Uploaded image is empty.")
    return data


def _run_predict_sync(
    state: AppState,
    cfg: InferenceConfig,
    payload: bytes,
    *,
    persist: bool,
) -> dict[str, object]:
    svc = CachedInferenceService(state.model_cache)
    use_gpu = cfg.device != "cpu"
    ctx = state.gpu_coordinator.acquire(owner_kind="inference", owner_id="single") if use_gpu else nullcontext(None)
    guard = (lambda _c: None) if use_gpu else None
    with ctx:
        result = svc.predict(cfg, payload, gpu_guard=guard)

    persisted = False
    persistence_error: str | None = None
    if persist:
        try:
            analyzer = PredictionAnalyzer.from_dataset(cfg)
            history = PredictionHistory(repository=state.prediction_repo)
            saved = history.save(cfg, analyzer, result)
            result["prediction_id"] = saved.get("prediction_id")
            persisted = True
        except Exception as exc:
            persistence_error = f"Database persistence failed: {type(exc).__name__}"

    return sanitize_floats(
        {
            "inference_succeeded": True,
            "persisted": persisted,
            "persistence_error": persistence_error,
            "result": result,
        }
    )


def _run_batch_sync(
    state: AppState,
    cfg: InferenceConfig,
    payloads: list[bytes],
    *,
    persist: bool,
) -> dict[str, object]:
    svc = CachedInferenceService(state.model_cache)
    use_gpu = cfg.device != "cpu"
    ctx = state.gpu_coordinator.acquire(owner_kind="inference", owner_id="batch") if use_gpu else nullcontext(None)
    guard = (lambda _c: None) if use_gpu else None
    with ctx:
        result = svc.predict_batch(cfg, payloads, gpu_guard=guard)

    persisted = False
    persistence_error: str | None = None
    if persist:
        try:
            analyzer = PredictionAnalyzer.from_dataset(cfg)
            history = PredictionHistory(repository=state.prediction_repo)
            saved_items = history.save_batch(cfg, analyzer, result)
            result["predictions"] = saved_items
            persisted = True
        except Exception as exc:
            persistence_error = f"Database persistence failed: {type(exc).__name__}"

    return sanitize_floats(
        {
            "inference_succeeded": True,
            "persisted": persisted,
            "persistence_error": persistence_error,
            "result": result,
        }
    )


@router.post("/predict")
async def predict(
    image: Annotated[UploadFile, File(...)],
    model_name: Annotated[ModelLiteral, Form(...)],
    experiment_id: Annotated[str, Form(...)],
    device: Annotated[DeviceLiteral, Form()] = "cuda:0",
    checkpoint: Annotated[CheckpointLiteral, Form()] = "best",
    top_k: Annotated[int, Form(ge=1, le=20)] = 5,
    confidence_threshold: Annotated[float, Form(ge=0.0, le=1.0)] = 0.5,
    persist: Annotated[bool, Form()] = False,
    allow_partial: Annotated[bool, Form()] = False,
    state: AppState = Depends(get_state),
    user: dict = Depends(get_current_user),
) -> dict[str, object]:
    if persist and str(user.get("role")) not in ("admin", "operator"):
        raise BadRequestError("Viewers may not persist predictions; set persist=false.")
    if model_name not in SUPPORTED_MODELS:
        raise BadRequestError(f"Unsupported model: {model_name}")
    safe_id = _safe_exp(experiment_id)
    if device != "cpu":
        try:
            import torch

            if not torch.cuda.is_available():
                raise ServiceUnavailableError("CUDA requested but unavailable (no silent CPU fallback).")
        except ServiceUnavailableError:
            raise
        except Exception as exc:
            raise ServiceUnavailableError("CUDA availability check failed.") from exc

    raw = await _read_bounded_upload(image, state.config.max_upload_bytes)
    cfg = InferenceConfig(
        model_name=model_name,
        experiment_id=safe_id,
        device=device,
        checkpoint=checkpoint,
        top_k=top_k,
        confidence_threshold=confidence_threshold,
        max_image_bytes=state.config.max_upload_bytes,
        max_image_pixels=state.config.max_image_pixels,
        thermal_limit_c=state.config.thermal_limit_c,
        min_free_vram_mib=state.config.min_free_vram_mib,
        allow_partial=allow_partial,
    )
    return await asyncio.to_thread(_run_predict_sync, state, cfg, raw, persist=persist)


@router.post("/batch")
async def predict_batch(
    images: Annotated[list[UploadFile], File(...)],
    model_name: Annotated[ModelLiteral, Form(...)],
    experiment_id: Annotated[str, Form(...)],
    device: Annotated[DeviceLiteral, Form()] = "cuda:0",
    checkpoint: Annotated[CheckpointLiteral, Form()] = "best",
    batch_size: Annotated[int, Form(ge=1, le=32)] = 8,
    top_k: Annotated[int, Form(ge=1, le=20)] = 5,
    persist: Annotated[bool, Form()] = False,
    allow_partial: Annotated[bool, Form()] = False,
    state: AppState = Depends(get_state),
    _user: dict = Depends(require_roles("admin", "operator")),
) -> dict[str, object]:
    if not images:
        raise BadRequestError("At least one image is required.")
    if len(images) > state.config.max_batch_images:
        raise PayloadTooLargeError(f"Batch exceeds max_batch_images ({state.config.max_batch_images}).")
    safe_id = _safe_exp(experiment_id)

    payloads: list[bytes] = []
    total_bytes = 0
    for up in images:
        data = await _read_bounded_upload(up, state.config.max_upload_bytes)
        total_bytes += len(data)
        if total_bytes > state.config.max_batch_total_bytes:
            raise PayloadTooLargeError("Total batch upload size exceeds limit.")
        payloads.append(data)

    cfg = InferenceConfig(
        model_name=model_name,
        experiment_id=safe_id,
        device=device,
        checkpoint=checkpoint,
        batch_size=batch_size,
        top_k=top_k,
        max_image_bytes=state.config.max_upload_bytes,
        max_image_pixels=state.config.max_image_pixels,
        thermal_limit_c=state.config.thermal_limit_c,
        min_free_vram_mib=state.config.min_free_vram_mib,
        allow_partial=allow_partial,
    )
    return await asyncio.to_thread(_run_batch_sync, state, cfg, payloads, persist=persist)
