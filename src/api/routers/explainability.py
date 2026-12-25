"""Explainability API endpoints preserving exclusive cache leases and opaque artifact IDs."""
from __future__ import annotations

import asyncio
from contextlib import nullcontext
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, UploadFile

from configs.explainability_config import ExplainabilityConfig
from src.api.dependencies import get_current_user, get_state, require_roles
from src.api.exceptions import BadRequestError, PayloadTooLargeError
from src.api.lifespan import AppState
from src.api.schemas.common import CheckpointLiteral, DeviceLiteral, ModelLiteral, XAIMethodLiteral, sanitize_floats
from src.explainability.comparison import compare_explanations

router = APIRouter(prefix="/api/v1/explainability", tags=["explainability"])


def _safe_exp(exp_id: str) -> str:
    if any(ch in exp_id for ch in ("/", "\\", "..", "\x00")):
        raise BadRequestError("Invalid experiment identifier.")
    return exp_id


def _tokenize_artifacts(state: AppState, record: dict[str, object]) -> dict[str, object]:
    raw_arts = record.get("artifacts")
    tokenized: dict[str, str] = {}
    if isinstance(raw_arts, dict):
        for key, path_val in raw_arts.items():
            try:
                tokenized[key] = state.artifact_service.register(Path(str(path_val)))
            except Exception:
                continue
    out = dict(record)
    out["artifacts"] = tokenized
    return sanitize_floats(out)


def _run_explain_sync(state: AppState, cfg: ExplainabilityConfig, raw: bytes, prediction_id: str | None) -> dict[str, object]:
    use_gpu = cfg.device != "cpu"
    ctx = state.gpu_coordinator.acquire(owner_kind="explainability", owner_id=cfg.method) if use_gpu else nullcontext(None)
    with ctx:
        rec = state.explainability_engine.explain(
            cfg,
            raw,
            prediction_id=prediction_id,
            persist_repository=state.explanation_repo if cfg.persist_to_db else None,
        )
    return _tokenize_artifacts(state, rec)


def _run_compare_sync(
    state: AppState,
    cfg_a: ExplainabilityConfig,
    cfg_b: ExplainabilityConfig,
    raw: bytes,
) -> dict[str, object]:
    use_gpu = cfg_a.device != "cpu" or cfg_b.device != "cpu"
    ctx = state.gpu_coordinator.acquire(owner_kind="explainability", owner_id="compare") if use_gpu else nullcontext(None)
    with ctx:
        res_a = state.explainability_engine.explain(cfg_a, raw)
        res_b = state.explainability_engine.explain(cfg_b, raw)
    shared = cfg_a.target_class is not None and cfg_a.target_class == cfg_b.target_class
    return sanitize_floats(
        {
            "comparison_mode": "shared_target_class" if shared else "own_predicted_class",
            "shared_target_class": shared,
            "model_a": {
                "model_name": res_a["model_name"],
                "experiment_id": res_a["experiment_id"],
                "predicted_class_index": res_a["predicted_class_index"],
                "predicted_class_name": res_a["predicted_class_name"],
                "target_class": res_a["target_class"],
                "confidence": res_a["confidence"],
                "latency_ms": res_a["latency_ms"],
                "quality_metrics": res_a["quality_metrics"],
            },
            "model_b": {
                "model_name": res_b["model_name"],
                "experiment_id": res_b["experiment_id"],
                "predicted_class_index": res_b["predicted_class_index"],
                "predicted_class_name": res_b["predicted_class_name"],
                "target_class": res_b["target_class"],
                "confidence": res_b["confidence"],
                "latency_ms": res_b["latency_ms"],
                "quality_metrics": res_b["quality_metrics"],
            },
        }
    )


@router.post("/explain")
async def explain(
    image: Annotated[UploadFile, File(...)],
    model_name: Annotated[ModelLiteral, Form(...)],
    experiment_id: Annotated[str, Form(...)],
    method: Annotated[XAIMethodLiteral, Form()] = "gradcam",
    device: Annotated[DeviceLiteral, Form()] = "cuda:0",
    checkpoint: Annotated[CheckpointLiteral, Form()] = "best",
    target_class: Annotated[int | None, Form(ge=0, le=99)] = None,
    target_layer: Annotated[str | None, Form()] = None,
    ig_steps: Annotated[int, Form(ge=1, le=256)] = 32,
    internal_batch_size: Annotated[int, Form(ge=1, le=32)] = 8,
    occlusion_patch: Annotated[int, Form(ge=1, le=32)] = 8,
    occlusion_stride: Annotated[int, Form(ge=1, le=32)] = 4,
    compute_quality: Annotated[bool, Form()] = True,
    export_artifacts: Annotated[bool, Form()] = True,
    persist_to_db: Annotated[bool, Form()] = False,
    prediction_id: Annotated[str | None, Form()] = None,
    allow_partial: Annotated[bool, Form()] = False,
    state: AppState = Depends(get_state),
    user: dict = Depends(get_current_user),
) -> dict[str, object]:
    if persist_to_db and str(user.get("role")) not in ("admin", "operator"):
        raise BadRequestError("Viewers may not persist explanations; set persist_to_db=false.")
    raw = await image.read(state.config.max_upload_bytes + 1)
    if len(raw) > state.config.max_upload_bytes or not raw:
        raise PayloadTooLargeError("Uploaded image size is invalid or exceeds limit.")
    cfg = ExplainabilityConfig(
        model_name=model_name,
        experiment_id=_safe_exp(experiment_id),
        method=method,
        device=device,
        checkpoint=checkpoint,
        target_class=target_class,
        target_layer=target_layer,
        ig_steps=ig_steps,
        internal_batch_size=internal_batch_size,
        occlusion_patch=occlusion_patch,
        occlusion_stride=occlusion_stride,
        compute_quality=compute_quality,
        export_artifacts=export_artifacts,
        persist_to_db=persist_to_db,
        thermal_limit_c=state.config.thermal_limit_c,
        min_free_vram_mib=state.config.min_free_vram_mib,
        allow_partial=allow_partial,
    )
    return await asyncio.to_thread(_run_explain_sync, state, cfg, raw, prediction_id)


@router.post("/compare")
async def compare(
    image: Annotated[UploadFile, File(...)],
    model_a: Annotated[ModelLiteral, Form(...)] = "convnext_tiny",
    experiment_a: Annotated[str, Form(...)] = "convnext_tiny_20261218T200724_6d91e57b",
    model_b: Annotated[ModelLiteral, Form(...)] = "swin_tiny",
    experiment_b: Annotated[str, Form(...)] = "swin_tiny_20261218T211614_a8df7492",
    method: Annotated[XAIMethodLiteral, Form()] = "gradcam",
    device: Annotated[DeviceLiteral, Form()] = "cuda:0",
    target_class: Annotated[int | None, Form(ge=0, le=99)] = None,
    state: AppState = Depends(get_state),
    _user: dict = Depends(require_roles("admin", "operator")),
) -> dict[str, object]:
    raw = await image.read(state.config.max_upload_bytes + 1)
    if len(raw) > state.config.max_upload_bytes or not raw:
        raise PayloadTooLargeError("Uploaded image size is invalid or exceeds limit.")
    cfg_a = ExplainabilityConfig(
        model_name=model_a,
        experiment_id=_safe_exp(experiment_a),
        method=method,
        device=device,
        target_class=target_class,
        persist_to_db=False,
        export_artifacts=False,
        compute_quality=True,
    )
    cfg_b = ExplainabilityConfig(
        model_name=model_b,
        experiment_id=_safe_exp(experiment_b),
        method=method,
        device=device,
        target_class=target_class,
        persist_to_db=False,
        export_artifacts=False,
        compute_quality=True,
    )
    return await asyncio.to_thread(_run_compare_sync, state, cfg_a, cfg_b, raw)
