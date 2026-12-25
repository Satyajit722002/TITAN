"""Model registry and experiment discovery endpoints reusing ModelRegistry."""
from __future__ import annotations

from fastapi import APIRouter, Depends

from configs.inference_config import SUPPORTED_MODELS
from src.api.dependencies import get_current_user
from src.api.exceptions import BadRequestError, NotFoundError
from src.inference.model_registry import ModelRegistry

router = APIRouter(prefix="/api/v1", tags=["models"])


def _safe_exp_id(exp_id: str) -> str:
    if not exp_id or any(ch in exp_id for ch in ("/", "\\", "..", "\x00")):
        raise BadRequestError("Invalid experiment identifier.")
    return exp_id


@router.get("/models")
def list_models(_user: dict = Depends(get_current_user)) -> dict[str, object]:
    rows = ModelRegistry().list_models()
    items = []
    for name in SUPPORTED_MODELS:
        matching = [r for r in rows if r.get("model_name") == name]
        ready = [r for r in matching if r.get("inference_ready")]
        items.append(
            {
                "model_name": name,
                "supported_devices": ["cpu", "cuda:0"],
                "discovered_experiments": len(matching),
                "ready_experiments": len(ready),
                "ready": len(ready) > 0,
                "latest_ready_experiment": ready[-1].get("experiment_id") if ready else None,
            }
        )
    return {"models": items}


@router.get("/models/{name}")
def get_model(name: str, _user: dict = Depends(get_current_user)) -> dict[str, object]:
    if name not in SUPPORTED_MODELS:
        raise NotFoundError(f"Unknown model architecture: {name}")
    exps = [r for r in ModelRegistry().list_models() if r.get("model_name") == name]
    return {"model_name": name, "supported_devices": ["cpu", "cuda:0"], "experiments": exps}


@router.get("/experiments")
def list_experiments(
    model_name: str | None = None,
    ready_only: bool = False,
    _user: dict = Depends(get_current_user),
) -> dict[str, object]:
    if model_name is not None and model_name not in SUPPORTED_MODELS:
        raise BadRequestError(f"Unsupported model_name: {model_name}")
    items = []
    for r in ModelRegistry().list_models():
        if model_name is not None and r.get("model_name") != model_name:
            continue
        if ready_only and not r.get("inference_ready"):
            continue
        items.append(r)
    return {"total": len(items), "experiments": items}


@router.get("/experiments/{experiment_id}")
def get_experiment(experiment_id: str, _user: dict = Depends(get_current_user)) -> dict[str, object]:
    safe_id = _safe_exp_id(experiment_id)
    for r in ModelRegistry().list_models():
        if r.get("experiment_id") == safe_id:
            return r
    raise NotFoundError(f"Experiment not found: {safe_id}")
