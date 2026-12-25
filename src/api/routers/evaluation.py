"""Read-only experiment metrics, evaluation reports, comparisons, and benchmark endpoints."""
from __future__ import annotations

import json
from pathlib import Path

from fastapi import APIRouter, Depends

from configs.api_config import PROJECT_ROOT
from src.api.dependencies import get_current_user
from src.api.exceptions import BadRequestError, NotFoundError
from src.api.schemas.common import sanitize_floats

router = APIRouter(prefix="/api/v1", tags=["evaluation"])


def _safe_id(value: str) -> str:
    if not value or any(ch in value for ch in ("/", "\\", "..", "\x00")):
        raise BadRequestError("Invalid identifier.")
    return value


def _read_json(path: Path) -> dict[str, object]:
    return sanitize_floats(json.loads(path.read_text(encoding="utf-8")))


@router.get("/experiments/{experiment_id}/metrics")
def experiment_training_metrics(experiment_id: str, _user: dict = Depends(get_current_user)) -> dict[str, object]:
    safe_id = _safe_id(experiment_id)
    exp_dir = PROJECT_ROOT / "outputs" / "training" / "experiments" / safe_id
    if not exp_dir.is_dir():
        raise NotFoundError(f"Experiment not found: {safe_id}")
    hist_path = exp_dir / "history.json"
    summary_path = exp_dir / "summary.json"
    return {
        "experiment_id": safe_id,
        "metric_source": "training_validation",
        "summary": _read_json(summary_path) if summary_path.is_file() else None,
        "history": _read_json(hist_path) if hist_path.is_file() else None,
    }


@router.get("/experiments/{experiment_id}/evaluation")
def experiment_evaluation(experiment_id: str, _user: dict = Depends(get_current_user)) -> dict[str, object]:
    safe_id = _safe_id(experiment_id)
    eval_root = PROJECT_ROOT / "outputs" / "evaluation" / safe_id
    if not eval_root.is_dir():
        raise NotFoundError(f"No held-out evaluation found for: {safe_id}")
    runs = sorted(p for p in eval_root.iterdir() if p.is_dir() and not p.name.endswith("_gpu_telemetry"))
    if not runs:
        raise NotFoundError(f"No evaluation runs found for: {safe_id}")
    latest = runs[-1]
    payload: dict[str, object] = {
        "experiment_id": safe_id,
        "metric_source": "held_out_test_set",
        "run_id": latest.name,
        "reports": {},
    }
    reports: dict[str, object] = {}
    for fname in ("summary.json", "metrics.json", "calibration.json", "confusion_matrix.json"):
        fp = latest / fname
        if fp.is_file():
            reports[fname.removesuffix(".json")] = _read_json(fp)
    payload["reports"] = reports
    return payload


@router.get("/evaluation/comparisons")
def evaluation_comparisons(_user: dict = Depends(get_current_user)) -> dict[str, object]:
    comp_root = PROJECT_ROOT / "outputs" / "evaluation" / "comparisons"
    if not comp_root.is_dir():
        return {"comparisons": []}
    items = []
    for run in sorted(comp_root.iterdir()):
        if not run.is_dir():
            continue
        summary_file = next(iter(sorted(run.glob("*summary*.json"))), None)
        items.append(
            {
                "comparison_id": run.name,
                "summary": _read_json(summary_file) if summary_file else None,
            }
        )
    return {"comparisons": items}


@router.get("/benchmarks")
def benchmarks(_user: dict = Depends(get_current_user)) -> dict[str, object]:
    inf_ver = PROJECT_ROOT / "outputs" / "inference" / "verification" / "final_inference_verification.json"
    xai_ver = PROJECT_ROOT / "outputs" / "explainability" / "verification" / "final_xai_verification.json"
    audit = PROJECT_ROOT / "outputs" / "explainability" / "verification" / "phase13_14_audit.json"
    return {
        "inference_verification": _read_json(inf_ver) if inf_ver.is_file() else None,
        "xai_verification": _read_json(xai_ver) if xai_ver.is_file() else None,
        "engineering_audit": _read_json(audit) if audit.is_file() else None,
    }
