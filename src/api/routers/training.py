"""Phase 16 training job orchestration, queue, metrics, events, and log APIs."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, Depends, Header, Query
from pydantic import BaseModel, ConfigDict, Field

from configs.api_config import PROJECT_ROOT
from src.api.dependencies import get_current_user, get_state, require_roles
from src.api.exceptions import BadRequestError, ConflictError, ForbiddenError, NotFoundError
from src.api.schemas.common import sanitize_floats

router = APIRouter(prefix="/api/v1/training", tags=["training"])

ModelLiteral = Literal["convnext_tiny", "convnext_small", "swin_tiny", "swin_small"]
ProfileLiteral = Literal["legacy", "optimized"]
DeviceLiteral = Literal["cpu", "cuda:0"]


class TrainingJobCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model_name: ModelLiteral
    profile: ProfileLiteral = "optimized"
    device: DeviceLiteral = "cuda:0"
    epochs: int | None = Field(default=None, ge=1, le=200)
    batch_size: int | None = Field(default=None, ge=1, le=64)
    seed: int | None = Field(default=42, ge=0, le=2_147_483_647)
    learning_rate: float | None = Field(default=None, gt=0.0, le=1.0)
    priority: int = Field(default=100, ge=1, le=1000)
    is_smoke_test: bool = False
    stop_after_epoch: int | None = Field(default=None, ge=1, le=200)
    auto_start: bool = True


class StopRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    reason: str = Field(default="user_requested", max_length=255)
    force: bool = False


def _get_orchestration(state):
    repo = state.extra.get("training_repo")
    sup = state.training_service
    if repo is None or sup is None:
        raise BadRequestError("Training orchestration is not initialized.")
    return repo, sup


@router.get("/profiles")
def profiles(_user: dict = Depends(get_current_user)) -> dict[str, object]:
    return {
        "profiles": ["legacy", "optimized"],
        "models": ["convnext_tiny", "convnext_small", "swin_tiny", "swin_small"],
        "devices": ["cpu", "cuda:0"],
    }


@router.get("/queue")
def queue(
    state=Depends(get_state),
    _user: dict = Depends(get_current_user),
) -> dict[str, object]:
    repo, _sup = _get_orchestration(state)
    items = repo.list_queue()
    return {"total": len(items), "items": items}


@router.post("/jobs", status_code=202)
def create_job(
    payload: TrainingJobCreate,
    state=Depends(get_state),
    user: dict = Depends(require_roles("admin", "operator")),
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
) -> dict[str, object]:
    repo, sup = _get_orchestration(state)
    try:
        job, created = repo.create_job(
            model_name=payload.model_name,
            profile=payload.profile,
            requested_by=str(user["user_id"]),
            idempotency_key=idempotency_key,
            priority=payload.priority,
            is_smoke_test=payload.is_smoke_test,
            config_snapshot={
                "device": payload.device,
                "epochs": payload.epochs,
                "batch_size": payload.batch_size,
                "seed": payload.seed,
                "learning_rate": payload.learning_rate,
                "stop_after_epoch": payload.stop_after_epoch,
            },
        )
    except RuntimeError as exc:
        raise ConflictError(str(exc)) from exc
    if created and payload.auto_start:
        sup.start_next_if_idle()
    return {"created": created, "job": job}


@router.get("/jobs")
def list_jobs(
    status: str | None = None,
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    state=Depends(get_state),
    _user: dict = Depends(get_current_user),
) -> dict[str, object]:
    repo, _sup = _get_orchestration(state)
    items = repo.list_jobs(status=status, limit=limit, offset=offset)
    return {"total": len(items), "items": items}


@router.get("/jobs/{job_id}")
def get_job(
    job_id: str,
    state=Depends(get_state),
    _user: dict = Depends(get_current_user),
) -> dict[str, object]:
    repo, _sup = _get_orchestration(state)
    job = repo.get_job(job_id)
    if job is None:
        raise NotFoundError(f"Training job not found: {job_id}")
    return {"job": job, "attempts": repo.list_attempts(job_id)}


def _enforce_job_control(job: dict, user: dict) -> None:
    if str(user.get("role")) == "admin":
        return
    owner = job.get("requested_by")
    if owner is not None and str(owner) != str(user.get("user_id")):
        raise ForbiddenError("Only the job owner or an admin may control this job.")


def _find_experiment_dir(job: dict) -> Path | None:
    exp_id = job.get("experiment_id")
    if not exp_id or any(ch in str(exp_id) for ch in ("/", "\\", "..", "\x00")):
        return None
    base = PROJECT_ROOT / "outputs" / "training"
    candidates = [
        base / "smoke_experiments" / str(exp_id),
        base / "experiments" / str(exp_id),
    ]
    for c in candidates:
        if c.is_dir():
            return c
    return None


def _find_checkpoint_dir(job: dict) -> Path | None:
    exp_id = job.get("experiment_id")
    if not exp_id or any(ch in str(exp_id) for ch in ("/", "\\", "..", "\x00")):
        return None
    base = PROJECT_ROOT / "checkpoints" / "training"
    candidates = [
        base / "smoke" / str(exp_id),
        base / str(exp_id),
    ]
    for c in candidates:
        if c.is_dir():
            return c
    return None


@router.post("/jobs/{job_id}/stop")
def stop_job(
    job_id: str,
    payload: StopRequest,
    state=Depends(get_state),
    user: dict = Depends(require_roles("admin", "operator")),
) -> dict[str, object]:
    repo, sup = _get_orchestration(state)
    job = repo.get_job(job_id)
    if job is None:
        raise NotFoundError(f"Training job not found: {job_id}")
    _enforce_job_control(job, user)
    try:
        return {"job": sup.request_stop(job_id, reason=payload.reason, force=payload.force)}
    except KeyError as exc:
        raise NotFoundError(f"Training job not found: {job_id}") from exc
    except ValueError as exc:
        raise ConflictError(str(exc)) from exc


@router.post("/jobs/{job_id}/cancel")
def cancel_job(
    job_id: str,
    state=Depends(get_state),
    user: dict = Depends(require_roles("admin", "operator")),
) -> dict[str, object]:
    repo, _sup = _get_orchestration(state)
    job = repo.get_job(job_id)
    if job is None:
        raise NotFoundError(f"Training job not found: {job_id}")
    _enforce_job_control(job, user)
    try:
        return {"job": repo.transition_job(job_id, "CANCELLED", reason="user_cancelled")}
    except KeyError as exc:
        raise NotFoundError(f"Training job not found: {job_id}") from exc
    except ValueError as exc:
        raise ConflictError(str(exc)) from exc


@router.post("/jobs/{job_id}/resume", status_code=202)
def resume_job(
    job_id: str,
    state=Depends(get_state),
    user: dict = Depends(require_roles("admin", "operator")),
) -> dict[str, object]:
    repo, sup = _get_orchestration(state)
    job = repo.get_job(job_id)
    if job is None:
        raise NotFoundError(f"Training job not found: {job_id}")
    _enforce_job_control(job, user)
    if not job.get("experiment_id"):
        raise ConflictError("Job has no detected experiment_id to resume.")
    cfg = dict(job.get("config_snapshot") or {})
    cfg["resume_experiment_id"] = job["experiment_id"]
    cfg.pop("stop_after_epoch", None)
    try:
        updated = repo.transition_job(
            job_id,
            "QUEUED",
            config_snapshot=cfg,
            reason="user_resume",
            event_type="job_resumed",
            event_payload={"experiment_id": job["experiment_id"]},
        )
    except ValueError as exc:
        raise ConflictError(str(exc)) from exc
    sup.start_next_if_idle()
    return {"job": updated}


@router.get("/jobs/{job_id}/events")
def job_events(
    job_id: str,
    after_seq: int = Query(default=0, ge=0),
    limit: int = Query(default=200, ge=1, le=500),
    state=Depends(get_state),
    _user: dict = Depends(get_current_user),
) -> dict[str, object]:
    repo, _sup = _get_orchestration(state)
    if repo.get_job(job_id) is None:
        raise NotFoundError(f"Training job not found: {job_id}")
    events = repo.list_events(job_id, after_seq=after_seq, limit=limit)
    return {"job_id": job_id, "events": events}


@router.get("/jobs/{job_id}/logs")
def job_logs(
    job_id: str,
    tail: int = Query(default=200, ge=1, le=1000),
    state=Depends(get_state),
    _user: dict = Depends(get_current_user),
) -> dict[str, object]:
    repo, _sup = _get_orchestration(state)
    attempts = repo.list_attempts(job_id)
    if not attempts:
        return {"job_id": job_id, "lines": []}
    latest_log = attempts[-1].get("log_path")
    if not latest_log or not Path(latest_log).is_file():
        return {"job_id": job_id, "lines": []}
    lines = Path(latest_log).read_text(encoding="utf-8", errors="replace").splitlines()[-tail:]
    return {"job_id": job_id, "lines": lines}


@router.get("/jobs/{job_id}/metrics")
def job_metrics(
    job_id: str,
    limit: int = Query(default=200, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    state=Depends(get_state),
    _user: dict = Depends(get_current_user),
) -> dict[str, object]:
    repo, _sup = _get_orchestration(state)
    job = repo.get_job(job_id)
    if job is None:
        raise NotFoundError(f"Training job not found: {job_id}")
    exp_dir = _find_experiment_dir(job)
    if exp_dir is None:
        return {
            "job_id": job_id,
            "experiment_id": job.get("experiment_id"),
            "status": job.get("status"),
            "is_smoke_test": bool(job.get("is_smoke_test")),
            "summary": None,
            "total_epochs": 0,
            "epochs": [],
        }
    summary_path = exp_dir / "summary.json"
    history_path = exp_dir / "history.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else None
    history_raw = json.loads(history_path.read_text(encoding="utf-8")) if history_path.is_file() else []
    history_list = history_raw if isinstance(history_raw, list) else history_raw.get("epochs", [])
    sliced = history_list[offset : offset + limit]
    return sanitize_floats(
        {
            "job_id": job_id,
            "experiment_id": job.get("experiment_id"),
            "status": job.get("status"),
            "is_smoke_test": bool(job.get("is_smoke_test")),
            "summary": summary,
            "total_epochs": len(history_list),
            "limit": limit,
            "offset": offset,
            "epochs": sliced,
        }
    )


@router.get("/jobs/{job_id}/checkpoints")
def job_checkpoints(
    job_id: str,
    state=Depends(get_state),
    _user: dict = Depends(get_current_user),
) -> dict[str, object]:
    repo, _sup = _get_orchestration(state)
    job = repo.get_job(job_id)
    if job is None:
        raise NotFoundError(f"Training job not found: {job_id}")
    ckpt_dir = _find_checkpoint_dir(job)
    items: list[dict[str, object]] = []
    if ckpt_dir is not None:
        for name in ("best.pt", "latest.pt"):
            fp = ckpt_dir / name
            if fp.is_file():
                stat = fp.stat()
                items.append(
                    {
                        "checkpoint_name": name,
                        "role": "best" if name == "best.pt" else "latest",
                        "exists": True,
                        "size_bytes": int(stat.st_size),
                        "modified_ns": int(stat.st_mtime_ns),
                        "downloadable": False,
                    }
                )
    return {
        "job_id": job_id,
        "experiment_id": job.get("experiment_id"),
        "status": job.get("status"),
        "is_smoke_test": bool(job.get("is_smoke_test")),
        "checkpoints": items,
    }
