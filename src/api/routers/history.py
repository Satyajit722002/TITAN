"""Prediction and explanation history endpoints backed by PostgreSQL repositories."""
from __future__ import annotations

from datetime import datetime

from fastapi import APIRouter, Depends, Query

from src.api.dependencies import get_current_user, get_state
from src.api.exceptions import NotFoundError
from src.api.lifespan import AppState
from src.api.schemas.common import sanitize_floats

router = APIRouter(prefix="/api/v1", tags=["history"])


def _tokenize_explanation(state: AppState, row: dict[str, object]) -> dict[str, object]:
    out = dict(row)
    arts = row.get("artifacts")
    tokenized: dict[str, str] = {}
    if isinstance(arts, dict):
        for k, v in arts.items():
            try:
                tokenized[k] = state.artifact_service.register(str(v))
            except Exception:
                continue
    out["artifacts"] = tokenized
    return sanitize_floats(out)


@router.get("/predictions")
def list_predictions(
    model_name: str | None = None,
    experiment_id: str | None = None,
    confidence_category: str | None = None,
    latency_scope: str | None = None,
    start_time: datetime | None = None,
    end_time: datetime | None = None,
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    state: AppState = Depends(get_state),
    _user: dict = Depends(get_current_user),
) -> dict[str, object]:
    items = state.prediction_repo.list_predictions(
        model_name=model_name,
        experiment_id=experiment_id,
        confidence_category=confidence_category,
        latency_scope=latency_scope,
        start_time=start_time,
        end_time=end_time,
        limit=limit,
        offset=offset,
    )
    total = state.prediction_repo.count(
        model_name=model_name,
        experiment_id=experiment_id,
        confidence_category=confidence_category,
        latency_scope=latency_scope,
        start_time=start_time,
        end_time=end_time,
    )
    return sanitize_floats(
        {"total": total, "returned": len(items), "limit": limit, "offset": offset, "items": items}
    )


@router.get("/predictions/{prediction_id}")
def get_prediction(
    prediction_id: str,
    state: AppState = Depends(get_state),
    _user: dict = Depends(get_current_user),
) -> dict[str, object]:
    row = state.prediction_repo.get_by_id(prediction_id)
    if row is None:
        raise NotFoundError(f"Prediction not found: {prediction_id}")
    return sanitize_floats(row)


@router.get("/explanations")
def list_explanations(
    model_name: str | None = None,
    experiment_id: str | None = None,
    method: str | None = None,
    prediction_id: str | None = None,
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    state: AppState = Depends(get_state),
    _user: dict = Depends(get_current_user),
) -> dict[str, object]:
    rows = state.explanation_repo.list_explanations(
        model_name=model_name,
        experiment_id=experiment_id,
        method=method,
        prediction_id=prediction_id,
        limit=limit,
        offset=offset,
    )
    total = state.explanation_repo.count(
        model_name=model_name,
        experiment_id=experiment_id,
        method=method,
        prediction_id=prediction_id,
    )
    return {
        "total": total,
        "returned": len(rows),
        "limit": limit,
        "offset": offset,
        "items": [_tokenize_explanation(state, r) for r in rows],
    }


@router.get("/explanations/{explanation_id}")
def get_explanation(
    explanation_id: str,
    state: AppState = Depends(get_state),
    _user: dict = Depends(get_current_user),
) -> dict[str, object]:
    row = state.explanation_repo.get_by_id(explanation_id)
    if row is None:
        raise NotFoundError(f"Explanation not found: {explanation_id}")
    return _tokenize_explanation(state, row)
