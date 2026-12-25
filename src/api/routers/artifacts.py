"""Authorized opaque-ID artifact retrieval endpoint."""
from __future__ import annotations

from fastapi import APIRouter, Depends
from fastapi.responses import FileResponse

from src.api.dependencies import get_current_user, get_state
from src.api.lifespan import AppState

router = APIRouter(prefix="/api/v1/artifacts", tags=["artifacts"])


@router.get("/{artifact_id}")
def get_artifact(
    artifact_id: str,
    state: AppState = Depends(get_state),
    _user: dict = Depends(get_current_user),
) -> FileResponse:
    path, media_type = state.artifact_service.resolve(artifact_id)
    return FileResponse(path=path, media_type=media_type, filename=path.name)
