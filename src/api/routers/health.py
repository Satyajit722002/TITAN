"""Health and GPU status endpoints."""
from __future__ import annotations

import platform
import sys

from fastapi import APIRouter, Depends

from src.api.dependencies import get_current_user, get_state
from src.api.lifespan import AppState
from src.database.health import check_database_health

router = APIRouter(prefix="/api/v1", tags=["health"])


@router.get("/health")
def health(state: AppState = Depends(get_state)) -> dict[str, object]:
    db_health = check_database_health(state.engine)
    return {
        "status": "ok" if db_health.get("healthy") else "degraded",
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "database": db_health,
        "gpu_coordinator": state.gpu_coordinator.status(),
        "cache": state.model_cache.stats(),
    }


@router.get("/gpu/status")
def gpu_status(
    state: AppState = Depends(get_state),
    _user: dict = Depends(get_current_user),
) -> dict[str, object]:
    info: dict[str, object] = {"coordinator": state.gpu_coordinator.status(), "cache": state.model_cache.stats()}
    try:
        import torch

        if torch.cuda.is_available():
            free_b, total_b = torch.cuda.mem_get_info(0)
            info["cuda"] = {
                "available": True,
                "device_name": torch.cuda.get_device_name(0),
                "free_vram_mib": round(free_b / (2**20), 2),
                "total_vram_mib": round(total_b / (2**20), 2),
                "allocated_mib": round(torch.cuda.memory_allocated(0) / (2**20), 2),
                "reserved_mib": round(torch.cuda.memory_reserved(0) / (2**20), 2),
            }
        else:
            info["cuda"] = {"available": False}
    except Exception:
        info["cuda"] = {"available": False}
    return info
