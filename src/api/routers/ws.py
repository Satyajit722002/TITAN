"""Authenticated WebSocket endpoints with Origin check and one-time ticket replay protection."""
from __future__ import annotations

import asyncio
import threading
import time

import jwt
from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from src.api.security.tokens import decode_token

router = APIRouter(tags=["websocket"])

_USED_TICKETS: dict[str, float] = {}
_TICKET_LOCK = threading.Lock()


def _consume_jti(jti: str, exp_ts: float) -> bool:
    now = time.time()
    with _TICKET_LOCK:
        # Prune expired entries boundedly
        if len(_USED_TICKETS) > 1024:
            expired = [k for k, v in _USED_TICKETS.items() if v <= now]
            for k in expired:
                del _USED_TICKETS[k]
        if jti in _USED_TICKETS and _USED_TICKETS[jti] > now:
            return False
        _USED_TICKETS[jti] = exp_ts
        return True


def _origin_allowed(websocket: WebSocket) -> bool:
    origin = websocket.headers.get("origin")
    if not origin:
        return True  # Non-browser clients (CLI, tests) omit Origin
    allowed = set(websocket.app.state.titan.config.cors_origins)
    return origin in allowed


def _authenticate_ws(websocket: WebSocket) -> dict | None:
    if not _origin_allowed(websocket):
        return None
    ticket = websocket.query_params.get("ticket")
    if not ticket:
        return None
    state = websocket.app.state.titan
    try:
        claims = decode_token(state.config, ticket, expected_type="ws_ticket")
    except jwt.InvalidTokenError:
        return None
    jti = str(claims.get("jti", ""))
    exp_ts = float(claims.get("exp", 0))
    if not jti or not _consume_jti(jti, exp_ts):
        return None
    return claims


@router.websocket("/ws/v1/training/{job_id}")
async def ws_training(websocket: WebSocket, job_id: str) -> None:
    claims = _authenticate_ws(websocket)
    if claims is None:
        await websocket.close(code=4401)
        return
    await websocket.accept()
    state = websocket.app.state.titan
    ws_mgr = state.ws_manager
    repo = state.extra.get("training_repo")
    if repo is not None:
        job = repo.get_job(job_id)
        if job is not None and str(claims.get("role")) not in ("admin", "viewer"):
            owner = job.get("requested_by")
            if owner is not None and str(owner) != str(claims.get("sub")):
                await websocket.close(code=4403)
                return
        await websocket.send_json({"event_type": "snapshot", "job": job})

    if ws_mgr is None:
        await websocket.close(code=1011)
        return
    channel = f"training:{job_id}"
    queue = ws_mgr.subscribe(channel)
    try:
        while True:
            try:
                msg = await asyncio.wait_for(queue.get(), timeout=15.0)
                await websocket.send_json(msg)
            except asyncio.TimeoutError:
                await websocket.send_json({"event_type": "heartbeat"})
    except WebSocketDisconnect:
        pass
    finally:
        ws_mgr.unsubscribe(channel, queue)


@router.websocket("/ws/v1/gpu")
async def ws_gpu(websocket: WebSocket) -> None:
    claims = _authenticate_ws(websocket)
    if claims is None:
        await websocket.close(code=4401)
        return
    await websocket.accept()
    state = websocket.app.state.titan
    await websocket.send_json({"event_type": "snapshot", "status": state.gpu_coordinator.status()})
    ws_mgr = state.ws_manager
    if ws_mgr is None:
        await websocket.close(code=1011)
        return
    queue = ws_mgr.subscribe("gpu")
    try:
        while True:
            try:
                msg = await asyncio.wait_for(queue.get(), timeout=10.0)
                await websocket.send_json(msg)
            except asyncio.TimeoutError:
                await websocket.send_json({"event_type": "gpu_status", "status": state.gpu_coordinator.status()})
    except WebSocketDisconnect:
        pass
    finally:
        ws_mgr.unsubscribe("gpu", queue)
