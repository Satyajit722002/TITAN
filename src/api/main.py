"""FastAPI application factory for TITAN (Phase 15-16)."""
from __future__ import annotations

import logging
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy.engine import Engine
from starlette.middleware.trustedhost import TrustedHostMiddleware

from configs.api_config import APIConfig, load_api_config
from src.api.exceptions import TITANAPIError
from src.api.lifespan import build_lifespan
from src.api.middleware import RequestContextMiddleware
from src.api.routers import artifacts, auth, evaluation, explainability, health, history, inference, models, training, ws
from src.database.exceptions import DatabaseError, DatabaseIntegrityError

logger = logging.getLogger("titan.api")


def create_app(
    config: APIConfig | None = None,
    *,
    engine_override: Engine | None = None,
    verify_db_on_startup: bool = True,
    extra_routers: tuple[Any, ...] = (),
    training_initializer: Any = None,
) -> FastAPI:
    """Create and configure the TITAN FastAPI application."""
    cfg = config if config is not None else load_api_config()
    def _default_training_init(state) -> None:
        from src.database.repositories.training_repository import TrainingRepository
        from src.orchestration.supervisor import TrainingSupervisor
        from src.orchestration.ws_manager import WebSocketManager

        t_repo = TrainingRepository(state.session_factory)
        ws_mgr = WebSocketManager()
        sup = TrainingSupervisor(
            repo=t_repo,
            gpu_coordinator=state.gpu_coordinator,
            model_cache=state.model_cache,
            ws_manager=ws_mgr,
        )
        sup.recover_on_startup()
        state.extra["training_repo"] = t_repo
        state.ws_manager = ws_mgr
        state.training_service = sup

    lifespan = build_lifespan(
        cfg,
        engine_override=engine_override,
        verify_db_on_startup=verify_db_on_startup,
        training_initializer=training_initializer if training_initializer is not None else _default_training_init,
    )
    app = FastAPI(
        title="TITAN Deep Learning Engineering Platform API",
        version="1.0.0",
        description="Unified inference, explainable AI, evaluation, and training orchestration API.",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(cfg.cors_origins),
        allow_credentials=True,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "X-Request-ID", "Idempotency-Key"],
    )
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(cfg.trusted_hosts))
    app.add_middleware(RequestContextMiddleware, max_body_bytes=cfg.max_batch_total_bytes + 1024 * 1024)

    @app.exception_handler(TITANAPIError)
    async def handle_titan_error(request: Request, exc: TITANAPIError) -> JSONResponse:
        req_id = getattr(request.state, "request_id", None)
        return JSONResponse(
            status_code=exc.status_code,
            content={"error_code": exc.error_code, "message": exc.message, "request_id": req_id},
        )

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        req_id = getattr(request.state, "request_id", None)
        return JSONResponse(
            status_code=422,
            content={"error_code": "validation_error", "message": "Invalid request payload.", "request_id": req_id},
        )

    @app.exception_handler(DatabaseIntegrityError)
    async def handle_db_integrity(request: Request, _exc: DatabaseIntegrityError) -> JSONResponse:
        req_id = getattr(request.state, "request_id", None)
        return JSONResponse(
            status_code=409,
            content={"error_code": "database_conflict", "message": "Database constraint conflict.", "request_id": req_id},
        )

    @app.exception_handler(DatabaseError)
    async def handle_db_error(request: Request, _exc: DatabaseError) -> JSONResponse:
        req_id = getattr(request.state, "request_id", None)
        return JSONResponse(
            status_code=503,
            content={"error_code": "database_unavailable", "message": "Database operation unavailable.", "request_id": req_id},
        )

    @app.exception_handler(FileNotFoundError)
    async def handle_not_found(request: Request, exc: FileNotFoundError) -> JSONResponse:
        req_id = getattr(request.state, "request_id", None)
        return JSONResponse(
            status_code=404,
            content={"error_code": "not_found", "message": "Requested resource not found.", "request_id": req_id},
        )

    @app.exception_handler(ValueError)
    async def handle_value_error(request: Request, exc: ValueError) -> JSONResponse:
        req_id = getattr(request.state, "request_id", None)
        return JSONResponse(
            status_code=400,
            content={"error_code": "bad_request", "message": str(exc), "request_id": req_id},
        )

    @app.exception_handler(Exception)
    async def handle_unexpected(request: Request, exc: Exception) -> JSONResponse:
        req_id = getattr(request.state, "request_id", None)
        logger.exception("Unhandled error request_id=%s", req_id)
        message = "Internal server error." if cfg.env == "production" else f"{type(exc).__name__}"
        return JSONResponse(
            status_code=500,
            content={"error_code": "internal_error", "message": message, "request_id": req_id},
        )

    for router in (
        health.router,
        auth.router,
        models.router,
        inference.router,
        explainability.router,
        history.router,
        evaluation.router,
        artifacts.router,
        training.router,
        ws.router,
        *extra_routers,
    ):
        app.include_router(router)

    return app
