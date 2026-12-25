"""Application lifespan and shared service container (no eager model loading)."""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

from fastapi import FastAPI
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from configs.api_config import APIConfig
from src.api.security.rate_limit import SlidingWindowRateLimiter
from src.api.services.artifact_service import ArtifactService
from src.api.services.gpu_coordinator import GPUCoordinator
from src.database.engine import create_db_engine
from src.database.health import check_database_health
from src.database.repositories.auth_repository import AuthRepository
from src.database.repositories.explanation_repository import ExplanationRepository
from src.database.repositories.prediction_repository import PredictionRepository
from src.database.session import create_session_factory
from src.explainability.engine import ExplainabilityEngine
from src.inference.model_cache import ModelCache

logger = logging.getLogger("titan.api.lifespan")


@dataclass
class AppState:
    config: APIConfig
    engine: Engine
    session_factory: sessionmaker[Session]
    model_cache: ModelCache
    gpu_coordinator: GPUCoordinator
    artifact_service: ArtifactService
    login_limiter: SlidingWindowRateLimiter
    explainability_engine: ExplainabilityEngine
    auth_repo: AuthRepository
    prediction_repo: PredictionRepository
    explanation_repo: ExplanationRepository
    training_service: Any = None
    ws_manager: Any = None
    extra: dict[str, Any] = field(default_factory=dict)


def build_lifespan(
    config: APIConfig,
    *,
    engine_override: Engine | None = None,
    verify_db_on_startup: bool = True,
    training_initializer: Any = None,
):
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        owns_engine = engine_override is None
        engine = engine_override if engine_override is not None else create_db_engine(role="app")
        session_factory = create_session_factory(engine=engine)
        model_cache = ModelCache()
        gpu_coordinator = GPUCoordinator(
            max_queue_size=config.gpu_queue_size,
            acquire_timeout_seconds=config.gpu_acquire_timeout_seconds,
            thermal_limit_c=config.thermal_limit_c,
            min_free_vram_mib=config.min_free_vram_mib,
        )
        artifact_service = ArtifactService(
            allowed_roots=config.artifact_roots,
            signing_secret=config.jwt_secret,
        )
        login_limiter = SlidingWindowRateLimiter(
            max_attempts=config.login_rate_limit_attempts,
            window_seconds=config.login_rate_limit_window_seconds,
        )
        auth_repo = AuthRepository(session_factory)
        prediction_repo = PredictionRepository(session_factory)
        explanation_repo = ExplanationRepository(session_factory)
        xai_engine = ExplainabilityEngine(cache=model_cache, repository=explanation_repo)

        state = AppState(
            config=config,
            engine=engine,
            session_factory=session_factory,
            model_cache=model_cache,
            gpu_coordinator=gpu_coordinator,
            artifact_service=artifact_service,
            login_limiter=login_limiter,
            explainability_engine=xai_engine,
            auth_repo=auth_repo,
            prediction_repo=prediction_repo,
            explanation_repo=explanation_repo,
        )
        app.state.titan = state

        if verify_db_on_startup:
            health = check_database_health(engine)
            logger.info("Startup DB check: healthy=%s user=%s", health.get("healthy"), health.get("user"))

        if training_initializer is not None:
            training_initializer(state)

        try:
            yield
        finally:
            if state.training_service is not None:
                try:
                    state.training_service.shutdown()
                except Exception:
                    logger.exception("Error shutting down training service.")
            model_cache.clear()
            if owns_engine:
                engine.dispose()

    return lifespan
