"""Database connectivity and connection-pool health checks."""
from __future__ import annotations

import time
from typing import Any

from sqlalchemy import text
from sqlalchemy.engine import Engine

from configs.database_config import (
    DatabaseConfig,
    DatabaseRole,
    load_database_config,
    redact_secrets,
)
from src.database.engine import get_engine


def _pool_status(engine: Engine) -> dict[str, Any]:
    pool = engine.pool
    info: dict[str, Any] = {}
    for attr in ("size", "checkedin", "checkedout", "overflow"):
        method = getattr(pool, attr, None)
        if callable(method):
            info[attr] = method()
    return info


def check_database_health(
    engine: Engine | None = None,
    *,
    config: DatabaseConfig | None = None,
    role: DatabaseRole = "app",
) -> dict[str, Any]:
    """Execute a lightweight connectivity probe without leaking credentials."""
    secrets: tuple[str, ...] = ()
    try:
        cfg = config if config is not None else (None if engine is not None else load_database_config(role=role))
        if cfg is not None:
            secrets = cfg.secrets()
        target_engine = engine if engine is not None else get_engine(config=cfg, role=role)
        start = time.perf_counter()
        with target_engine.connect() as conn:
            row = conn.execute(
                text(
                    "SELECT current_database(), current_user, current_schema(), version()"
                )
            ).one()
        latency_ms = round((time.perf_counter() - start) * 1000.0, 3)
        return {
            "healthy": True,
            "role": role,
            "latency_ms": latency_ms,
            "database": row[0],
            "user": row[1],
            "schema": row[2],
            "server_version": row[3],
            "pool": _pool_status(target_engine),
            "error": None,
        }
    except Exception as exc:
        return {
            "healthy": False,
            "role": role,
            "latency_ms": None,
            "database": None,
            "user": None,
            "schema": None,
            "server_version": None,
            "pool": None,
            "error": redact_secrets(f"{type(exc).__name__}: {exc}", secrets),
        }
