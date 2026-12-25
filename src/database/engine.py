"""Lazy, pooled SQLAlchemy 2.x engine management for PostgreSQL."""
from __future__ import annotations

from threading import RLock
from typing import Literal

from sqlalchemy import create_engine
from sqlalchemy.engine import Engine

from configs.database_config import (
    DatabaseConfig,
    DatabaseRole,
    load_database_config,
)

_LOCK = RLock()
_ENGINES: dict[tuple[str, str, int, str, str], Engine] = {}


def create_db_engine(
    config: DatabaseConfig | None = None,
    *,
    role: DatabaseRole = "app",
    database_override: str | None = None,
    pool_size: int | None = None,
    max_overflow: int | None = None,
) -> Engine:
    """Create a new pooled SQLAlchemy 2.x Engine for PostgreSQL.

    Note:
        ``titan_app`` is limited to 10 concurrent connections in PostgreSQL.
        Defaults (pool_size=5, max_overflow=2) allow up to 7 connections in a
        single process. Multi-worker deployments must pass smaller per-worker
        pool settings so total connections remain <= 10.
    """
    cfg = config if config is not None else load_database_config(role=role)
    url = cfg.build_url(role=role, database_override=database_override)

    effective_pool_size = cfg.pool_size if pool_size is None else pool_size
    effective_max_overflow = cfg.max_overflow if max_overflow is None else max_overflow

    return create_engine(
        url,
        pool_size=effective_pool_size,
        max_overflow=effective_max_overflow,
        pool_timeout=cfg.pool_timeout,
        pool_recycle=cfg.pool_recycle,
        pool_pre_ping=cfg.pool_pre_ping,
        echo=cfg.echo,
        hide_parameters=cfg.hide_parameters,
        connect_args={
            "connect_timeout": 10,
            "options": f"-c search_path={cfg.schema}",
        },
    )


def get_engine(
    config: DatabaseConfig | None = None,
    *,
    role: DatabaseRole = "app",
) -> Engine:
    """Return a lazily initialized, cached Engine keyed by connection identity."""
    cfg = config if config is not None else load_database_config(role=role)
    cfg.validate(role=role)
    username = cfg.app_user if role == "app" else cfg.admin_user
    key = (role, cfg.host, cfg.port, cfg.database, f"{cfg.schema}:{username}")
    with _LOCK:
        engine = _ENGINES.get(key)
        if engine is None:
            engine = create_db_engine(cfg, role=role)
            _ENGINES[key] = engine
        return engine


def dispose_engine(engine: Engine | None = None) -> None:
    """Gracefully dispose a specific engine (or all cached engines if None)."""
    with _LOCK:
        if engine is None:
            for cached in _ENGINES.values():
                cached.dispose()
            _ENGINES.clear()
            return
        engine.dispose()
        for key, cached in list(_ENGINES.items()):
            if cached is engine:
                del _ENGINES[key]
