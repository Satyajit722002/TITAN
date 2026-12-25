"""Isolated PostgreSQL test helper (never runs destructive ops on titan_db)."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from uuid import uuid4

from sqlalchemy import create_engine, pool, text

from configs.database_config import load_database_config
from src.database.engine import create_db_engine, dispose_engine

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class IsolatedTestDatabase:
    """Create a temporary PostgreSQL database, migrate via Alembic, and drop on close."""

    def __init__(self, prefix: str = "titan_test") -> None:
        self.db_name = f"{prefix}_{uuid4().hex[:8]}"
        self.admin_cfg = load_database_config(role="admin")
        self.app_cfg = load_database_config(role="app")
        self.admin_engine = None
        self.app_engine = None

    def setup(self) -> "IsolatedTestDatabase":
        maint_engine = create_engine(
            self.admin_cfg.build_url(role="admin", database_override="postgres"),
            poolclass=pool.NullPool,
            isolation_level="AUTOCOMMIT",
        )
        try:
            with maint_engine.connect() as conn:
                conn.execute(text(f'CREATE DATABASE "{self.db_name}" OWNER titan_admin'))
        finally:
            maint_engine.dispose()

        # Run real Alembic migration against the isolated test DB.
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "alembic",
                "-x",
                f"db_name={self.db_name}",
                "upgrade",
                "head",
            ],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode != 0:
            self.teardown()
            raise RuntimeError(f"Alembic upgrade failed on {self.db_name}:\n{result.stderr}\n{result.stdout}")

        self.admin_engine = create_db_engine(
            self.admin_cfg,
            role="admin",
            database_override=self.db_name,
            pool_size=2,
            max_overflow=1,
        )
        self.app_engine = create_db_engine(
            self.app_cfg,
            role="app",
            database_override=self.db_name,
            pool_size=2,
            max_overflow=1,
        )
        return self

    def teardown(self) -> None:
        if self.app_engine is not None:
            dispose_engine(self.app_engine)
            self.app_engine = None
        if self.admin_engine is not None:
            dispose_engine(self.admin_engine)
            self.admin_engine = None

        maint_engine = create_engine(
            self.admin_cfg.build_url(role="admin", database_override="postgres"),
            poolclass=pool.NullPool,
            isolation_level="AUTOCOMMIT",
        )
        try:
            with maint_engine.connect() as conn:
                conn.execute(text(f'DROP DATABASE IF EXISTS "{self.db_name}" WITH (FORCE)'))
        finally:
            maint_engine.dispose()
