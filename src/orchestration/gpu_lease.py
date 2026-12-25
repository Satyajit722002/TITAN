"""Cross-process GPU execution lease backed by a dedicated PostgreSQL advisory lock."""
from __future__ import annotations

import logging
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Iterator

from sqlalchemy import create_engine, pool, text
from sqlalchemy.engine import Connection

from configs.database_config import DatabaseConfig, load_database_config

logger = logging.getLogger("titan.orchestration.gpu_lease")

DEFAULT_GPU_LEASE_KEY = 7_174_001  # Stable advisory-lock key for GPU 0


class CrossProcessGPULock:
    """Dedicated non-pooled PostgreSQL advisory lock for cross-process GPU exclusion.

    Because advisory locks are tied to a single session/connection, this class
    never returns the lock-holding connection to SQLAlchemy's ordinary pool.
    """

    def __init__(
        self,
        *,
        config: DatabaseConfig | None = None,
        lock_key: int = DEFAULT_GPU_LEASE_KEY,
        lease_name: str = "gpu:0",
        database_override: str | None = None,
    ) -> None:
        self.config = config if config is not None else load_database_config(role="app")
        self.lock_key = int(lock_key)
        self.lease_name = lease_name
        self.database_override = database_override
        self._engine = None
        self._conn: Connection | None = None

    def _get_engine(self):
        if self._engine is None:
            url = self.config.build_url(role="app", database_override=self.database_override)
            self._engine = create_engine(url, poolclass=pool.NullPool, isolation_level="AUTOCOMMIT")
        return self._engine

    def try_acquire(
        self,
        *,
        owner_kind: str,
        owner_id: str,
        worker_id: str,
        pid: int | None = None,
    ) -> bool:
        if self._conn is not None:
            return True
        engine = self._get_engine()
        conn = engine.connect()
        try:
            acquired = bool(
                conn.execute(text("SELECT pg_try_advisory_lock(:k)"), {"k": self.lock_key}).scalar_one()
            )
            if not acquired:
                conn.close()
                return False
            now = datetime.now(timezone.utc)
            conn.execute(
                text(
                    """
                    INSERT INTO titan.gpu_resource_leases
                        (lease_name, owner_kind, owner_id, worker_id, pid, acquired_at, heartbeat_at)
                    VALUES (:ln, :ok, :oid, :wid, :pid, :now, :now)
                    ON CONFLICT (lease_name) DO UPDATE SET
                        owner_kind = EXCLUDED.owner_kind,
                        owner_id = EXCLUDED.owner_id,
                        worker_id = EXCLUDED.worker_id,
                        pid = EXCLUDED.pid,
                        acquired_at = EXCLUDED.acquired_at,
                        heartbeat_at = EXCLUDED.heartbeat_at
                    """
                ),
                {"ln": self.lease_name, "ok": owner_kind, "oid": owner_id, "wid": worker_id, "pid": pid, "now": now},
            )
            self._conn = conn
            return True
        except Exception:
            conn.close()
            raise

    def release(self) -> None:
        conn = self._conn
        self._conn = None
        if conn is None:
            return
        try:
            conn.execute(text("SELECT pg_advisory_unlock(:k)"), {"k": self.lock_key})
        except Exception:
            logger.exception("Error releasing advisory GPU lock.")
        finally:
            try:
                conn.close()
            except Exception:
                pass
        if self._engine is not None:
            self._engine.dispose()
            self._engine = None

    @contextmanager
    def acquire_or_raise(
        self,
        *,
        owner_kind: str,
        owner_id: str,
        worker_id: str,
        pid: int | None = None,
    ) -> Iterator[None]:
        if not self.try_acquire(owner_kind=owner_kind, owner_id=owner_id, worker_id=worker_id, pid=pid):
            raise RuntimeError("GPU is currently locked by another process.")
        try:
            yield
        finally:
            self.release()
