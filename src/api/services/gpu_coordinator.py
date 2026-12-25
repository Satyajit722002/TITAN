"""Centralized single-slot GPU resource coordinator (Phase 15, extensible in Phase 16)."""
from __future__ import annotations

import threading
import time
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Iterator

from src.api.exceptions import GPUBusyError, ServiceUnavailableError


@dataclass(frozen=True)
class GPULeaseInfo:
    owner_kind: str
    owner_id: str
    acquired_at: str


class GPUCoordinator:
    """Bounded single-slot GPU coordinator protecting one physical GPU inside this process.

    Note: Process-local locking does NOT by itself provide cross-process protection.
    In Phase 16, ``external_blocker`` checks the PostgreSQL-backed cross-process
    GPU execution lease owned by any running training subprocess.
    """

    def __init__(
        self,
        *,
        max_queue_size: int = 8,
        acquire_timeout_seconds: float = 15.0,
        thermal_limit_c: float = 80.0,
        min_free_vram_mib: float = 512.0,
        external_blocker: Callable[[], str | None] | None = None,
        external_lock_factory: Callable[[], object] | None = None,
        os_lock_factory: Callable[[], object] | None = None,
    ) -> None:
        self.max_queue_size = max_queue_size
        self.acquire_timeout_seconds = acquire_timeout_seconds
        self.thermal_limit_c = thermal_limit_c
        self.min_free_vram_mib = min_free_vram_mib
        self.external_blocker = external_blocker
        self.external_lock_factory = external_lock_factory
        self.os_lock_factory = os_lock_factory

        self._cond = threading.Condition(threading.Lock())
        self._busy = False
        self._waiting = 0
        self._lease: GPULeaseInfo | None = None
        self._rejecting_new = False
        self._reject_reason: str | None = None

    def set_external_blocker(self, blocker: Callable[[], str | None] | None) -> None:
        with self._cond:
            self.external_blocker = blocker

    def set_external_lock_factory(self, factory: Callable[[], object] | None) -> None:
        with self._cond:
            self.external_lock_factory = factory

    def set_os_lock_factory(self, factory: Callable[[], object] | None) -> None:
        with self._cond:
            self.os_lock_factory = factory

    def drain_and_block(self, reason: str) -> None:
        """Stop accepting new GPU work and wait until active in-process work finishes."""
        with self._cond:
            self._rejecting_new = True
            self._reject_reason = reason
            deadline = time.monotonic() + self.acquire_timeout_seconds
            while self._busy:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    self._rejecting_new = False
                    self._reject_reason = None
                    raise GPUBusyError("Timed out waiting for active GPU operation to finish.")
                self._cond.wait(timeout=remaining)

    def resume_accepting(self) -> None:
        with self._cond:
            self._rejecting_new = False
            self._reject_reason = None
            self._cond.notify_all()

    def _preflight_safety(self) -> None:
        try:
            import torch

            if not torch.cuda.is_available():
                raise ServiceUnavailableError("CUDA GPU is not available.")
            free_bytes, _total_bytes = torch.cuda.mem_get_info(0)
            free_mib = free_bytes / (2**20)
            if free_mib < self.min_free_vram_mib:
                raise ServiceUnavailableError(
                    f"Insufficient free VRAM ({free_mib:.1f} MiB < {self.min_free_vram_mib:.1f} MiB)."
                )
        except ServiceUnavailableError:
            raise
        except Exception:
            pass

    @contextmanager
    def acquire(
        self,
        *,
        owner_kind: str,
        owner_id: str,
        timeout_seconds: float | None = None,
        check_safety: bool = True,
    ) -> Iterator[GPULeaseInfo]:
        """Acquire exclusive GPU slot with bounded wait queue and exception-safe release.

        Never released solely because an HTTP client disconnects mid-computation.
        """
        timeout = self.acquire_timeout_seconds if timeout_seconds is None else timeout_seconds
        deadline = time.monotonic() + timeout

        with self._cond:
            if self._rejecting_new:
                raise GPUBusyError(self._reject_reason or "GPU is reserved for training.")
            if self.external_blocker is not None:
                blocker_msg = self.external_blocker()
                if blocker_msg:
                    raise GPUBusyError(blocker_msg)
            if self._busy and self._waiting >= self.max_queue_size:
                raise GPUBusyError("GPU waiting queue is full; try again shortly.")

            self._waiting += 1
            try:
                while self._busy or self._rejecting_new:
                    if self._rejecting_new:
                        raise GPUBusyError(self._reject_reason or "GPU is reserved for training.")
                    if self.external_blocker is not None:
                        blocker_msg = self.external_blocker()
                        if blocker_msg:
                            raise GPUBusyError(blocker_msg)
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise GPUBusyError("Timed out waiting for GPU execution slot.")
                    self._cond.wait(timeout=remaining)

                if self.external_blocker is not None:
                    blocker_msg = self.external_blocker()
                    if blocker_msg:
                        raise GPUBusyError(blocker_msg)

                self._busy = True
                info = GPULeaseInfo(
                    owner_kind=owner_kind,
                    owner_id=owner_id,
                    acquired_at=datetime.now(timezone.utc).isoformat(),
                )
                self._lease = info
            finally:
                self._waiting -= 1

        os_lock = None
        ext_lock = None
        try:
            # Strict lock ordering: (1) in-process slot -> (2) OS-kernel lock -> (3) PG advisory lock
            if check_safety and self.os_lock_factory is not None:
                os_lock = self.os_lock_factory()
                try:
                    os_acquired = os_lock.try_acquire(
                        owner_kind=owner_kind,
                        owner_id=owner_id,
                        worker_id="api",
                    )
                except Exception as exc:
                    raise GPUBusyError(
                        f"OS-level GPU lock unavailable (fail-closed): {type(exc).__name__}"
                    ) from exc
                if not os_acquired:
                    os_lock = None
                    raise GPUBusyError("GPU is currently locked by another process (OS lock).")

            if check_safety and self.external_lock_factory is not None:
                ext_lock = self.external_lock_factory()
                try:
                    acquired = ext_lock.try_acquire(
                        owner_kind=owner_kind,
                        owner_id=owner_id,
                        worker_id="api",
                    )
                except Exception as exc:
                    raise GPUBusyError(
                        f"Cross-process GPU lock unavailable (fail-closed): {type(exc).__name__}"
                    ) from exc
                if not acquired:
                    ext_lock = None
                    raise GPUBusyError("GPU is currently locked by another process.")
            if check_safety:
                self._preflight_safety()
            yield info
        finally:
            if ext_lock is not None:
                try:
                    ext_lock.release()
                except Exception:
                    pass
            if os_lock is not None:
                try:
                    os_lock.release()
                except Exception:
                    pass
            with self._cond:
                self._busy = False
                self._lease = None
                self._cond.notify_all()

    def status(self) -> dict[str, object]:
        with self._cond:
            blocker = self.external_blocker() if self.external_blocker is not None else None
            return {
                "busy": self._busy or self._rejecting_new or bool(blocker),
                "in_process_busy": self._busy,
                "waiting": self._waiting,
                "max_queue_size": self.max_queue_size,
                "rejecting_new": self._rejecting_new,
                "external_owner": blocker,
                "owner": (
                    {
                        "owner_kind": self._lease.owner_kind,
                        "owner_id": self._lease.owner_id,
                        "acquired_at": self._lease.acquired_at,
                    }
                    if self._lease is not None
                    else None
                ),
            }
