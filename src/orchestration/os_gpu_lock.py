"""Process-lifetime OS-level GPU mutual-exclusion lock (Windows msvcrt / POSIX fcntl).

Unlike a session-level PostgreSQL advisory lock, an OS-kernel file lock:
- Remains held even if the PostgreSQL connection drops mid-CUDA execution.
- Is automatically released by the OS kernel if the owning process terminates abruptly.
- Prevents two competing TITAN processes on the same host from entering the GPU
  critical section simultaneously.

Limitation: Only coordinates cooperating TITAN processes; it cannot block
unrelated external GPU applications.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

from configs.api_config import PROJECT_ROOT

DEFAULT_LOCK_DIR = PROJECT_ROOT / "outputs" / "orchestration"
DEFAULT_LOCK_PATH = DEFAULT_LOCK_DIR / "gpu_0.lock"


class OSGPULock:
    """Non-blocking OS-kernel exclusive lock on a single-byte lockfile region."""

    def __init__(self, lock_path: Path | None = None) -> None:
        self.lock_path = Path(lock_path) if lock_path is not None else DEFAULT_LOCK_PATH
        self.token_path = self.lock_path.with_suffix(".token.sha256")
        self._fh = None
        self._owner_token: str | None = None
        self._lease_secret: str | None = None

    @property
    def lease_secret(self) -> str | None:
        return self._lease_secret

    @property
    def is_held(self) -> bool:
        return self._fh is not None

    def try_acquire(
        self,
        *,
        owner_kind: str,
        owner_id: str,
        worker_id: str = "local",
    ) -> bool:
        """Atomically attempt to acquire the OS-level exclusive lock without blocking."""
        if self._fh is not None:
            return True
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        fh = self.lock_path.open("a+b")
        try:
            fh.seek(0, os.SEEK_END)
            if fh.tell() == 0:
                fh.write(b"0")
                fh.flush()
            fh.seek(0)
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            fh.close()
            return False

        # Lock acquired — issue fresh cryptographic lease secret & store only its SHA-256 digest.
        self._fh = fh
        self._owner_token = f"{owner_kind}:{owner_id}:{worker_id}:{os.getpid()}"
        self._lease_secret = secrets.token_hex(32)
        try:
            digest = hashlib.sha256(self._lease_secret.encode("utf-8")).hexdigest()
            self.token_path.write_text(digest, encoding="utf-8")
        except OSError:
            pass
        try:
            meta = json.dumps(
                {
                    "owner_kind": owner_kind,
                    "owner_id": owner_id,
                    "worker_id": worker_id,
                    "pid": os.getpid(),
                    "acquired_at": datetime.now(timezone.utc).isoformat(),
                    "epoch_s": time.time(),
                }
            ).encode("utf-8")
            fh.seek(1)
            fh.truncate(1)
            fh.write(meta)
            fh.flush()
        except OSError:
            # Metadata write failure must not weaken the held kernel lock
            pass
        return True

    def verify_supervisor_token(self, token: str | None) -> bool:
        """Verify that a caller's token matches the currently held lock's SHA-256 digest."""
        if not token:
            return False
        try:
            expected = self.token_path.read_text(encoding="utf-8").strip()
        except OSError:
            return False
        if not expected:
            return False
        actual = hashlib.sha256(token.encode("utf-8")).hexdigest()
        return hmac.compare_digest(actual, expected)

    def release(self) -> None:
        """Idempotently release the OS-level exclusive lock."""
        fh = self._fh
        self._fh = None
        self._owner_token = None
        self._lease_secret = None
        if fh is None:
            return
        try:
            self.token_path.unlink(missing_ok=True)
        except OSError:
            pass
        try:
            fh.seek(0)
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass
        finally:
            try:
                fh.close()
            except OSError:
                pass

    @contextmanager
    def acquire_or_raise(
        self,
        *,
        owner_kind: str,
        owner_id: str,
        worker_id: str = "local",
    ) -> Iterator[None]:
        if not self.try_acquire(owner_kind=owner_kind, owner_id=owner_id, worker_id=worker_id):
            raise RuntimeError("OS-level GPU lock is currently held by another process.")
        try:
            yield
        finally:
            self.release()
