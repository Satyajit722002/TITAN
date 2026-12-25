"""Windows-compatible training subprocess supervisor reusing scripts/train.py."""
from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any
from uuid import uuid4

from configs.api_config import PROJECT_ROOT
from src.api.services.gpu_coordinator import GPUCoordinator
from src.database.repositories.training_repository import TrainingRepository
from src.orchestration.gpu_lease import CrossProcessGPULock
from src.orchestration.os_gpu_lock import OSGPULock
from src.orchestration.windows_job import ProcessTreeJob
from src.orchestration.ws_manager import WebSocketManager

logger = logging.getLogger("titan.orchestration.supervisor")
ORCH_LOG_DIR = PROJECT_ROOT / "outputs" / "orchestration" / "logs"
EXP_ID_RE = re.compile(r"((?:convnext|swin)_(?:tiny|small)_\d{8}T\d{6}_[0-9a-f]{8})")


class TrainingSupervisor:
    """Supervises one isolated training subprocess at a time with cross-process GPU locking."""

    def __init__(
        self,
        *,
        repo: TrainingRepository,
        gpu_coordinator: GPUCoordinator,
        model_cache: Any = None,
        ws_manager: WebSocketManager | None = None,
    ) -> None:
        self.repo = repo
        self.gpu_coordinator = gpu_coordinator
        self.model_cache = model_cache
        self.ws_manager = ws_manager or WebSocketManager()
        self.worker_id = f"supervisor-{uuid4().hex[:8]}"
        self._lock = threading.Lock()
        self._active_proc: subprocess.Popen[str] | None = None
        self._active_job_id: str | None = None
        self._active_attempt_id: str | None = None
        self._stop_flag = threading.Event()
        self._gpu_lock = CrossProcessGPULock()
        self._os_gpu_lock = OSGPULock()

        ORCH_LOG_DIR.mkdir(parents=True, exist_ok=True)
        self.gpu_coordinator.set_external_blocker(self._external_gpu_blocker)
        self.gpu_coordinator.set_external_lock_factory(self._new_gpu_lock)
        self.gpu_coordinator.set_os_lock_factory(OSGPULock)

    def _new_gpu_lock(self) -> CrossProcessGPULock:
        return CrossProcessGPULock(
            config=self._gpu_lock.config,
            lock_key=self._gpu_lock.lock_key,
            lease_name=self._gpu_lock.lease_name,
            database_override=self._gpu_lock.database_override,
        )

    def _stop_file_path(self, job_id: str) -> Path:
        return ORCH_LOG_DIR / f"{job_id}.stop.request"

    def _external_gpu_blocker(self) -> str | None:
        if self._active_job_id:
            return f"training_job:{self._active_job_id}"
        # Fail-closed check: see if another process holds the PostgreSQL advisory GPU lock
        try:
            with self.repo.session_factory() as session:
                from sqlalchemy import text

                from src.orchestration.gpu_lease import DEFAULT_GPU_LEASE_KEY

                locked_by_other = bool(
                    session.execute(
                        text(
                            "SELECT EXISTS (SELECT 1 FROM pg_locks WHERE locktype = 'advisory' "
                            "AND granted AND ((classid::bigint << 32) | (objid::bigint & x'ffffffff'::bigint)) = :k)"
                        ),
                        {"k": int(DEFAULT_GPU_LEASE_KEY)},
                    ).scalar_one()
                )
                if locked_by_other:
                    return "external_process_gpu_lock"
        except Exception:
            return "gpu_lock_check_unavailable"
        return None

    def _emit(self, job_id: str, event_type: str, payload: dict[str, Any], attempt_id: str | None = None) -> None:
        self.ws_manager.publish(f"training:{job_id}", event_type, payload)
        self.ws_manager.publish("gpu", "training_event", {"job_id": job_id, "event_type": event_type, **payload})

    def recover_on_startup(self) -> list[str]:
        return self.repo.mark_stale_active_jobs_interrupted(reason="api_startup_recovery")

    def build_command(self, job: dict[str, Any]) -> list[str]:
        cfg = job.get("config_snapshot") or {}
        cmd = [sys.executable, "-u", str(PROJECT_ROOT / "scripts" / "train.py")]
        if cfg.get("resume_experiment_id"):
            cmd.extend(["--resume", str(cfg["resume_experiment_id"])])
            if job.get("is_smoke_test"):
                cmd.append("--smoke-test")
        else:
            cmd.extend(["--model", str(job["model_name"]), "--profile", str(job.get("profile", "optimized"))])
            if cfg.get("device"):
                cmd.extend(["--device", str(cfg["device"])])
            if cfg.get("epochs") is not None:
                cmd.extend(["--epochs", str(int(cfg["epochs"]))])
            if cfg.get("batch_size") is not None:
                cmd.extend(["--batch-size", str(int(cfg["batch_size"]))])
            if cfg.get("seed") is not None:
                cmd.extend(["--seed", str(int(cfg["seed"]))])
            if cfg.get("learning_rate") is not None:
                cmd.extend(["--learning-rate", str(float(cfg["learning_rate"]))])
            if job.get("is_smoke_test"):
                cmd.append("--smoke-test")
        if cfg.get("stop_after_epoch") is not None:
            cmd.extend(["--stop-after-epoch", str(int(cfg["stop_after_epoch"]))])
        cmd.extend(["--stop-file", str(self._stop_file_path(str(job["job_id"])))])
        return cmd

    def start_next_if_idle(self) -> dict[str, Any] | None:
        with self._lock:
            if self._active_proc is not None and self._active_proc.poll() is None:
                return None
            claimed = self.repo.claim_next_job(worker_id=self.worker_id)
            if claimed is None:
                return None
            job, attempt = claimed
            self._active_job_id = job["job_id"]
            self._active_attempt_id = attempt["attempt_id"]
            self._stop_flag.clear()

        t = threading.Thread(target=self._run_job, args=(job, attempt), daemon=True)
        t.start()
        return job

    def _run_job(self, job: dict[str, Any], attempt: dict[str, Any]) -> None:
        job_id = job["job_id"]
        attempt_id = attempt["attempt_id"]
        cfg = job.get("config_snapshot") or {}
        use_gpu = str(cfg.get("device", "cuda:0")) != "cpu"
        log_path = ORCH_LOG_DIR / f"{job_id}_attempt_{attempt['attempt_number']}.log"
        detected_exp: str | None = job.get("experiment_id") or cfg.get("resume_experiment_id")
        os_locked = False
        locked = False
        job_obj = ProcessTreeJob()

        try:
            if use_gpu:
                self.gpu_coordinator.drain_and_block(f"Reserved for training job {job_id}")
                if self.model_cache is not None:
                    self.model_cache.clear()
                os_locked = self._os_gpu_lock.try_acquire(
                    owner_kind="training",
                    owner_id=job_id,
                    worker_id=self.worker_id,
                )
                if not os_locked:
                    self.repo.transition_job(
                        job_id,
                        "FAILED",
                        attempt_id=attempt_id,
                        reason="os_gpu_lock_unavailable",
                        error_message="OS-level GPU lock is held by another process.",
                    )
                    return
                locked = self._gpu_lock.try_acquire(
                    owner_kind="training",
                    owner_id=job_id,
                    worker_id=self.worker_id,
                )
                if not locked:
                    self.repo.transition_job(
                        job_id,
                        "FAILED",
                        attempt_id=attempt_id,
                        reason="gpu_lock_unavailable",
                        error_message="Cross-process GPU advisory lock is held by another process.",
                    )
                    return

            cmd = self.build_command(job)
            stop_file = self._stop_file_path(job_id)
            if stop_file.exists():
                stop_file.unlink(missing_ok=True)
            with log_path.open("w", encoding="utf-8", errors="replace") as log_f:
                child_env = dict(os.environ)
                if os_locked and self._os_gpu_lock.lease_secret:
                    child_env["TITAN_SUPERVISOR_LOCK"] = "1"
                    child_env["TITAN_SUPERVISOR_TOKEN"] = self._os_gpu_lock.lease_secret
                else:
                    child_env.pop("TITAN_SUPERVISOR_LOCK", None)
                    child_env.pop("TITAN_SUPERVISOR_TOKEN", None)
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(PROJECT_ROOT),
                    env=child_env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    shell=False,
                    bufsize=1,
                )
                # Bind child tree to kill-on-close Job Object BEFORE letting CUDA proceed.
                # Fail closed on Windows if assignment fails.
                if os.name == "nt" and not job_obj.assign(proc.pid):
                    proc.terminate()
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                    self.repo.transition_job(
                        job_id,
                        "FAILED",
                        attempt_id=attempt_id,
                        reason="job_object_assign_failed",
                        error_message="Failed to bind training subprocess to Windows Job Object.",
                    )
                    return
                with self._lock:
                    self._active_proc = proc
                self.repo.transition_job(
                    job_id,
                    "RUNNING",
                    attempt_id=attempt_id,
                    pid=proc.pid,
                    log_path=str(log_path),
                    experiment_id=detected_exp,
                    event_payload={"pid": proc.pid, "command": cmd[2:]},
                )
                self._emit(job_id, "job_running", {"pid": proc.pid, "experiment_id": detected_exp}, attempt_id)

                assert proc.stdout is not None
                for raw_line in proc.stdout:
                    line = raw_line.rstrip("\r\n")
                    log_f.write(line + "\n")
                    log_f.flush()
                    if detected_exp is None:
                        m = EXP_ID_RE.search(line)
                        if m:
                            detected_exp = m.group(1)
                            self.repo.append_event(
                                job_id,
                                "experiment_detected",
                                {"experiment_id": detected_exp},
                                attempt_id=attempt_id,
                            )
                    if "Epoch " in line and ("Val" in line or "Loss" in line or "Top-1" in line):
                        self._emit(job_id, "progress", {"line": line[:240], "experiment_id": detected_exp}, attempt_id)
                        if "Val" in line or "Best" in line:
                            self.repo.append_event(
                                job_id,
                                "epoch_progress",
                                {"line": line[:240], "experiment_id": detected_exp},
                                attempt_id=attempt_id,
                            )

                exit_code = proc.wait()

            # Check stop status cleanly
            current = self.repo.get_job(job_id) or {}
            if exit_code == 0:
                if current.get("status") == "STOPPING" or cfg.get("stop_after_epoch") is not None:
                    final_state = "STOPPED"
                    reason = "stopped_at_epoch_boundary"
                    if current.get("status") == "RUNNING":
                        self.repo.transition_job(
                            job_id,
                            "STOPPING",
                            attempt_id=attempt_id,
                            experiment_id=detected_exp,
                            reason=reason,
                        )
                else:
                    final_state = "COMPLETED"
                    reason = "training_completed"
                self.repo.transition_job(
                    job_id,
                    final_state,
                    attempt_id=attempt_id,
                    exit_code=exit_code,
                    experiment_id=detected_exp,
                    log_path=str(log_path),
                    reason=reason,
                )
                # Release process-tree Job, PG advisory lock, and OS lock BEFORE emitting terminal event
                job_obj.close()
                if locked:
                    self._gpu_lock.release()
                    locked = False
                if os_locked:
                    self._os_gpu_lock.release()
                    os_locked = False
                if use_gpu:
                    self.gpu_coordinator.resume_accepting()
                with self._lock:
                    self._active_proc = None
                    self._active_job_id = None
                    self._active_attempt_id = None
                self._emit(job_id, f"job_{final_state.lower()}", {"exit_code": exit_code, "experiment_id": detected_exp}, attempt_id)
            else:
                final_state = "INTERRUPTED" if self._stop_flag.is_set() else "FAILED"
                self.repo.transition_job(
                    job_id,
                    final_state,
                    attempt_id=attempt_id,
                    exit_code=exit_code,
                    experiment_id=detected_exp,
                    log_path=str(log_path),
                    reason=f"subprocess_exit_{exit_code}",
                    error_message=f"Training subprocess exited with code {exit_code}.",
                )
                self._emit(job_id, f"job_{final_state.lower()}", {"exit_code": exit_code}, attempt_id)
        except Exception as exc:
            logger.exception("Training supervisor error for job %s", job_id)
            try:
                self.repo.transition_job(
                    job_id,
                    "FAILED",
                    attempt_id=attempt_id,
                    reason="supervisor_exception",
                    error_message=type(exc).__name__,
                )
            except Exception:
                pass
        finally:
            job_obj.close()
            if locked:
                self._gpu_lock.release()
            if os_locked:
                self._os_gpu_lock.release()
            try:
                self._stop_file_path(job_id).unlink(missing_ok=True)
            except Exception:
                pass
            if use_gpu:
                self.gpu_coordinator.resume_accepting()
            with self._lock:
                self._active_proc = None
                self._active_job_id = None
                self._active_attempt_id = None

    def request_stop(self, job_id: str, *, reason: str = "user_requested", force: bool = False) -> dict[str, Any]:
        job = self.repo.get_job(job_id)
        if job is None:
            raise KeyError(job_id)
        if job["status"] in ("STOPPED", "COMPLETED", "CANCELLED"):
            return job
        updated = self.repo.transition_job(job_id, "STOPPING", reason=reason)
        with self._lock:
            if self._active_job_id == job_id and self._active_proc is not None:
                if force:
                    self._stop_flag.set()
                    self._active_proc.terminate()
                else:
                    self._stop_file_path(job_id).write_text(reason, encoding="utf-8")
        return updated

    def shutdown(self) -> None:
        with self._lock:
            proc = self._active_proc
            self._stop_flag.set()
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
        self._gpu_lock.release()
        self._os_gpu_lock.release()
