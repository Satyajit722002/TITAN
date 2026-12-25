"""PostgreSQL repository for persistent training jobs, attempts, events, and claims."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from sqlalchemy import func, select, text
from sqlalchemy.orm import Session, sessionmaker

from src.database.models.training import (
    TrainingAttemptRecord,
    TrainingEventRecord,
    TrainingJobRecord,
)
from src.database.session import session_scope, transaction_scope
from src.orchestration.state_machine import ACTIVE_STATES, validate_transition


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class TrainingRepository:
    def __init__(self, session_factory: sessionmaker[Session], *, max_queued: int = 16) -> None:
        self.session_factory = session_factory
        self.max_queued = max_queued

    def create_job(
        self,
        *,
        model_name: str,
        profile: str,
        config_snapshot: dict[str, Any],
        requested_by: str | None = None,
        idempotency_key: str | None = None,
        priority: int = 100,
        is_smoke_test: bool = False,
        experiment_id: str | None = None,
    ) -> tuple[dict[str, Any], bool]:
        """Create a QUEUED training job atomically; returns ``(job_dict, created_new)``."""
        with transaction_scope(self.session_factory) as session:
            if idempotency_key:
                existing = session.scalar(
                    select(TrainingJobRecord).where(TrainingJobRecord.idempotency_key == idempotency_key)
                )
                if existing is not None:
                    return existing.to_dict(), False

            queued_count = int(
                session.scalar(
                    select(func.count(TrainingJobRecord.job_id)).where(TrainingJobRecord.status == "QUEUED")
                )
                or 0
            )
            if queued_count >= self.max_queued:
                raise RuntimeError(f"Training queue is full ({self.max_queued}).")

            now = _utcnow()
            job = TrainingJobRecord(
                job_id=str(uuid4()),
                idempotency_key=idempotency_key,
                requested_by=requested_by,
                model_name=model_name,
                experiment_id=experiment_id,
                profile=profile,
                status="QUEUED",
                priority=priority,
                is_smoke_test=is_smoke_test,
                config_snapshot=config_snapshot,
                version=1,
                created_at=now,
                updated_at=now,
            )
            session.add(job)
            session.flush()
            session.add(
                TrainingEventRecord(
                    job_id=job.job_id,
                    event_type="job_queued",
                    payload={"model_name": model_name, "profile": profile, "is_smoke_test": is_smoke_test},
                    created_at=now,
                )
            )
            session.flush()
            return job.to_dict(), True

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with session_scope(self.session_factory) as session:
            job = session.get(TrainingJobRecord, job_id)
            return job.to_dict() if job is not None else None

    def list_jobs(self, *, status: str | None = None, limit: int = 50, offset: int = 0) -> list[dict[str, Any]]:
        stmt = select(TrainingJobRecord)
        if status:
            stmt = stmt.where(TrainingJobRecord.status == status)
        stmt = stmt.order_by(TrainingJobRecord.created_at.desc()).limit(limit).offset(offset)
        with session_scope(self.session_factory) as session:
            return [r.to_dict() for r in session.execute(stmt).scalars().all()]

    def list_queue(self) -> list[dict[str, Any]]:
        stmt = (
            select(TrainingJobRecord)
            .where(TrainingJobRecord.status.in_(("QUEUED", "STARTING", "RUNNING", "STOPPING")))
            .order_by(TrainingJobRecord.priority.asc(), TrainingJobRecord.created_at.asc())
        )
        with session_scope(self.session_factory) as session:
            return [r.to_dict() for r in session.execute(stmt).scalars().all()]

    def claim_next_job(self, *, worker_id: str) -> tuple[dict[str, Any], dict[str, Any]] | None:
        """Atomically claim the highest-priority QUEUED job using ``FOR UPDATE SKIP LOCKED``."""
        now = _utcnow()
        with transaction_scope(self.session_factory) as session:
            job = session.scalar(
                select(TrainingJobRecord)
                .where(TrainingJobRecord.status == "QUEUED")
                .order_by(TrainingJobRecord.priority.asc(), TrainingJobRecord.created_at.asc())
                .limit(1)
                .with_for_update(skip_locked=True)
            )
            if job is None:
                return None

            validate_transition(job.status, "STARTING")
            attempt_num = int(
                session.scalar(
                    select(func.count(TrainingAttemptRecord.attempt_id)).where(
                        TrainingAttemptRecord.job_id == job.job_id
                    )
                )
                or 0
            ) + 1
            job.status = "STARTING"
            job.started_at = job.started_at or now
            job.updated_at = now
            job.version += 1

            attempt = TrainingAttemptRecord(
                attempt_id=str(uuid4()),
                job_id=job.job_id,
                attempt_number=attempt_num,
                worker_id=worker_id,
                status="STARTING",
                heartbeat_at=now,
                started_at=now,
            )
            session.add(attempt)
            session.add(
                TrainingEventRecord(
                    job_id=job.job_id,
                    attempt_id=attempt.attempt_id,
                    event_type="job_claimed",
                    payload={"worker_id": worker_id, "attempt_number": attempt_num},
                    created_at=now,
                )
            )
            session.flush()
            return job.to_dict(), attempt.to_dict()

    def transition_job(
        self,
        job_id: str,
        target_status: str,
        *,
        attempt_id: str | None = None,
        reason: str | None = None,
        error_message: str | None = None,
        experiment_id: str | None = None,
        config_snapshot: dict[str, Any] | None = None,
        exit_code: int | None = None,
        checkpoint_path: str | None = None,
        log_path: str | None = None,
        pid: int | None = None,
        event_type: str | None = None,
        event_payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        now = _utcnow()
        with transaction_scope(self.session_factory) as session:
            job = session.scalar(
                select(TrainingJobRecord).where(TrainingJobRecord.job_id == job_id).with_for_update()
            )
            if job is None:
                raise KeyError(f"Training job not found: {job_id}")
            if job.status != target_status:
                validate_transition(job.status, target_status)
                job.status = target_status
                job.version += 1
            if experiment_id:
                job.experiment_id = experiment_id
            if config_snapshot is not None:
                job.config_snapshot = config_snapshot
            if target_status == "STOPPING":
                job.stop_requested_at = job.stop_requested_at or now
                job.stop_reason = reason or job.stop_reason
            if target_status in ("COMPLETED", "STOPPED", "FAILED", "CANCELLED", "INTERRUPTED"):
                job.completed_at = now
                job.terminated_reason = reason or job.terminated_reason
            if error_message:
                job.error_message = error_message
            job.updated_at = now

            if attempt_id:
                att = session.get(TrainingAttemptRecord, attempt_id)
                if att is not None:
                    att.status = target_status
                    if pid is not None:
                        att.pid = pid
                    if exit_code is not None:
                        att.exit_code = exit_code
                    if checkpoint_path is not None:
                        att.checkpoint_path = checkpoint_path
                    if log_path is not None:
                        att.log_path = log_path
                    if error_message is not None:
                        att.failure_reason = error_message
                    att.heartbeat_at = now
                    if target_status in ("COMPLETED", "STOPPED", "FAILED", "CANCELLED", "INTERRUPTED"):
                        att.ended_at = now

            session.add(
                TrainingEventRecord(
                    job_id=job_id,
                    attempt_id=attempt_id,
                    event_type=event_type or f"status_{target_status.lower()}",
                    payload=event_payload or {"status": target_status, "reason": reason},
                    created_at=now,
                )
            )
            session.flush()
            return job.to_dict()

    def append_event(
        self,
        job_id: str,
        event_type: str,
        payload: dict[str, Any],
        *,
        attempt_id: str | None = None,
    ) -> dict[str, Any]:
        with transaction_scope(self.session_factory) as session:
            ev = TrainingEventRecord(
                job_id=job_id,
                attempt_id=attempt_id,
                event_type=event_type,
                payload=payload,
                created_at=_utcnow(),
            )
            session.add(ev)
            session.flush()
            return ev.to_dict()

    def list_events(self, job_id: str, *, after_seq: int = 0, limit: int = 200) -> list[dict[str, Any]]:
        stmt = (
            select(TrainingEventRecord)
            .where(TrainingEventRecord.job_id == job_id, TrainingEventRecord.seq > after_seq)
            .order_by(TrainingEventRecord.seq.asc())
            .limit(limit)
        )
        with session_scope(self.session_factory) as session:
            return [r.to_dict() for r in session.execute(stmt).scalars().all()]

    def list_attempts(self, job_id: str) -> list[dict[str, Any]]:
        stmt = (
            select(TrainingAttemptRecord)
            .where(TrainingAttemptRecord.job_id == job_id)
            .order_by(TrainingAttemptRecord.attempt_number.asc())
        )
        with session_scope(self.session_factory) as session:
            return [r.to_dict() for r in session.execute(stmt).scalars().all()]

    def mark_stale_active_jobs_interrupted(self, *, reason: str = "api_restart_recovery") -> list[str]:
        """Mark leftover STARTING/RUNNING/STOPPING jobs INTERRUPTED on startup without duplicating workers."""
        now = _utcnow()
        recovered: list[str] = []
        with transaction_scope(self.session_factory) as session:
            rows = session.execute(
                select(TrainingJobRecord).where(TrainingJobRecord.status.in_(tuple(ACTIVE_STATES))).with_for_update()
            ).scalars().all()
            for job in rows:
                job.status = "INTERRUPTED"
                job.terminated_reason = reason
                job.completed_at = now
                job.updated_at = now
                job.version += 1
                session.add(
                    TrainingEventRecord(
                        job_id=job.job_id,
                        event_type="recovery_interrupted",
                        payload={"reason": reason},
                        created_at=now,
                    )
                )
                recovered.append(job.job_id)
        return recovered

    def has_active_job(self) -> str | None:
        with session_scope(self.session_factory) as session:
            return session.scalar(
                select(TrainingJobRecord.job_id)
                .where(TrainingJobRecord.status.in_(tuple(ACTIVE_STATES)))
                .limit(1)
            )
