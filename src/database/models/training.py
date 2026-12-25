"""SQLAlchemy ORM models for Phase 16 training orchestration."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from src.database.base import Base

JOB_STATES = (
    "CREATED",
    "QUEUED",
    "STARTING",
    "RUNNING",
    "STOPPING",
    "STOPPED",
    "COMPLETED",
    "FAILED",
    "CANCELLED",
    "INTERRUPTED",
)


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class TrainingJobRecord(Base):
    __tablename__ = "training_jobs"
    __table_args__ = (
        CheckConstraint(
            "status IN ('CREATED','QUEUED','STARTING','RUNNING','STOPPING','STOPPED','COMPLETED','FAILED','CANCELLED','INTERRUPTED')",
            name="ck_training_jobs_status",
        ),
        CheckConstraint(
            "model_name IN ('convnext_tiny','convnext_small','swin_tiny','swin_small')",
            name="ck_training_jobs_model",
        ),
        Index("ix_training_jobs_status_priority", "status", "priority", "created_at"),
        Index("ix_training_jobs_experiment_id", "experiment_id"),
        {"schema": "titan"},
    )

    job_id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid4()))
    idempotency_key: Mapped[str | None] = mapped_column(String(128), nullable=True, unique=True)
    requested_by: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("titan.users.user_id", ondelete="SET NULL"),
        nullable=True,
    )
    model_name: Mapped[str] = mapped_column(String(32), nullable=False)
    experiment_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    profile: Mapped[str] = mapped_column(String(32), nullable=False, default="optimized")
    status: Mapped[str] = mapped_column(String(16), nullable=False, default="QUEUED")
    priority: Mapped[int] = mapped_column(Integer, nullable=False, default=100)
    is_smoke_test: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    config_snapshot: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    stop_requested_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    stop_reason: Mapped[str | None] = mapped_column(String(255), nullable=True)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    terminated_reason: Mapped[str | None] = mapped_column(String(255), nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    version: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_utcnow)

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "idempotency_key": self.idempotency_key,
            "requested_by": self.requested_by,
            "model_name": self.model_name,
            "experiment_id": self.experiment_id,
            "profile": self.profile,
            "status": self.status,
            "priority": self.priority,
            "is_smoke_test": self.is_smoke_test,
            "config_snapshot": self.config_snapshot,
            "stop_requested_at": self.stop_requested_at.isoformat() if self.stop_requested_at else None,
            "stop_reason": self.stop_reason,
            "started_at": self.started_at.isoformat() if self.started_at else None,
            "completed_at": self.completed_at.isoformat() if self.completed_at else None,
            "terminated_reason": self.terminated_reason,
            "error_message": self.error_message,
            "version": self.version,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }


class TrainingAttemptRecord(Base):
    __tablename__ = "training_attempts"
    __table_args__ = (
        Index("ix_training_attempts_job_id", "job_id", "attempt_number"),
        {"schema": "titan"},
    )

    attempt_id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid4()))
    job_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("titan.training_jobs.job_id", ondelete="CASCADE"),
        nullable=False,
    )
    attempt_number: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    worker_id: Mapped[str] = mapped_column(String(128), nullable=False)
    pid: Mapped[int | None] = mapped_column(Integer, nullable=True)
    status: Mapped[str] = mapped_column(String(16), nullable=False, default="STARTING")
    checkpoint_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    log_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    exit_code: Mapped[int | None] = mapped_column(Integer, nullable=True)
    failure_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    heartbeat_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_utcnow)
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    def to_dict(self) -> dict[str, Any]:
        return {
            "attempt_id": self.attempt_id,
            "job_id": self.job_id,
            "attempt_number": self.attempt_number,
            "worker_id": self.worker_id,
            "pid": self.pid,
            "status": self.status,
            "checkpoint_path": self.checkpoint_path,
            "log_path": self.log_path,
            "exit_code": self.exit_code,
            "failure_reason": self.failure_reason,
            "heartbeat_at": self.heartbeat_at.isoformat() if self.heartbeat_at else None,
            "started_at": self.started_at.isoformat() if self.started_at else None,
            "ended_at": self.ended_at.isoformat() if self.ended_at else None,
        }


class TrainingEventRecord(Base):
    __tablename__ = "training_events"
    __table_args__ = (
        Index("ix_training_events_job_seq", "job_id", "seq"),
        {"schema": "titan"},
    )

    seq: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    job_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("titan.training_jobs.job_id", ondelete="CASCADE"),
        nullable=False,
    )
    attempt_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    event_type: Mapped[str] = mapped_column(String(64), nullable=False)
    payload: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_utcnow)

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq": self.seq,
            "job_id": self.job_id,
            "attempt_id": self.attempt_id,
            "event_type": self.event_type,
            "payload": self.payload,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


class GPUResourceLeaseRecord(Base):
    __tablename__ = "gpu_resource_leases"
    __table_args__ = ({"schema": "titan"},)

    lease_name: Mapped[str] = mapped_column(String(64), primary_key=True)
    owner_kind: Mapped[str] = mapped_column(String(32), nullable=False)
    owner_id: Mapped[str] = mapped_column(String(128), nullable=False)
    worker_id: Mapped[str] = mapped_column(String(128), nullable=False)
    pid: Mapped[int | None] = mapped_column(Integer, nullable=True)
    acquired_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_utcnow)
    heartbeat_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_utcnow)
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
