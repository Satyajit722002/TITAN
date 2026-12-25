"""Create Phase 16 training orchestration tables and GPU lease metadata.

Revision ID: 0004_training_orchestration
Revises: 0003_auth_users_and_sessions
Create Date: 2026-12-25
"""
from __future__ import annotations

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB

revision = "0004_training_orchestration"
down_revision = "0003_auth_users_and_sessions"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "training_jobs",
        sa.Column("job_id", sa.String(length=36), primary_key=True, nullable=False),
        sa.Column("idempotency_key", sa.String(length=128), nullable=True, unique=True),
        sa.Column(
            "requested_by",
            sa.String(length=36),
            sa.ForeignKey("titan.users.user_id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column("model_name", sa.String(length=32), nullable=False),
        sa.Column("experiment_id", sa.String(length=128), nullable=True),
        sa.Column("profile", sa.String(length=32), nullable=False, server_default="optimized"),
        sa.Column("status", sa.String(length=16), nullable=False, server_default="QUEUED"),
        sa.Column("priority", sa.Integer(), nullable=False, server_default="100"),
        sa.Column("is_smoke_test", sa.Boolean(), nullable=False, server_default=sa.text("false")),
        sa.Column("config_snapshot", JSONB(), nullable=False),
        sa.Column("stop_requested_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("stop_reason", sa.String(length=255), nullable=True),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("terminated_reason", sa.String(length=255), nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("version", sa.Integer(), nullable=False, server_default="1"),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "status IN ('CREATED','QUEUED','STARTING','RUNNING','STOPPING','STOPPED','COMPLETED','FAILED','CANCELLED','INTERRUPTED')",
            name="ck_training_jobs_status",
        ),
        sa.CheckConstraint(
            "model_name IN ('convnext_tiny','convnext_small','swin_tiny','swin_small')",
            name="ck_training_jobs_model",
        ),
        schema="titan",
    )
    op.create_index("ix_training_jobs_status_priority", "training_jobs", ["status", "priority", "created_at"], schema="titan")
    op.create_index("ix_training_jobs_experiment_id", "training_jobs", ["experiment_id"], schema="titan")

    op.create_table(
        "training_attempts",
        sa.Column("attempt_id", sa.String(length=36), primary_key=True, nullable=False),
        sa.Column(
            "job_id",
            sa.String(length=36),
            sa.ForeignKey("titan.training_jobs.job_id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("attempt_number", sa.Integer(), nullable=False, server_default="1"),
        sa.Column("worker_id", sa.String(length=128), nullable=False),
        sa.Column("pid", sa.Integer(), nullable=True),
        sa.Column("status", sa.String(length=16), nullable=False, server_default="STARTING"),
        sa.Column("checkpoint_path", sa.Text(), nullable=True),
        sa.Column("log_path", sa.Text(), nullable=True),
        sa.Column("exit_code", sa.Integer(), nullable=True),
        sa.Column("failure_reason", sa.Text(), nullable=True),
        sa.Column("heartbeat_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("ended_at", sa.DateTime(timezone=True), nullable=True),
        schema="titan",
    )
    op.create_index("ix_training_attempts_job_id", "training_attempts", ["job_id", "attempt_number"], schema="titan")

    op.create_table(
        "training_events",
        sa.Column("seq", sa.BigInteger(), primary_key=True, autoincrement=True, nullable=False),
        sa.Column(
            "job_id",
            sa.String(length=36),
            sa.ForeignKey("titan.training_jobs.job_id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("attempt_id", sa.String(length=36), nullable=True),
        sa.Column("event_type", sa.String(length=64), nullable=False),
        sa.Column("payload", JSONB(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        schema="titan",
    )
    op.create_index("ix_training_events_job_seq", "training_events", ["job_id", "seq"], schema="titan")

    op.create_table(
        "gpu_resource_leases",
        sa.Column("lease_name", sa.String(length=64), primary_key=True, nullable=False),
        sa.Column("owner_kind", sa.String(length=32), nullable=False),
        sa.Column("owner_id", sa.String(length=128), nullable=False),
        sa.Column("worker_id", sa.String(length=128), nullable=False),
        sa.Column("pid", sa.Integer(), nullable=True),
        sa.Column("acquired_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("heartbeat_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=True),
        schema="titan",
    )

    for tbl in ("training_jobs", "training_attempts", "training_events", "gpu_resource_leases"):
        op.execute(f"REVOKE ALL ON TABLE titan.{tbl} FROM PUBLIC")
        op.execute(f"GRANT SELECT, INSERT, UPDATE ON TABLE titan.{tbl} TO titan_app")
    op.execute("GRANT USAGE, SELECT ON SEQUENCE titan.training_events_seq_seq TO titan_app")


def downgrade() -> None:
    op.drop_table("gpu_resource_leases", schema="titan")
    op.drop_index("ix_training_events_job_seq", table_name="training_events", schema="titan")
    op.drop_table("training_events", schema="titan")
    op.drop_index("ix_training_attempts_job_id", table_name="training_attempts", schema="titan")
    op.drop_table("training_attempts", schema="titan")
    op.drop_index("ix_training_jobs_experiment_id", table_name="training_jobs", schema="titan")
    op.drop_index("ix_training_jobs_status_priority", table_name="training_jobs", schema="titan")
    op.drop_table("training_jobs", schema="titan")
