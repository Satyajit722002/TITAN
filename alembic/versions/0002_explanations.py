"""Create titan.explanations table with FK to predictions and least-privilege grants.

Revision ID: 0002_explanations
Revises: 0001_initial_predictions
Create Date: 2026-12-25 12:55:00
"""
from __future__ import annotations

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision: str = "0002_explanations"
down_revision: Union[str, Sequence[str], None] = "0001_initial_predictions"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

SCHEMA = "titan"
TABLE = "explanations"
APP_ROLE = "titan_app"


def _app_role_exists(conn: sa.Connection) -> bool:
    return bool(
        conn.execute(
            sa.text("SELECT 1 FROM pg_roles WHERE rolname = :role"),
            {"role": APP_ROLE},
        ).scalar()
    )


def upgrade() -> None:
    op.create_table(
        TABLE,
        sa.Column("seq", sa.BigInteger(), sa.Identity(always=False), nullable=False),
        sa.Column("explanation_id", postgresql.UUID(as_uuid=False), nullable=False),
        sa.Column("prediction_id", postgresql.UUID(as_uuid=False), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("model_name", sa.String(length=64), nullable=False),
        sa.Column("experiment_id", sa.String(length=128), nullable=False),
        sa.Column("device", sa.String(length=32), nullable=False),
        sa.Column("method", sa.String(length=32), nullable=False),
        sa.Column("target_class", sa.Integer(), nullable=False),
        sa.Column("target_class_name", sa.String(length=128), nullable=False),
        sa.Column("predicted_class_index", sa.Integer(), nullable=False),
        sa.Column("predicted_class_name", sa.String(length=128), nullable=False),
        sa.Column("confidence", sa.Double(), nullable=False),
        sa.Column("target_layer", sa.String(length=128), nullable=True),
        sa.Column("latency_ms", sa.Double(), nullable=False),
        sa.Column("peak_vram_mib", sa.Double(), nullable=True),
        sa.Column("checkpoint_metadata", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("method_parameters", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("quality_metrics", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("artifacts", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.CheckConstraint("target_class >= 0", name=op.f("ck_explanations_target_class_nonneg")),
        sa.CheckConstraint(
            "predicted_class_index >= 0",
            name=op.f("ck_explanations_predicted_class_index_nonneg"),
        ),
        sa.CheckConstraint(
            "confidence >= 0.0 AND confidence <= 1.0",
            name=op.f("ck_explanations_confidence_range"),
        ),
        sa.CheckConstraint("latency_ms >= 0.0", name=op.f("ck_explanations_latency_ms_nonneg")),
        sa.CheckConstraint(
            "peak_vram_mib IS NULL OR peak_vram_mib >= 0.0",
            name=op.f("ck_explanations_peak_vram_nonneg"),
        ),
        sa.CheckConstraint(
            "method IN ('gradcam', 'gradcam_plus_plus', 'saliency', 'integrated_gradients', 'occlusion')",
            name=op.f("ck_explanations_method_valid"),
        ),
        sa.ForeignKeyConstraint(
            ["prediction_id"],
            [f"{SCHEMA}.predictions.prediction_id"],
            name=op.f("fk_explanations_prediction_id_predictions"),
            ondelete="SET NULL",
        ),
        sa.PrimaryKeyConstraint("seq", name=op.f("pk_explanations")),
        sa.UniqueConstraint("explanation_id", name=op.f("uq_explanations_explanation_id")),
        schema=SCHEMA,
    )

    op.create_index("ix_explanations_model_name_seq", TABLE, ["model_name", "seq"], schema=SCHEMA)
    op.create_index("ix_explanations_experiment_id_seq", TABLE, ["experiment_id", "seq"], schema=SCHEMA)
    op.create_index("ix_explanations_method", TABLE, ["method"], schema=SCHEMA)
    op.create_index("ix_explanations_prediction_id", TABLE, ["prediction_id"], schema=SCHEMA)
    op.create_index("ix_explanations_created_at", TABLE, ["created_at"], schema=SCHEMA)

    conn = op.get_bind()
    conn.execute(sa.text(f'REVOKE ALL ON TABLE "{SCHEMA}"."{TABLE}" FROM PUBLIC'))
    if _app_role_exists(conn):
        conn.execute(sa.text(f'GRANT USAGE ON SCHEMA "{SCHEMA}" TO "{APP_ROLE}"'))
        conn.execute(sa.text(f'GRANT SELECT, INSERT ON TABLE "{SCHEMA}"."{TABLE}" TO "{APP_ROLE}"'))
        seq_name = conn.execute(
            sa.text("SELECT pg_get_serial_sequence(:tbl, 'seq')"),
            {"tbl": f"{SCHEMA}.{TABLE}"},
        ).scalar_one_or_none()
        if seq_name:
            conn.execute(sa.text(f"REVOKE ALL ON SEQUENCE {seq_name} FROM PUBLIC"))
            conn.execute(sa.text(f'GRANT USAGE, SELECT ON SEQUENCE {seq_name} TO "{APP_ROLE}"'))


def downgrade() -> None:
    conn = op.get_bind()
    if _app_role_exists(conn):
        seq_name = conn.execute(
            sa.text("SELECT pg_get_serial_sequence(:tbl, 'seq')"),
            {"tbl": f"{SCHEMA}.{TABLE}"},
        ).scalar_one_or_none()
        if seq_name:
            conn.execute(sa.text(f'REVOKE ALL ON SEQUENCE {seq_name} FROM "{APP_ROLE}"'))
        conn.execute(sa.text(f'REVOKE ALL ON TABLE "{SCHEMA}"."{TABLE}" FROM "{APP_ROLE}"'))
    op.drop_index("ix_explanations_created_at", table_name=TABLE, schema=SCHEMA)
    op.drop_index("ix_explanations_prediction_id", table_name=TABLE, schema=SCHEMA)
    op.drop_index("ix_explanations_method", table_name=TABLE, schema=SCHEMA)
    op.drop_index("ix_explanations_experiment_id_seq", table_name=TABLE, schema=SCHEMA)
    op.drop_index("ix_explanations_model_name_seq", table_name=TABLE, schema=SCHEMA)
    op.drop_table(TABLE, schema=SCHEMA)
