"""Create titan.predictions table with constraints, indexes, and least-privilege grants.

Revision ID: 0001_initial_predictions
Revises: None
Create Date: 2026-12-25 11:25:00
"""
from __future__ import annotations

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision: str = "0001_initial_predictions"
down_revision: Union[str, Sequence[str], None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

SCHEMA = "titan"
TABLE = "predictions"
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
        sa.Column(
            "seq",
            sa.BigInteger(),
            sa.Identity(always=False),
            nullable=False,
        ),
        sa.Column(
            "prediction_id",
            postgresql.UUID(as_uuid=False),
            nullable=False,
        ),
        sa.Column(
            "schema_version",
            sa.Integer(),
            server_default="1",
            nullable=False,
        ),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("model_name", sa.String(length=64), nullable=False),
        sa.Column("experiment_id", sa.String(length=128), nullable=False),
        sa.Column("device", sa.String(length=32), nullable=False),
        sa.Column("precision", sa.String(length=16), nullable=False),
        sa.Column("checkpoint", sa.String(length=32), nullable=False),
        sa.Column("predicted_class_index", sa.Integer(), nullable=False),
        sa.Column("predicted_class_name", sa.String(length=128), nullable=False),
        sa.Column("superclass", sa.String(length=128), nullable=False),
        sa.Column("confidence", sa.Double(), nullable=False),
        sa.Column("prediction_margin", sa.Double(), nullable=False),
        sa.Column("entropy", sa.Double(), nullable=False),
        sa.Column("normalized_entropy", sa.Double(), nullable=False),
        sa.Column("confidence_category", sa.String(length=32), nullable=False),
        sa.Column("forward_latency_ms", sa.Double(), nullable=False),
        sa.Column("latency_scope", sa.String(length=16), nullable=False),
        sa.Column("sample_index", sa.Integer(), nullable=True),
        sa.Column("batch_index", sa.Integer(), nullable=True),
        sa.Column("batch_samples", sa.Integer(), nullable=True),
        sa.Column(
            "top_k",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
        ),
        sa.Column(
            "probabilities",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
        ),
        sa.Column(
            "image_metadata",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
        ),
        sa.Column(
            "checkpoint_metadata",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
        ),
        sa.CheckConstraint(
            "schema_version >= 1",
            name=op.f("ck_predictions_schema_version_positive"),
        ),
        sa.CheckConstraint(
            "predicted_class_index >= 0",
            name=op.f("ck_predictions_predicted_class_index_nonneg"),
        ),
        sa.CheckConstraint(
            "confidence >= 0.0 AND confidence <= 1.0",
            name=op.f("ck_predictions_confidence_range"),
        ),
        sa.CheckConstraint(
            "prediction_margin >= 0.0 AND prediction_margin <= 1.0",
            name=op.f("ck_predictions_prediction_margin_range"),
        ),
        sa.CheckConstraint(
            "entropy >= 0.0",
            name=op.f("ck_predictions_entropy_nonneg"),
        ),
        sa.CheckConstraint(
            "normalized_entropy >= 0.0 AND normalized_entropy <= 1.0",
            name=op.f("ck_predictions_normalized_entropy_range"),
        ),
        sa.CheckConstraint(
            "confidence_category IN ('low', 'moderate', 'high')",
            name=op.f("ck_predictions_confidence_category_valid"),
        ),
        sa.CheckConstraint(
            "forward_latency_ms >= 0.0",
            name=op.f("ck_predictions_forward_latency_nonneg"),
        ),
        sa.CheckConstraint(
            "latency_scope IN ('image', 'batch')",
            name=op.f("ck_predictions_latency_scope_valid"),
        ),
        sa.CheckConstraint(
            "sample_index IS NULL OR sample_index >= 0",
            name=op.f("ck_predictions_sample_index_nonneg"),
        ),
        sa.CheckConstraint(
            "batch_index IS NULL OR batch_index >= 0",
            name=op.f("ck_predictions_batch_index_nonneg"),
        ),
        sa.CheckConstraint(
            "batch_samples IS NULL OR batch_samples >= 1",
            name=op.f("ck_predictions_batch_samples_positive"),
        ),
        sa.PrimaryKeyConstraint("seq", name=op.f("pk_predictions")),
        sa.UniqueConstraint(
            "prediction_id",
            name=op.f("uq_predictions_prediction_id"),
        ),
        schema=SCHEMA,
    )

    op.create_index(
        "ix_predictions_model_name_seq",
        TABLE,
        ["model_name", "seq"],
        unique=False,
        schema=SCHEMA,
    )
    op.create_index(
        "ix_predictions_experiment_id_seq",
        TABLE,
        ["experiment_id", "seq"],
        unique=False,
        schema=SCHEMA,
    )
    op.create_index(
        "ix_predictions_created_at",
        TABLE,
        ["created_at"],
        unique=False,
        schema=SCHEMA,
    )
    op.create_index(
        "ix_predictions_model_created_at",
        TABLE,
        ["model_name", "created_at"],
        unique=False,
        schema=SCHEMA,
    )

    conn = op.get_bind()
    # Explicitly ensure PUBLIC has no privileges on the table.
    conn.execute(sa.text(f'REVOKE ALL ON TABLE "{SCHEMA}"."{TABLE}" FROM PUBLIC'))
    if _app_role_exists(conn):
        conn.execute(
            sa.text(f'GRANT USAGE ON SCHEMA "{SCHEMA}" TO "{APP_ROLE}"')
        )
        conn.execute(
            sa.text(
                f'GRANT SELECT, INSERT ON TABLE "{SCHEMA}"."{TABLE}" TO "{APP_ROLE}"'
            )
        )
        seq_name = conn.execute(
            sa.text("SELECT pg_get_serial_sequence(:tbl, 'seq')"),
            {"tbl": f"{SCHEMA}.{TABLE}"},
        ).scalar_one_or_none()
        if seq_name:
            conn.execute(
                sa.text(f'REVOKE ALL ON SEQUENCE {seq_name} FROM PUBLIC')
            )
            conn.execute(
                sa.text(
                    f'GRANT USAGE, SELECT ON SEQUENCE {seq_name} TO "{APP_ROLE}"'
                )
            )


def downgrade() -> None:
    conn = op.get_bind()
    if _app_role_exists(conn):
        seq_name = conn.execute(
            sa.text("SELECT pg_get_serial_sequence(:tbl, 'seq')"),
            {"tbl": f"{SCHEMA}.{TABLE}"},
        ).scalar_one_or_none()
        if seq_name:
            conn.execute(
                sa.text(f'REVOKE ALL ON SEQUENCE {seq_name} FROM "{APP_ROLE}"')
            )
        conn.execute(
            sa.text(f'REVOKE ALL ON TABLE "{SCHEMA}"."{TABLE}" FROM "{APP_ROLE}"')
        )
    op.drop_index("ix_predictions_model_created_at", table_name=TABLE, schema=SCHEMA)
    op.drop_index("ix_predictions_created_at", table_name=TABLE, schema=SCHEMA)
    op.drop_index("ix_predictions_experiment_id_seq", table_name=TABLE, schema=SCHEMA)
    op.drop_index("ix_predictions_model_name_seq", table_name=TABLE, schema=SCHEMA)
    op.drop_table(TABLE, schema=SCHEMA)
