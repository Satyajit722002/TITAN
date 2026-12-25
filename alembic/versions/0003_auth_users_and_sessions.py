"""Create titan.users and titan.refresh_sessions tables for FastAPI auth.

Revision ID: 0003_auth_users_and_sessions
Revises: 0002_explanations
Create Date: 2026-12-25
"""
from __future__ import annotations

from alembic import op
import sqlalchemy as sa

revision = "0003_auth_users_and_sessions"
down_revision = "0002_explanations"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "users",
        sa.Column("user_id", sa.String(length=36), primary_key=True, nullable=False),
        sa.Column("username", sa.String(length=64), nullable=False, unique=True),
        sa.Column("email", sa.String(length=255), nullable=True, unique=True),
        sa.Column("password_hash", sa.Text(), nullable=False),
        sa.Column("role", sa.String(length=16), nullable=False, server_default="viewer"),
        sa.Column("is_active", sa.Boolean(), nullable=False, server_default=sa.text("true")),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("last_login_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint("role IN ('admin', 'operator', 'viewer')", name="ck_users_role_valid"),
        schema="titan",
    )
    op.create_index("ix_users_username_lower", "users", ["username"], schema="titan")
    op.create_index("ix_users_role", "users", ["role"], schema="titan")

    op.create_table(
        "refresh_sessions",
        sa.Column("session_id", sa.String(length=36), primary_key=True, nullable=False),
        sa.Column(
            "user_id",
            sa.String(length=36),
            sa.ForeignKey("titan.users.user_id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("family_id", sa.String(length=36), nullable=False),
        sa.Column("token_hash", sa.String(length=64), nullable=False, unique=True),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("revoked_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("replaced_by_id", sa.String(length=36), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("user_agent", sa.String(length=255), nullable=True),
        sa.Column("ip_address", sa.String(length=64), nullable=True),
        schema="titan",
    )
    op.create_index("ix_refresh_sessions_user_id", "refresh_sessions", ["user_id"], schema="titan")
    op.create_index("ix_refresh_sessions_family_id", "refresh_sessions", ["family_id"], schema="titan")
    op.create_index("ix_refresh_sessions_expires_at", "refresh_sessions", ["expires_at"], schema="titan")

    op.execute("REVOKE ALL ON TABLE titan.users FROM PUBLIC")
    op.execute("REVOKE ALL ON TABLE titan.refresh_sessions FROM PUBLIC")
    op.execute("GRANT SELECT, INSERT, UPDATE ON TABLE titan.users TO titan_app")
    op.execute("GRANT SELECT, INSERT, UPDATE ON TABLE titan.refresh_sessions TO titan_app")


def downgrade() -> None:
    op.drop_index("ix_refresh_sessions_expires_at", table_name="refresh_sessions", schema="titan")
    op.drop_index("ix_refresh_sessions_family_id", table_name="refresh_sessions", schema="titan")
    op.drop_index("ix_refresh_sessions_user_id", table_name="refresh_sessions", schema="titan")
    op.drop_table("refresh_sessions", schema="titan")
    op.drop_index("ix_users_role", table_name="users", schema="titan")
    op.drop_index("ix_users_username_lower", table_name="users", schema="titan")
    op.drop_table("users", schema="titan")
