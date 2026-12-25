"""Alembic migration environment for Project TITAN.

Uses administrator credentials (POSTGRES_USER / POSTGRES_PASSWORD) loaded
from the project root ``.env`` via SQLAlchemy ``URL.create()``.
Supports ``-x db_name=<name>`` for isolated test database verification.
"""
from __future__ import annotations

from logging.config import fileConfig

from alembic import context
from sqlalchemy import create_engine, pool, text

from configs.database_config import DEFAULT_SCHEMA, load_database_config
from src.database.base import Base
import src.database.models  # noqa: F401 - register ORM metadata

config = context.config

if config.config_file_name is not None:
    fileConfig(config.config_file_name)

target_metadata = Base.metadata


def _get_migration_settings():
    x_args = context.get_x_argument(as_dictionary=True)
    db_override = x_args.get("db_name")
    schema = x_args.get("schema") or DEFAULT_SCHEMA
    db_cfg = load_database_config(role="admin", schema=schema)
    url = db_cfg.build_url(role="admin", database_override=db_override)
    return db_cfg, url, schema


def include_object(obj, name, type_, reflected, compare_to):
    if type_ == "table" and obj.schema != target_metadata.schema:
        return False
    return True


def run_migrations_offline() -> None:
    """Run migrations in offline mode without connecting to PostgreSQL."""
    db_cfg, url, schema = _get_migration_settings()
    context.configure(
        url=url.render_as_string(hide_password=True),
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        version_table="alembic_version",
        version_table_schema=schema,
        include_schemas=True,
        include_object=include_object,
        compare_type=True,
        compare_server_default=True,
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """Run migrations online using a null-pooled admin connection."""
    db_cfg, url, schema = _get_migration_settings()
    connectable = create_engine(
        url,
        poolclass=pool.NullPool,
        hide_parameters=True,
        connect_args={"connect_timeout": 10},
    )
    try:
        with connectable.connect() as connection:
            # Ensure target schema exists (admin role only).
            connection.execute(text(f'CREATE SCHEMA IF NOT EXISTS "{schema}"'))
            connection.commit()

            context.configure(
                connection=connection,
                target_metadata=target_metadata,
                version_table="alembic_version",
                version_table_schema=schema,
                include_schemas=True,
                include_object=include_object,
                compare_type=True,
                compare_server_default=True,
            )
            with context.begin_transaction():
                context.run_migrations()
    finally:
        connectable.dispose()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
