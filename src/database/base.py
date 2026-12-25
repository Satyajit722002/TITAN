"""SQLAlchemy 2.x declarative base with consistent naming conventions."""
from __future__ import annotations

from sqlalchemy import MetaData
from sqlalchemy.orm import DeclarativeBase

TITAN_SCHEMA = "titan"

NAMING_CONVENTION = {
    "ix": "ix_%(column_0_label)s",
    "uq": "uq_%(table_name)s_%(column_0_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}


class Base(DeclarativeBase):
    """Declarative base mapped to the ``titan`` PostgreSQL schema."""

    metadata = MetaData(
        schema=TITAN_SCHEMA,
        naming_convention=NAMING_CONVENTION,
    )
