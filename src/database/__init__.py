"""TITAN PostgreSQL & SQLAlchemy 2.x database infrastructure."""
from src.database.base import Base, TITAN_SCHEMA
from src.database.engine import create_db_engine, dispose_engine, get_engine
from src.database.exceptions import (
    DatabaseConfigError,
    DatabaseConnectionError,
    DatabaseError,
    DatabaseIntegrityError,
    DatabaseMigrationError,
    DatabaseTransactionError,
)
from src.database.health import check_database_health
from src.database.session import create_session_factory, session_scope, transaction_scope

__all__ = [
    "Base",
    "TITAN_SCHEMA",
    "create_db_engine",
    "dispose_engine",
    "get_engine",
    "create_session_factory",
    "session_scope",
    "transaction_scope",
    "check_database_health",
    "DatabaseError",
    "DatabaseConfigError",
    "DatabaseConnectionError",
    "DatabaseIntegrityError",
    "DatabaseMigrationError",
    "DatabaseTransactionError",
]
