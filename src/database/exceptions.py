"""Structured database exceptions with no credential leakage."""


class DatabaseError(Exception):
    """Base exception for TITAN database operations."""


class DatabaseConfigError(DatabaseError, ValueError):
    """Raised when database configuration is missing or invalid."""


class DatabaseConnectionError(DatabaseError):
    """Raised when PostgreSQL cannot be reached or authentication fails."""


class DatabaseIntegrityError(DatabaseError):
    """Raised when a database uniqueness, check, or foreign-key constraint fails."""


class DatabaseTransactionError(DatabaseError):
    """Raised when a database transaction fails unexpectedly."""


class DatabaseMigrationError(DatabaseError):
    """Raised when SQLite-to-PostgreSQL migration or verification fails."""
