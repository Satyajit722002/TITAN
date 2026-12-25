"""Session factory and context-managed transaction helpers."""
from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

from sqlalchemy.engine import Engine
from sqlalchemy.exc import IntegrityError, OperationalError, SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from configs.database_config import DatabaseConfig, DatabaseRole, redact_secrets
from src.database.engine import get_engine
from src.database.exceptions import (
    DatabaseConnectionError,
    DatabaseIntegrityError,
    DatabaseTransactionError,
)


def create_session_factory(
    engine: Engine | None = None,
    *,
    config: DatabaseConfig | None = None,
    role: DatabaseRole = "app",
) -> sessionmaker[Session]:
    """Build a SQLAlchemy 2.x session factory with explicit transaction control."""
    target_engine = engine if engine is not None else get_engine(config=config, role=role)
    return sessionmaker(
        bind=target_engine,
        class_=Session,
        autoflush=False,
        expire_on_commit=False,
    )


@contextmanager
def session_scope(
    session_factory: sessionmaker[Session] | None = None,
    *,
    config: DatabaseConfig | None = None,
    role: DatabaseRole = "app",
    commit: bool = False,
) -> Iterator[Session]:
    """Yield a managed Session with automatic rollback on error and guaranteed cleanup.

    Callers own transaction boundaries: set ``commit=True`` (or use
    ``transaction_scope``) when writes should be committed on normal exit.
    """
    factory = (
        session_factory
        if session_factory is not None
        else create_session_factory(config=config, role=role)
    )
    secrets = config.secrets() if config is not None else ()
    session = factory()
    try:
        yield session
        if commit:
            session.commit()
    except IntegrityError as exc:
        session.rollback()
        raise DatabaseIntegrityError(
            redact_secrets(f"Database constraint violation: {exc.orig}", secrets)
        ) from exc
    except OperationalError as exc:
        session.rollback()
        raise DatabaseConnectionError(
            redact_secrets(f"Database operational failure: {exc.orig}", secrets)
        ) from exc
    except SQLAlchemyError as exc:
        session.rollback()
        raise DatabaseTransactionError(
            redact_secrets(f"Database transaction failed: {type(exc).__name__}", secrets)
        ) from exc
    except BaseException:
        session.rollback()
        raise
    finally:
        session.close()


@contextmanager
def transaction_scope(
    session_factory: sessionmaker[Session] | None = None,
    *,
    config: DatabaseConfig | None = None,
    role: DatabaseRole = "app",
) -> Iterator[Session]:
    """Convenience write context manager that commits on success and rolls back on error."""
    with session_scope(
        session_factory=session_factory,
        config=config,
        role=role,
        commit=True,
    ) as session:
        yield session
