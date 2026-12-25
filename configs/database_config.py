"""Secure PostgreSQL configuration loaded from the project root .env file."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Literal, Mapping
import os
import re

from dotenv import dotenv_values
from sqlalchemy.engine import URL

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ENV_PATH = PROJECT_ROOT / ".env"
DEFAULT_SCHEMA = "titan"

# Pool defaults respect titan_app's max connection limit (10).
# For multi-worker deployments (e.g., gunicorn/uvicorn with N workers),
# size each worker so N * (pool_size + max_overflow) <= 10.
DEFAULT_POOL_SIZE = 5
DEFAULT_MAX_OVERFLOW = 2
DEFAULT_POOL_TIMEOUT = 30
DEFAULT_POOL_RECYCLE = 1800
DEFAULT_POOL_PRE_PING = True

DatabaseRole = Literal["app", "admin"]
_IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,62}$")


def redact_secrets(text: str, secrets: Iterable[str | None]) -> str:
    """Replace any non-empty secret value in text with a redaction marker."""
    sanitized = str(text)
    for secret in secrets:
        if secret and len(secret) >= 2:
            sanitized = sanitized.replace(secret, "***REDACTED***")
    return sanitized


def _parse_int(raw: object, name: str, *, minimum: int, maximum: int | None = None) -> int:
    if isinstance(raw, bool):
        raise ValueError(f"Invalid {name}: expected integer.")
    try:
        value = int(str(raw).strip())
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid {name}: expected integer.") from exc
    if value < minimum or (maximum is not None and value > maximum):
        bound = f"{minimum}..{maximum}" if maximum is not None else f">= {minimum}"
        raise ValueError(f"Invalid {name}: must be {bound}.")
    return value


def _require_non_empty(raw: str | None, name: str) -> str:
    if raw is None or not str(raw).strip():
        raise ValueError(f"Missing required database configuration variable: {name}")
    return str(raw).strip()


@dataclass(frozen=True)
class DatabaseConfig:
    """Validated PostgreSQL configuration with separate admin and app credentials.

    Connection pool guidance:
        titan_app has a role-level connection limit of 10.
        Default single-process sizing is pool_size=5 + max_overflow=2 (max 7).
        Multi-worker API deployments must reduce per-worker pool settings so that
        total concurrent connections across all workers stay below the role limit.
    """

    host: str
    port: int
    database: str
    schema: str = DEFAULT_SCHEMA
    app_user: str | None = None
    app_password: str | None = field(default=None, repr=False)
    admin_user: str | None = None
    admin_password: str | None = field(default=None, repr=False)
    pool_size: int = DEFAULT_POOL_SIZE
    max_overflow: int = DEFAULT_MAX_OVERFLOW
    pool_timeout: int = DEFAULT_POOL_TIMEOUT
    pool_recycle: int = DEFAULT_POOL_RECYCLE
    pool_pre_ping: bool = DEFAULT_POOL_PRE_PING
    echo: bool = False
    hide_parameters: bool = True

    def __post_init__(self) -> None:
        self.validate(role=None)

    def validate(self, role: DatabaseRole | None = "app") -> None:
        _require_non_empty(self.host, "POSTGRES_HOST")
        _require_non_empty(self.database, "POSTGRES_DB")
        if type(self.port) is not int or not (1 <= self.port <= 65535):
            raise ValueError("Invalid POSTGRES_PORT: must be between 1 and 65535.")
        if not isinstance(self.schema, str) or not _IDENTIFIER_RE.fullmatch(self.schema):
            raise ValueError("Invalid PostgreSQL schema identifier.")
        if type(self.pool_size) is not int or self.pool_size < 1:
            raise ValueError("pool_size must be an integer >= 1.")
        if type(self.max_overflow) is not int or self.max_overflow < 0:
            raise ValueError("max_overflow must be an integer >= 0.")
        if type(self.pool_timeout) is not int or self.pool_timeout < 1:
            raise ValueError("pool_timeout must be an integer >= 1.")
        if type(self.pool_recycle) is not int or self.pool_recycle < 0:
            raise ValueError("pool_recycle must be an integer >= 0.")
        for flag_name in ("pool_pre_ping", "echo", "hide_parameters"):
            if type(getattr(self, flag_name)) is not bool:
                raise ValueError(f"{flag_name} must be a boolean.")

        if role == "app":
            _require_non_empty(self.app_user, "POSTGRES_APP_USER")
            _require_non_empty(self.app_password, "POSTGRES_APP_PASSWORD")
        elif role == "admin":
            _require_non_empty(self.admin_user, "POSTGRES_USER")
            _require_non_empty(self.admin_password, "POSTGRES_PASSWORD")
        elif role is not None:
            raise ValueError(f"Unsupported database role: {role}")

    def build_url(self, role: DatabaseRole = "app", *, database_override: str | None = None) -> URL:
        """Build a SQLAlchemy URL safely via URL.create() with no credential fallback."""
        self.validate(role=role)
        if role == "app":
            username, password = self.app_user, self.app_password
        elif role == "admin":
            username, password = self.admin_user, self.admin_password
        else:
            raise ValueError(f"Unsupported database role: {role}")

        target_db = _require_non_empty(database_override, "database") if database_override else self.database
        return URL.create(
            drivername="postgresql+psycopg",
            username=username,
            password=password,
            host=self.host,
            port=self.port,
            database=target_db,
        )

    def secrets(self) -> tuple[str, ...]:
        return tuple(s for s in (self.app_password, self.admin_password) if s)

    def safe_summary(self, role: DatabaseRole = "app") -> dict[str, object]:
        """Return non-sensitive connection metadata safe for logging/health reports."""
        username = self.app_user if role == "app" else self.admin_user
        return {
            "role": role,
            "host": self.host,
            "port": self.port,
            "database": self.database,
            "schema": self.schema,
            "user": username,
            "pool_size": self.pool_size,
            "max_overflow": self.max_overflow,
            "pool_timeout": self.pool_timeout,
            "pool_recycle": self.pool_recycle,
            "pool_pre_ping": self.pool_pre_ping,
            "echo": self.echo,
            "hide_parameters": self.hide_parameters,
        }


def load_database_config(
    env_path: Path | str | None = None,
    *,
    role: DatabaseRole = "app",
    environ: Mapping[str, str] | None = None,
    schema: str = DEFAULT_SCHEMA,
    pool_size: int = DEFAULT_POOL_SIZE,
    max_overflow: int = DEFAULT_MAX_OVERFLOW,
    pool_timeout: int = DEFAULT_POOL_TIMEOUT,
    pool_recycle: int = DEFAULT_POOL_RECYCLE,
    pool_pre_ping: bool = DEFAULT_POOL_PRE_PING,
    echo: bool = False,
    hide_parameters: bool = True,
) -> DatabaseConfig:
    """Load and validate DatabaseConfig independently of the current working directory.

    Precedence: explicit ``environ`` mapping (when supplied) > process env > root ``.env``.
    When ``role="app"``, only ``POSTGRES_APP_USER``/``POSTGRES_APP_PASSWORD`` are accepted;
    there is never an implicit fallback to administrator credentials.
    """
    if environ is not None:
        source: dict[str, str | None] = dict(environ)
    else:
        resolved_env = Path(env_path) if env_path is not None else DEFAULT_ENV_PATH
        file_values = dotenv_values(resolved_env) if resolved_env.is_file() else {}
        source = dict(file_values)
        for key in (
            "POSTGRES_DB",
            "POSTGRES_HOST",
            "POSTGRES_PORT",
            "POSTGRES_USER",
            "POSTGRES_PASSWORD",
            "POSTGRES_APP_USER",
            "POSTGRES_APP_PASSWORD",
        ):
            if key in os.environ and os.environ[key] != "":
                source[key] = os.environ[key]

    database = _require_non_empty(source.get("POSTGRES_DB"), "POSTGRES_DB")
    host = _require_non_empty(source.get("POSTGRES_HOST"), "POSTGRES_HOST")
    port_raw = _require_non_empty(source.get("POSTGRES_PORT"), "POSTGRES_PORT")
    port = _parse_int(port_raw, "POSTGRES_PORT", minimum=1, maximum=65535)

    app_user = source.get("POSTGRES_APP_USER")
    app_password = source.get("POSTGRES_APP_PASSWORD")
    admin_user = source.get("POSTGRES_USER")
    admin_password = source.get("POSTGRES_PASSWORD")

    config = DatabaseConfig(
        host=host,
        port=port,
        database=database,
        schema=schema,
        app_user=app_user.strip() if app_user and app_user.strip() else None,
        app_password=app_password if app_password else None,
        admin_user=admin_user.strip() if admin_user and admin_user.strip() else None,
        admin_password=admin_password if admin_password else None,
        pool_size=pool_size,
        max_overflow=max_overflow,
        pool_timeout=pool_timeout,
        pool_recycle=pool_recycle,
        pool_pre_ping=pool_pre_ping,
        echo=echo,
        hide_parameters=hide_parameters,
    )
    config.validate(role=role)
    return config
