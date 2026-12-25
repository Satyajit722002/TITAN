"""Validated configuration for the TITAN FastAPI backend (Phase 15-16)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import dotenv_values

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ENV_PATH = PROJECT_ROOT / ".env"

ALLOWED_ARTIFACT_ROOTS: tuple[Path, ...] = (
    PROJECT_ROOT / "outputs" / "explainability",
    PROJECT_ROOT / "outputs" / "evaluation",
    PROJECT_ROOT / "outputs" / "analytics",
    PROJECT_ROOT / "outputs" / "inference" / "verification",
    PROJECT_ROOT / "outputs" / "profiling",
    PROJECT_ROOT / "outputs" / "training",
)


def _split_csv(value: str | None, default: tuple[str, ...]) -> tuple[str, ...]:
    if not value:
        return default
    parts = [p.strip() for p in value.split(",") if p.strip()]
    return tuple(parts) if parts else default


@dataclass(frozen=True)
class APIConfig:
    """Immutable validated API settings loaded from root ``.env`` and process env."""

    env: str = "development"
    host: str = "127.0.0.1"
    port: int = 8000
    cors_origins: tuple[str, ...] = ("http://localhost:5173", "http://127.0.0.1:5173")
    trusted_hosts: tuple[str, ...] = ("127.0.0.1", "localhost", "testserver")
    jwt_secret: str = ""
    jwt_issuer: str = "titan-api"
    jwt_audience: str = "titan-clients"
    access_token_ttl_seconds: int = 900
    refresh_token_ttl_seconds: int = 604800
    ws_ticket_ttl_seconds: int = 60
    max_upload_bytes: int = 10 * 1024 * 1024
    max_batch_images: int = 16
    max_batch_total_bytes: int = 32 * 1024 * 1024
    max_image_pixels: int = 16_000_000
    gpu_queue_size: int = 8
    gpu_acquire_timeout_seconds: float = 15.0
    cpu_concurrency_limit: int = 4
    request_timeout_seconds: float = 120.0
    thermal_limit_c: float = 80.0
    min_free_vram_mib: float = 512.0
    login_rate_limit_attempts: int = 10
    login_rate_limit_window_seconds: int = 60
    cookie_secure: bool = False
    artifact_roots: tuple[Path, ...] = field(default_factory=lambda: ALLOWED_ARTIFACT_ROOTS)

    def __post_init__(self) -> None:
        if self.env not in ("development", "production", "testing"):
            raise ValueError(f"Invalid API environment: {self.env}")
        if not (1 <= self.port <= 65535):
            raise ValueError("API port must be in 1..65535")
        if len(self.jwt_secret) < 32:
            raise ValueError("TITAN_JWT_SECRET must be at least 32 characters.")
        if self.access_token_ttl_seconds < 60 or self.refresh_token_ttl_seconds < 300:
            raise ValueError("Invalid token TTL configuration.")
        if self.gpu_queue_size < 1 or self.gpu_acquire_timeout_seconds <= 0:
            raise ValueError("Invalid GPU queue configuration.")
        if self.max_upload_bytes < 1024 or self.max_batch_images < 1:
            raise ValueError("Invalid upload limit configuration.")

    def secrets(self) -> tuple[str, ...]:
        return (self.jwt_secret,)


def load_api_config(
    *,
    env_path: Path | None = None,
    environ: dict[str, str] | None = None,
) -> APIConfig:
    """Load API config from root ``.env`` with process environment overrides.

    Never prints or silently generates a random JWT secret on startup.
    """
    source: dict[str, str] = {}
    if environ is not None:
        source.update({k: str(v) for k, v in environ.items() if v is not None})
    else:
        path = Path(env_path) if env_path is not None else DEFAULT_ENV_PATH
        if path.exists():
            file_vals = dotenv_values(path)
            for k, v in file_vals.items():
                if v is not None and str(v) != "":
                    source[k] = str(v)
        for k, v in os.environ.items():
            if v != "":
                source[k] = v

    env_mode = source.get("TITAN_API_ENV", "development").strip().lower()
    jwt_secret = source.get("TITAN_JWT_SECRET", "")
    if not jwt_secret:
        raise ValueError(
            "TITAN_JWT_SECRET is required in root .env or environment; refusing to generate an ephemeral secret."
        )

    return APIConfig(
        env=env_mode,
        host=source.get("TITAN_API_HOST", "127.0.0.1"),
        port=int(source.get("TITAN_API_PORT", "8000")),
        cors_origins=_split_csv(
            source.get("TITAN_API_CORS_ORIGINS"),
            ("http://localhost:5173", "http://127.0.0.1:5173"),
        ),
        trusted_hosts=_split_csv(
            source.get("TITAN_API_TRUSTED_HOSTS"),
            ("127.0.0.1", "localhost", "testserver"),
        ),
        jwt_secret=jwt_secret,
        jwt_issuer=source.get("TITAN_JWT_ISSUER", "titan-api"),
        jwt_audience=source.get("TITAN_JWT_AUDIENCE", "titan-clients"),
        access_token_ttl_seconds=int(source.get("TITAN_ACCESS_TOKEN_TTL_SECONDS", "900")),
        refresh_token_ttl_seconds=int(source.get("TITAN_REFRESH_TOKEN_TTL_SECONDS", "604800")),
        ws_ticket_ttl_seconds=int(source.get("TITAN_WS_TICKET_TTL_SECONDS", "60")),
        max_upload_bytes=int(source.get("TITAN_MAX_UPLOAD_BYTES", str(10 * 1024 * 1024))),
        max_batch_images=int(source.get("TITAN_MAX_BATCH_IMAGES", "16")),
        max_batch_total_bytes=int(source.get("TITAN_MAX_BATCH_TOTAL_BYTES", str(32 * 1024 * 1024))),
        gpu_queue_size=int(source.get("TITAN_GPU_QUEUE_SIZE", "8")),
        gpu_acquire_timeout_seconds=float(source.get("TITAN_GPU_ACQUIRE_TIMEOUT_SECONDS", "15")),
        cpu_concurrency_limit=int(source.get("TITAN_CPU_CONCURRENCY_LIMIT", "4")),
        request_timeout_seconds=float(source.get("TITAN_REQUEST_TIMEOUT_SECONDS", "120")),
        thermal_limit_c=float(source.get("TITAN_THERMAL_LIMIT_C", "80.0")),
        min_free_vram_mib=float(source.get("TITAN_MIN_FREE_VRAM_MIB", "512.0")),
        login_rate_limit_attempts=int(source.get("TITAN_LOGIN_RATE_LIMIT_ATTEMPTS", "10")),
        login_rate_limit_window_seconds=int(source.get("TITAN_LOGIN_RATE_LIMIT_WINDOW_SECONDS", "60")),
        cookie_secure=source.get("TITAN_COOKIE_SECURE", "false").lower() in ("1", "true", "yes")
        or env_mode == "production",
    )
