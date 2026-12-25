"""JWT access tokens, hashed opaque refresh tokens, and short-lived WS tickets."""
from __future__ import annotations

import hashlib
import secrets
from datetime import datetime, timedelta, timezone
from typing import Any
from uuid import uuid4

import jwt

from configs.api_config import APIConfig

ALLOWED_JWT_ALGORITHMS = ("HS256",)


def hash_opaque_token(token: str) -> str:
    """Return SHA-256 hex digest for storing refresh tokens without plaintext."""
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def generate_refresh_token() -> tuple[str, str]:
    """Return ``(plaintext_token, sha256_hash)`` for a cryptographically strong token."""
    raw = secrets.token_urlsafe(48)
    return raw, hash_opaque_token(raw)


def create_access_token(
    config: APIConfig,
    *,
    user_id: str,
    username: str,
    role: str,
) -> tuple[str, datetime]:
    """Create a short-lived signed HS256 JWT access token."""
    now = datetime.now(timezone.utc)
    expires_at = now + timedelta(seconds=config.access_token_ttl_seconds)
    payload: dict[str, Any] = {
        "sub": user_id,
        "username": username,
        "role": role,
        "type": "access",
        "jti": str(uuid4()),
        "iss": config.jwt_issuer,
        "aud": config.jwt_audience,
        "iat": int(now.timestamp()),
        "exp": int(expires_at.timestamp()),
    }
    token = jwt.encode(payload, config.jwt_secret, algorithm="HS256")
    return token, expires_at


def create_ws_ticket(
    config: APIConfig,
    *,
    user_id: str,
    username: str,
    role: str,
) -> tuple[str, datetime]:
    """Create a short-lived single-purpose WebSocket auth ticket."""
    now = datetime.now(timezone.utc)
    expires_at = now + timedelta(seconds=config.ws_ticket_ttl_seconds)
    payload: dict[str, Any] = {
        "sub": user_id,
        "username": username,
        "role": role,
        "type": "ws_ticket",
        "jti": str(uuid4()),
        "iss": config.jwt_issuer,
        "aud": config.jwt_audience,
        "iat": int(now.timestamp()),
        "exp": int(expires_at.timestamp()),
    }
    token = jwt.encode(payload, config.jwt_secret, algorithm="HS256")
    return token, expires_at


def decode_token(
    config: APIConfig,
    token: str,
    *,
    expected_type: str = "access",
) -> dict[str, Any]:
    """Validate signature, algorithm allowlist, issuer, audience, exp, and token type."""
    claims = jwt.decode(
        token,
        config.jwt_secret,
        algorithms=list(ALLOWED_JWT_ALGORITHMS),
        issuer=config.jwt_issuer,
        audience=config.jwt_audience,
        options={"require": ["sub", "exp", "iat", "iss", "aud", "jti", "role"]},
    )
    if claims.get("type") != expected_type:
        raise jwt.InvalidTokenError("Unexpected token type.")
    return claims
