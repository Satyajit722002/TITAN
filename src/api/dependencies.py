"""FastAPI dependency injection helpers for state, auth, and RBAC."""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jwt
from fastapi import Depends, Header, Request

from src.api.exceptions import ForbiddenError, UnauthorizedError
from src.api.lifespan import AppState
from src.api.security.tokens import decode_token


def get_state(request: Request) -> AppState:
    return request.app.state.titan


def get_current_user(
    state: AppState = Depends(get_state),
    authorization: str | None = Header(default=None),
) -> dict[str, Any]:
    if not authorization or not authorization.lower().startswith("bearer "):
        raise UnauthorizedError("Missing Bearer access token.")
    token = authorization.split(" ", 1)[1].strip()
    if not token:
        raise UnauthorizedError("Empty Bearer access token.")
    try:
        claims = decode_token(state.config, token, expected_type="access")
    except jwt.ExpiredSignatureError as exc:
        raise UnauthorizedError("Access token expired.") from exc
    except jwt.InvalidTokenError as exc:
        raise UnauthorizedError("Invalid access token.") from exc

    user = state.auth_repo.get_user_by_id(str(claims["sub"]))
    if user is None or not user.is_active:
        raise UnauthorizedError("User account is inactive or no longer exists.")
    return user.to_public_dict()


def require_roles(*allowed_roles: str) -> Callable[..., dict[str, Any]]:
    allowed = set(allowed_roles)

    def _checker(user: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
        if str(user.get("role")) not in allowed:
            raise ForbiddenError("Insufficient permissions for this operation.")
        return user

    return _checker
