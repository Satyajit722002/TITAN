"""Authentication endpoints: login, refresh rotation, logout, me, WS ticket."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Cookie, Depends, Header, Request, Response

from src.api.dependencies import get_current_user, get_state
from src.api.exceptions import RateLimitError, UnauthorizedError
from src.api.lifespan import AppState
from src.api.schemas.common import (
    LoginRequest,
    RefreshRequest,
    TokenResponse,
    UserPublic,
    WSTicketResponse,
)
from src.api.security.passwords import verify_password
from src.api.security.tokens import (
    create_access_token,
    create_ws_ticket,
    generate_refresh_token,
    hash_opaque_token,
)

REFRESH_COOKIE_NAME = "titan_refresh_token"

router = APIRouter(prefix="/api/v1/auth", tags=["auth"])


def _set_refresh_cookie(response: Response, state: AppState, raw_refresh: str) -> None:
    response.set_cookie(
        key=REFRESH_COOKIE_NAME,
        value=raw_refresh,
        httponly=True,
        samesite="lax",
        secure=state.config.cookie_secure,
        max_age=state.config.refresh_token_ttl_seconds,
        path="/api/v1/auth",
    )


@router.post("/login", response_model=TokenResponse)
def login(
    payload: LoginRequest,
    request: Request,
    response: Response,
    state: AppState = Depends(get_state),
    user_agent: str | None = Header(default=None),
) -> TokenResponse:
    client_ip = request.client.host if request.client else "unknown"
    rate_key = f"{client_ip}:{payload.username.lower()}"
    if not state.login_limiter.allow(rate_key):
        raise RateLimitError("Too many login attempts. Please wait and try again.")

    user = state.auth_repo.get_user_by_username(payload.username)
    if user is None or not user.is_active or not verify_password(user.password_hash, payload.password):
        raise UnauthorizedError("Invalid username or password.")

    state.login_limiter.reset(rate_key)
    state.auth_repo.record_login(user.user_id)

    access_token, _ = create_access_token(
        state.config,
        user_id=user.user_id,
        username=user.username,
        role=user.role,
    )
    raw_refresh, refresh_hash = generate_refresh_token()
    expires_at = datetime.now(timezone.utc) + timedelta(seconds=state.config.refresh_token_ttl_seconds)
    state.auth_repo.create_refresh_session(
        user_id=user.user_id,
        token_hash=refresh_hash,
        expires_at=expires_at,
        user_agent=user_agent,
        ip_address=client_ip,
    )
    _set_refresh_cookie(response, state, raw_refresh)
    return TokenResponse(
        access_token=access_token,
        refresh_token=raw_refresh,
        expires_in=state.config.access_token_ttl_seconds,
        user=UserPublic(**user.to_public_dict()),
    )


@router.post("/refresh", response_model=TokenResponse)
def refresh(
    payload: RefreshRequest,
    request: Request,
    response: Response,
    state: AppState = Depends(get_state),
    cookie_token: str | None = Cookie(default=None, alias=REFRESH_COOKIE_NAME),
    user_agent: str | None = Header(default=None),
) -> TokenResponse:
    raw_old = payload.refresh_token or cookie_token
    if not raw_old:
        raise UnauthorizedError("Missing refresh token.")
    old_hash = hash_opaque_token(raw_old)
    raw_new, new_hash = generate_refresh_token()
    new_expires = datetime.now(timezone.utc) + timedelta(seconds=state.config.refresh_token_ttl_seconds)
    client_ip = request.client.host if request.client else "unknown"

    rotated = state.auth_repo.rotate_refresh_session(
        old_token_hash=old_hash,
        new_token_hash=new_hash,
        new_expires_at=new_expires,
        user_agent=user_agent,
        ip_address=client_ip,
    )
    if rotated is None:
        response.delete_cookie(REFRESH_COOKIE_NAME, path="/api/v1/auth")
        raise UnauthorizedError("Refresh token is invalid, expired, or revoked.")

    user, _new_rec = rotated
    access_token, _ = create_access_token(
        state.config,
        user_id=user.user_id,
        username=user.username,
        role=user.role,
    )
    _set_refresh_cookie(response, state, raw_new)
    return TokenResponse(
        access_token=access_token,
        refresh_token=raw_new,
        expires_in=state.config.access_token_ttl_seconds,
        user=UserPublic(**user.to_public_dict()),
    )


@router.post("/logout")
def logout(
    payload: RefreshRequest,
    response: Response,
    state: AppState = Depends(get_state),
    cookie_token: str | None = Cookie(default=None, alias=REFRESH_COOKIE_NAME),
) -> dict[str, object]:
    raw = payload.refresh_token or cookie_token
    revoked = False
    if raw:
        revoked = state.auth_repo.revoke_refresh_token(hash_opaque_token(raw))
    response.delete_cookie(REFRESH_COOKIE_NAME, path="/api/v1/auth")
    return {"status": "ok", "revoked": revoked}


@router.get("/me", response_model=UserPublic)
def me(user: dict = Depends(get_current_user)) -> UserPublic:
    return UserPublic(**user)


@router.post("/ws-ticket", response_model=WSTicketResponse)
def ws_ticket(
    state: AppState = Depends(get_state),
    user: dict = Depends(get_current_user),
) -> WSTicketResponse:
    ticket, _ = create_ws_ticket(
        state.config,
        user_id=str(user["user_id"]),
        username=str(user["username"]),
        role=str(user["role"]),
    )
    return WSTicketResponse(ticket=ticket, expires_in=state.config.ws_ticket_ttl_seconds)
