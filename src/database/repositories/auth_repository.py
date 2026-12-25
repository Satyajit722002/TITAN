"""Repository for TITAN users and transactional refresh-token rotation."""
from __future__ import annotations

from datetime import datetime, timezone
from uuid import uuid4

from sqlalchemy import select, update
from sqlalchemy.orm import Session, sessionmaker

from src.database.models.auth import RefreshSessionRecord, UserRecord
from src.database.session import session_scope, transaction_scope


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class AuthRepository:
    """Data-access layer for ``titan.users`` and ``titan.refresh_sessions``."""

    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self.session_factory = session_factory

    def get_user_by_username(self, username: str) -> UserRecord | None:
        with session_scope(self.session_factory) as session:
            return session.scalar(select(UserRecord).where(UserRecord.username == username))

    def get_user_by_id(self, user_id: str) -> UserRecord | None:
        with session_scope(self.session_factory) as session:
            return session.get(UserRecord, user_id)

    def create_user(
        self,
        *,
        username: str,
        password_hash: str,
        role: str,
        email: str | None = None,
        is_active: bool = True,
    ) -> dict[str, object]:
        now = _utcnow()
        rec = UserRecord(
            user_id=str(uuid4()),
            username=username,
            email=email,
            password_hash=password_hash,
            role=role,
            is_active=is_active,
            created_at=now,
            updated_at=now,
        )
        with transaction_scope(self.session_factory) as session:
            session.add(rec)
            session.flush()
            return rec.to_public_dict()

    def record_login(self, user_id: str) -> None:
        now = _utcnow()
        with transaction_scope(self.session_factory) as session:
            session.execute(
                update(UserRecord)
                .where(UserRecord.user_id == user_id)
                .values(last_login_at=now, updated_at=now)
            )

    def create_refresh_session(
        self,
        *,
        user_id: str,
        token_hash: str,
        expires_at: datetime,
        family_id: str | None = None,
        user_agent: str | None = None,
        ip_address: str | None = None,
    ) -> RefreshSessionRecord:
        rec = RefreshSessionRecord(
            session_id=str(uuid4()),
            user_id=user_id,
            family_id=family_id or str(uuid4()),
            token_hash=token_hash,
            expires_at=expires_at,
            created_at=_utcnow(),
            user_agent=user_agent[:255] if user_agent else None,
            ip_address=ip_address[:64] if ip_address else None,
        )
        with transaction_scope(self.session_factory) as session:
            session.add(rec)
            session.flush()
            session.expunge(rec)
            return rec

    def rotate_refresh_session(
        self,
        *,
        old_token_hash: str,
        new_token_hash: str,
        new_expires_at: datetime,
        user_agent: str | None = None,
        ip_address: str | None = None,
    ) -> tuple[UserRecord, RefreshSessionRecord] | None:
        """Atomically rotate a refresh token with reuse-detection family revocation.

        Uses ``SELECT ... FOR UPDATE`` so concurrent refresh requests cannot
        both succeed with the same token.
        """
        now = _utcnow()
        with transaction_scope(self.session_factory) as session:
            old = session.scalar(
                select(RefreshSessionRecord)
                .where(RefreshSessionRecord.token_hash == old_token_hash)
                .with_for_update()
            )
            if old is None:
                return None
            # Reuse detection: revoked token presented again -> revoke entire family.
            if old.revoked_at is not None:
                session.execute(
                    update(RefreshSessionRecord)
                    .where(
                        RefreshSessionRecord.family_id == old.family_id,
                        RefreshSessionRecord.revoked_at.is_(None),
                    )
                    .values(revoked_at=now)
                )
                return None
            if old.expires_at <= now:
                old.revoked_at = now
                return None

            user = session.get(UserRecord, old.user_id)
            if user is None or not user.is_active:
                old.revoked_at = now
                return None

            new_rec = RefreshSessionRecord(
                session_id=str(uuid4()),
                user_id=old.user_id,
                family_id=old.family_id,
                token_hash=new_token_hash,
                expires_at=new_expires_at,
                created_at=now,
                user_agent=user_agent[:255] if user_agent else None,
                ip_address=ip_address[:64] if ip_address else None,
            )
            session.add(new_rec)
            session.flush()
            old.revoked_at = now
            old.replaced_by_id = new_rec.session_id
            session.expunge(user)
            session.expunge(new_rec)
            return user, new_rec

    def revoke_refresh_token(self, token_hash: str) -> bool:
        now = _utcnow()
        with transaction_scope(self.session_factory) as session:
            result = session.execute(
                update(RefreshSessionRecord)
                .where(
                    RefreshSessionRecord.token_hash == token_hash,
                    RefreshSessionRecord.revoked_at.is_(None),
                )
                .values(revoked_at=now)
            )
            return bool(result.rowcount)
