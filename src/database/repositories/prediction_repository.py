"""Repository layer isolating PostgreSQL persistence from inference logic."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Sequence

from sqlalchemy import func, select, text
from sqlalchemy.orm import Session, sessionmaker

from src.database.models.prediction import PredictionRecord
from src.database.session import session_scope, transaction_scope


def _normalize_dt(value: datetime | str | None, name: str) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, str):
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    elif isinstance(value, datetime):
        parsed = value
    else:
        raise ValueError(f"Invalid {name}: expected datetime or ISO string.")
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=timezone.utc)


def _validate_pagination(limit: int, offset: int) -> None:
    if type(limit) is not int or not (1 <= limit <= 1000):
        raise ValueError("Invalid pagination")
    if type(offset) is not int or offset < 0:
        raise ValueError("Invalid pagination")


class PredictionRepository:
    """Data-access repository for ``titan.predictions``."""

    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self._session_factory = session_factory

    def _apply_filters(
        self,
        stmt: Any,
        *,
        model_name: str | None = None,
        experiment_id: str | None = None,
        start_time: datetime | str | None = None,
        end_time: datetime | str | None = None,
        latency_scope: str | None = None,
        confidence_category: str | None = None,
    ) -> Any:
        start_dt = _normalize_dt(start_time, "start_time")
        end_dt = _normalize_dt(end_time, "end_time")
        if start_dt is not None and end_dt is not None and start_dt > end_dt:
            raise ValueError("start_time must be <= end_time.")

        if model_name is not None:
            stmt = stmt.where(PredictionRecord.model_name == model_name)
        if experiment_id is not None:
            stmt = stmt.where(PredictionRecord.experiment_id == experiment_id)
        if start_dt is not None:
            stmt = stmt.where(PredictionRecord.created_at >= start_dt)
        if end_dt is not None:
            stmt = stmt.where(PredictionRecord.created_at <= end_dt)
        if latency_scope is not None:
            stmt = stmt.where(PredictionRecord.latency_scope == latency_scope)
        if confidence_category is not None:
            stmt = stmt.where(PredictionRecord.confidence_category == confidence_category)
        return stmt

    def create(self, record: dict[str, Any], *, seq: int | None = None) -> dict[str, Any]:
        """Persist a single prediction record atomically."""
        with transaction_scope(self._session_factory) as session:
            row = PredictionRecord.from_record(record, seq=seq)
            session.add(row)
            session.flush()
            return row.to_dict()

    def create_batch(
        self,
        records: Sequence[dict[str, Any]],
        *,
        seqs: Sequence[int] | None = None,
    ) -> list[dict[str, Any]]:
        """Persist multiple prediction records in one atomic transaction."""
        if not records:
            raise ValueError("Cannot insert an empty batch of predictions.")
        if seqs is not None and len(seqs) != len(records):
            raise ValueError("Sequence list length must match records length.")

        with transaction_scope(self._session_factory) as session:
            rows = [
                PredictionRecord.from_record(rec, seq=seqs[idx] if seqs is not None else None)
                for idx, rec in enumerate(records)
            ]
            session.add_all(rows)
            session.flush()
            return [row.to_dict() for row in rows]

    def get_by_id(self, prediction_id: str) -> dict[str, Any] | None:
        """Fetch a single prediction record by UUID string, or None if missing."""
        if not isinstance(prediction_id, str) or not prediction_id.strip():
            return None
        with session_scope(self._session_factory, commit=False) as session:
            stmt = select(PredictionRecord).where(
                PredictionRecord.prediction_id == prediction_id.strip()
            )
            row = session.execute(stmt).scalar_one_or_none()
            return row.to_dict() if row is not None else None

    def exists(self, prediction_id: str) -> bool:
        """Return True if a prediction with the given UUID already exists."""
        with session_scope(self._session_factory, commit=False) as session:
            stmt = select(PredictionRecord.seq).where(
                PredictionRecord.prediction_id == prediction_id
            )
            return session.execute(stmt).first() is not None

    def list_predictions(
        self,
        *,
        model_name: str | None = None,
        experiment_id: str | None = None,
        start_time: datetime | str | None = None,
        end_time: datetime | str | None = None,
        latency_scope: str | None = None,
        confidence_category: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        """List predictions ordered newest-first (``seq DESC``) with optional filters."""
        _validate_pagination(limit, offset)
        stmt = select(PredictionRecord)
        stmt = self._apply_filters(
            stmt,
            model_name=model_name,
            experiment_id=experiment_id,
            start_time=start_time,
            end_time=end_time,
            latency_scope=latency_scope,
            confidence_category=confidence_category,
        )
        stmt = stmt.order_by(PredictionRecord.seq.desc()).limit(limit).offset(offset)
        with session_scope(self._session_factory, commit=False) as session:
            rows = session.execute(stmt).scalars().all()
            return [row.to_dict() for row in rows]

    def count(
        self,
        *,
        model_name: str | None = None,
        experiment_id: str | None = None,
        start_time: datetime | str | None = None,
        end_time: datetime | str | None = None,
        latency_scope: str | None = None,
        confidence_category: str | None = None,
    ) -> int:
        """Count prediction records matching optional filters."""
        stmt = select(func.count(PredictionRecord.seq))
        stmt = self._apply_filters(
            stmt,
            model_name=model_name,
            experiment_id=experiment_id,
            start_time=start_time,
            end_time=end_time,
            latency_scope=latency_scope,
            confidence_category=confidence_category,
        )
        with session_scope(self._session_factory, commit=False) as session:
            return int(session.execute(stmt).scalar_one())

    def sync_sequence(self, schema: str = "titan") -> int | None:
        """Synchronize the ``predictions.seq`` identity sequence with MAX(seq)."""
        with transaction_scope(self._session_factory) as session:
            seq_name = session.execute(
                text("SELECT pg_get_serial_sequence(:tbl, 'seq')"),
                {"tbl": f"{schema}.predictions"},
            ).scalar_one_or_none()
            if not seq_name:
                return None
            max_seq = session.execute(
                select(func.max(PredictionRecord.seq))
            ).scalar_one_or_none()
            if max_seq is None:
                session.execute(
                    text("SELECT setval(CAST(:seq_name AS regclass), 1, false)"),
                    {"seq_name": seq_name},
                )
                return 0
            session.execute(
                text("SELECT setval(CAST(:seq_name AS regclass), :val, true)"),
                {"seq_name": seq_name, "val": int(max_seq)},
            )
            return int(max_seq)
