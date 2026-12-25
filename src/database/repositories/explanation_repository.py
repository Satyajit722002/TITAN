"""Repository layer for ``titan.explanations`` metadata persistence."""
from __future__ import annotations

from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session, sessionmaker

from src.database.models.explanation import ExplanationRecord
from src.database.session import session_scope, transaction_scope


class ExplanationRepository:
    """Data-access repository for XAI explanation records."""

    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self._session_factory = session_factory

    def _apply_filters(
        self,
        stmt: Any,
        *,
        model_name: str | None = None,
        experiment_id: str | None = None,
        method: str | None = None,
        prediction_id: str | None = None,
    ) -> Any:
        if model_name is not None:
            stmt = stmt.where(ExplanationRecord.model_name == model_name)
        if experiment_id is not None:
            stmt = stmt.where(ExplanationRecord.experiment_id == experiment_id)
        if method is not None:
            stmt = stmt.where(ExplanationRecord.method == method)
        if prediction_id is not None:
            stmt = stmt.where(ExplanationRecord.prediction_id == prediction_id)
        return stmt

    def create(self, record: dict[str, Any]) -> dict[str, Any]:
        with transaction_scope(self._session_factory) as session:
            row = ExplanationRecord.from_record(record)
            session.add(row)
            session.flush()
            return row.to_dict()

    def get_by_id(self, explanation_id: str) -> dict[str, Any] | None:
        if not isinstance(explanation_id, str) or not explanation_id.strip():
            return None
        with session_scope(self._session_factory, commit=False) as session:
            stmt = select(ExplanationRecord).where(
                ExplanationRecord.explanation_id == explanation_id.strip()
            )
            row = session.execute(stmt).scalar_one_or_none()
            return row.to_dict() if row is not None else None

    def list_explanations(
        self,
        *,
        model_name: str | None = None,
        experiment_id: str | None = None,
        method: str | None = None,
        prediction_id: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        if type(limit) is not int or not (1 <= limit <= 1000) or type(offset) is not int or offset < 0:
            raise ValueError("Invalid pagination")
        stmt = select(ExplanationRecord)
        stmt = self._apply_filters(
            stmt,
            model_name=model_name,
            experiment_id=experiment_id,
            method=method,
            prediction_id=prediction_id,
        )
        stmt = stmt.order_by(ExplanationRecord.seq.desc()).limit(limit).offset(offset)
        with session_scope(self._session_factory, commit=False) as session:
            rows = session.execute(stmt).scalars().all()
            return [row.to_dict() for row in rows]

    def count(
        self,
        *,
        model_name: str | None = None,
        experiment_id: str | None = None,
        method: str | None = None,
        prediction_id: str | None = None,
    ) -> int:
        stmt = select(func.count(ExplanationRecord.seq))
        stmt = self._apply_filters(
            stmt,
            model_name=model_name,
            experiment_id=experiment_id,
            method=method,
            prediction_id=prediction_id,
        )
        with session_scope(self._session_factory, commit=False) as session:
            return int(session.execute(stmt).scalar_one())
