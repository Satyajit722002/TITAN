"""SQLAlchemy ORM model for TITAN inference prediction history."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    DateTime,
    Double,
    Identity,
    Index,
    Integer,
    String,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column

from src.database.base import Base


def _format_iso_utc(value: datetime) -> str:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc).isoformat()
    return value.astimezone(timezone.utc).isoformat()


def _parse_created_at(raw: datetime | str) -> datetime:
    if isinstance(raw, datetime):
        return raw if raw.tzinfo is not None else raw.replace(tzinfo=timezone.utc)
    if isinstance(raw, str):
        parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=timezone.utc)
    raise ValueError("Invalid created_at timestamp.")


class PredictionRecord(Base):
    """Persisted CIFAR-100 (or future model) prediction record in ``titan.predictions``.

    Large binaries (checkpoints, raw datasets, image bytes) are intentionally
    excluded and kept on the filesystem.
    """

    __tablename__ = "predictions"
    __table_args__ = (
        CheckConstraint("schema_version >= 1", name="schema_version_positive"),
        CheckConstraint("predicted_class_index >= 0", name="predicted_class_index_nonneg"),
        CheckConstraint("confidence >= 0.0 AND confidence <= 1.0", name="confidence_range"),
        CheckConstraint(
            "prediction_margin >= 0.0 AND prediction_margin <= 1.0",
            name="prediction_margin_range",
        ),
        CheckConstraint("entropy >= 0.0", name="entropy_nonneg"),
        CheckConstraint(
            "normalized_entropy >= 0.0 AND normalized_entropy <= 1.0",
            name="normalized_entropy_range",
        ),
        CheckConstraint(
            "confidence_category IN ('low', 'moderate', 'high')",
            name="confidence_category_valid",
        ),
        CheckConstraint("forward_latency_ms >= 0.0", name="forward_latency_nonneg"),
        CheckConstraint(
            "latency_scope IN ('image', 'batch')",
            name="latency_scope_valid",
        ),
        CheckConstraint(
            "sample_index IS NULL OR sample_index >= 0",
            name="sample_index_nonneg",
        ),
        CheckConstraint(
            "batch_index IS NULL OR batch_index >= 0",
            name="batch_index_nonneg",
        ),
        CheckConstraint(
            "batch_samples IS NULL OR batch_samples >= 1",
            name="batch_samples_positive",
        ),
        Index("ix_predictions_model_name_seq", "model_name", "seq"),
        Index("ix_predictions_experiment_id_seq", "experiment_id", "seq"),
        Index("ix_predictions_created_at", "created_at"),
        Index("ix_predictions_model_created_at", "model_name", "created_at"),
    )

    seq: Mapped[int] = mapped_column(
        BigInteger,
        Identity(always=False),
        primary_key=True,
    )
    prediction_id: Mapped[str] = mapped_column(
        UUID(as_uuid=False),
        unique=True,
        nullable=False,
    )
    schema_version: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        server_default="1",
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
    )
    model_name: Mapped[str] = mapped_column(String(64), nullable=False)
    experiment_id: Mapped[str] = mapped_column(String(128), nullable=False)
    device: Mapped[str] = mapped_column(String(32), nullable=False)
    precision: Mapped[str] = mapped_column(String(16), nullable=False)
    checkpoint: Mapped[str] = mapped_column(String(32), nullable=False)

    predicted_class_index: Mapped[int] = mapped_column(Integer, nullable=False)
    predicted_class_name: Mapped[str] = mapped_column(String(128), nullable=False)
    superclass: Mapped[str] = mapped_column(String(128), nullable=False)

    confidence: Mapped[float] = mapped_column(Double, nullable=False)
    prediction_margin: Mapped[float] = mapped_column(Double, nullable=False)
    entropy: Mapped[float] = mapped_column(Double, nullable=False)
    normalized_entropy: Mapped[float] = mapped_column(Double, nullable=False)
    confidence_category: Mapped[str] = mapped_column(String(32), nullable=False)

    forward_latency_ms: Mapped[float] = mapped_column(Double, nullable=False)
    latency_scope: Mapped[str] = mapped_column(String(16), nullable=False)

    sample_index: Mapped[int | None] = mapped_column(Integer, nullable=True)
    batch_index: Mapped[int | None] = mapped_column(Integer, nullable=True)
    batch_samples: Mapped[int | None] = mapped_column(Integer, nullable=True)

    top_k: Mapped[list[dict[str, Any]]] = mapped_column(JSONB, nullable=False)
    probabilities: Mapped[list[float]] = mapped_column(JSONB, nullable=False)
    image_metadata: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    checkpoint_metadata: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)

    @classmethod
    def from_record(
        cls,
        record: dict[str, Any],
        *,
        seq: int | None = None,
    ) -> "PredictionRecord":
        """Build an ORM instance from a PredictionHistory record dict."""
        kwargs: dict[str, Any] = {
            "prediction_id": str(record["prediction_id"]),
            "schema_version": int(record.get("schema_version", 1)),
            "created_at": _parse_created_at(record["created_at"]),
            "model_name": str(record["model_name"]),
            "experiment_id": str(record["experiment_id"]),
            "device": str(record["device"]),
            "precision": str(record["precision"]),
            "checkpoint": str(record["checkpoint"]),
            "predicted_class_index": int(record["predicted_class_index"]),
            "predicted_class_name": str(record["predicted_class_name"]),
            "superclass": str(record["superclass"]),
            "confidence": float(record["confidence"]),
            "prediction_margin": float(record["prediction_margin"]),
            "entropy": float(record["entropy"]),
            "normalized_entropy": float(record["normalized_entropy"]),
            "confidence_category": str(record["confidence_category"]),
            "forward_latency_ms": float(record["forward_latency_ms"]),
            "latency_scope": str(record["latency_scope"]),
            "sample_index": (
                int(record["sample_index"]) if record.get("sample_index") is not None else None
            ),
            "batch_index": (
                int(record["batch_index"]) if record.get("batch_index") is not None else None
            ),
            "batch_samples": (
                int(record["batch_samples"]) if record.get("batch_samples") is not None else None
            ),
            "top_k": list(record["top_k"]),
            "probabilities": list(record["probabilities"]),
            "image_metadata": dict(record.get("image", {})),
            "checkpoint_metadata": dict(record["checkpoint_metadata"]),
        }
        if seq is not None:
            kwargs["seq"] = int(seq)
        return cls(**kwargs)

    def to_dict(self) -> dict[str, Any]:
        """Serialize back to the exact PredictionHistory contract dictionary."""
        payload: dict[str, Any] = {
            "model_name": self.model_name,
            "experiment_id": self.experiment_id,
            "predicted_class_index": self.predicted_class_index,
            "predicted_class_name": self.predicted_class_name,
            "superclass": self.superclass,
            "confidence": float(self.confidence),
            "top_k": self.top_k,
            "prediction_margin": float(self.prediction_margin),
            "entropy": float(self.entropy),
            "normalized_entropy": float(self.normalized_entropy),
            "confidence_category": self.confidence_category,
            "probabilities": self.probabilities,
            "schema_version": self.schema_version,
            "prediction_id": str(self.prediction_id),
            "created_at": _format_iso_utc(self.created_at),
            "device": self.device,
            "precision": self.precision,
            "checkpoint": self.checkpoint,
            "checkpoint_metadata": self.checkpoint_metadata,
            "image": self.image_metadata,
            "forward_latency_ms": float(self.forward_latency_ms),
            "latency_scope": self.latency_scope,
        }
        if self.sample_index is not None:
            payload["sample_index"] = self.sample_index
        if self.batch_index is not None:
            payload["batch_index"] = self.batch_index
        if self.batch_samples is not None:
            payload["batch_samples"] = self.batch_samples
        return payload
