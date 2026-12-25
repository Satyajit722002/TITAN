"""SQLAlchemy ORM model for TITAN Explainable AI (XAI) metadata."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    DateTime,
    Double,
    ForeignKey,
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


class ExplanationRecord(Base):
    """Persisted XAI explanation metadata in ``titan.explanations``.

    Heatmap images, overlays, and raw numpy arrays stay on the filesystem;
    only metadata, quality metrics, and relative/path references are stored.
    """

    __tablename__ = "explanations"
    __table_args__ = (
        CheckConstraint("target_class >= 0", name="target_class_nonneg"),
        CheckConstraint(
            "predicted_class_index >= 0",
            name="predicted_class_index_nonneg",
        ),
        CheckConstraint("confidence >= 0.0 AND confidence <= 1.0", name="confidence_range"),
        CheckConstraint("latency_ms >= 0.0", name="latency_ms_nonneg"),
        CheckConstraint(
            "peak_vram_mib IS NULL OR peak_vram_mib >= 0.0",
            name="peak_vram_nonneg",
        ),
        CheckConstraint(
            "method IN ('gradcam', 'gradcam_plus_plus', 'saliency', 'integrated_gradients', 'occlusion')",
            name="method_valid",
        ),
        Index("ix_explanations_model_name_seq", "model_name", "seq"),
        Index("ix_explanations_experiment_id_seq", "experiment_id", "seq"),
        Index("ix_explanations_method", "method"),
        Index("ix_explanations_prediction_id", "prediction_id"),
        Index("ix_explanations_created_at", "created_at"),
    )

    seq: Mapped[int] = mapped_column(
        BigInteger,
        Identity(always=False),
        primary_key=True,
    )
    explanation_id: Mapped[str] = mapped_column(
        UUID(as_uuid=False),
        unique=True,
        nullable=False,
    )
    prediction_id: Mapped[str | None] = mapped_column(
        UUID(as_uuid=False),
        ForeignKey("predictions.prediction_id", ondelete="SET NULL"),
        nullable=True,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
    )
    model_name: Mapped[str] = mapped_column(String(64), nullable=False)
    experiment_id: Mapped[str] = mapped_column(String(128), nullable=False)
    device: Mapped[str] = mapped_column(String(32), nullable=False)
    method: Mapped[str] = mapped_column(String(32), nullable=False)
    target_class: Mapped[int] = mapped_column(Integer, nullable=False)
    target_class_name: Mapped[str] = mapped_column(String(128), nullable=False)
    predicted_class_index: Mapped[int] = mapped_column(Integer, nullable=False)
    predicted_class_name: Mapped[str] = mapped_column(String(128), nullable=False)
    confidence: Mapped[float] = mapped_column(Double, nullable=False)
    target_layer: Mapped[str | None] = mapped_column(String(128), nullable=True)
    latency_ms: Mapped[float] = mapped_column(Double, nullable=False)
    peak_vram_mib: Mapped[float | None] = mapped_column(Double, nullable=True)

    checkpoint_metadata: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    method_parameters: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    quality_metrics: Mapped[dict[str, Any] | None] = mapped_column(JSONB, nullable=True)
    artifacts: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)

    @classmethod
    def from_record(cls, record: dict[str, Any]) -> "ExplanationRecord":
        return cls(
            explanation_id=str(record["explanation_id"]),
            prediction_id=str(record["prediction_id"]) if record.get("prediction_id") else None,
            created_at=_parse_created_at(record["created_at"]),
            model_name=str(record["model_name"]),
            experiment_id=str(record["experiment_id"]),
            device=str(record["device"]),
            method=str(record["method"]),
            target_class=int(record["target_class"]),
            target_class_name=str(record["target_class_name"]),
            predicted_class_index=int(record["predicted_class_index"]),
            predicted_class_name=str(record["predicted_class_name"]),
            confidence=float(record["confidence"]),
            target_layer=str(record["target_layer"]) if record.get("target_layer") is not None else None,
            latency_ms=float(record["latency_ms"]),
            peak_vram_mib=float(record["peak_vram_mib"]) if record.get("peak_vram_mib") is not None else None,
            checkpoint_metadata=dict(record.get("checkpoint_metadata", {})),
            method_parameters=dict(record.get("method_parameters", {})),
            quality_metrics=dict(record["quality_metrics"]) if record.get("quality_metrics") is not None else None,
            artifacts=dict(record.get("artifacts", {})),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "explanation_id": str(self.explanation_id),
            "prediction_id": str(self.prediction_id) if self.prediction_id is not None else None,
            "created_at": _format_iso_utc(self.created_at),
            "model_name": self.model_name,
            "experiment_id": self.experiment_id,
            "device": self.device,
            "method": self.method,
            "target_class": self.target_class,
            "target_class_name": self.target_class_name,
            "predicted_class_index": self.predicted_class_index,
            "predicted_class_name": self.predicted_class_name,
            "confidence": float(self.confidence),
            "target_layer": self.target_layer,
            "latency_ms": float(self.latency_ms),
            "peak_vram_mib": float(self.peak_vram_mib) if self.peak_vram_mib is not None else None,
            "checkpoint_metadata": self.checkpoint_metadata,
            "method_parameters": self.method_parameters,
            "quality_metrics": self.quality_metrics,
            "artifacts": self.artifacts,
        }
