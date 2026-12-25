"""SQLAlchemy ORM models for Project TITAN."""
from src.database.models.explanation import ExplanationRecord
from src.database.models.prediction import PredictionRecord

__all__ = ["PredictionRecord", "ExplanationRecord"]
