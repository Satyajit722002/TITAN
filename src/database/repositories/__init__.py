"""Repository interfaces for TITAN PostgreSQL persistence."""
from src.database.repositories.explanation_repository import ExplanationRepository
from src.database.repositories.prediction_repository import PredictionRepository

__all__ = ["PredictionRepository", "ExplanationRepository"]
