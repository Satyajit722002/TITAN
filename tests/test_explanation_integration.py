"""Integration tests for PostgreSQL explanation persistence & FK/RBAC (isolated DB)."""
from __future__ import annotations

import unittest
from datetime import datetime, timezone
from uuid import uuid4

from sqlalchemy import text
from sqlalchemy.exc import ProgrammingError

from configs.inference_config import InferenceConfig
from src.database.repositories.explanation_repository import ExplanationRepository
from src.database.repositories.prediction_repository import PredictionRepository
from src.database.session import create_session_factory
from src.inference.prediction_analysis import GROUPS, MEMBERSHIP, PredictionAnalyzer
from src.inference.prediction_history import PredictionHistory
from tests._pg_test_helper import IsolatedTestDatabase


class ExplanationPersistenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.iso = IsolatedTestDatabase("titan_test_xai").setup()
        cls.factory = create_session_factory(cls.iso.app_engine)
        cls.pred_repo = PredictionRepository(cls.factory)
        cls.exp_repo = ExplanationRepository(cls.factory)
        cls.history = PredictionHistory(repository=cls.pred_repo)

    @classmethod
    def tearDownClass(cls):
        cls.iso.teardown()

    def test_explanation_fk_and_queries(self):
        cfg = InferenceConfig("convnext_tiny", "convnext_tiny_xai")
        analyzer = PredictionAnalyzer(cfg, sorted(MEMBERSHIP), sorted(GROUPS))
        pred = self.history.save(
            cfg,
            analyzer,
            dict(
                model_name=cfg.model_name,
                experiment_id=cfg.experiment_id,
                predicted_class_index=0,
                confidence=1.0,
                probabilities=[1.0] + [0.0] * 99,
                forward_latency_ms=2.0,
                checkpoint_metadata={"epoch": 65},
                image={"format": "PNG"},
            ),
        )
        exp_rec = {
            "explanation_id": str(uuid4()),
            "prediction_id": pred["prediction_id"],
            "created_at": datetime.now(timezone.utc).isoformat(),
            "model_name": "convnext_tiny",
            "experiment_id": "convnext_tiny_xai",
            "device": "cpu",
            "method": "gradcam",
            "target_class": 0,
            "target_class_name": "apple",
            "predicted_class_index": 0,
            "predicted_class_name": "apple",
            "confidence": 1.0,
            "target_layer": "backbone.stages.3.blocks.2",
            "latency_ms": 42.5,
            "peak_vram_mib": None,
            "checkpoint_metadata": {"epoch": 65},
            "method_parameters": {"normalization": "minmax"},
            "quality_metrics": {"deletion_auc": 0.2, "insertion_auc": 0.75},
            "artifacts": {"heatmap_png": "outputs/explainability/test/heatmap.png"},
        }
        saved = self.exp_repo.create(exp_rec)
        self.assertEqual(saved["prediction_id"], pred["prediction_id"])
        self.assertEqual(self.exp_repo.get_by_id(saved["explanation_id"])["method"], "gradcam")
        self.assertEqual(self.exp_repo.count(method="gradcam"), 1)
        self.assertEqual(self.exp_repo.list_explanations(prediction_id=pred["prediction_id"])[0]["explanation_id"], saved["explanation_id"])

    def test_titan_app_cannot_delete_or_alter_explanations(self):
        with self.iso.app_engine.connect() as conn:
            with self.assertRaises(ProgrammingError):
                conn.execute(text("DELETE FROM titan.explanations"))
                conn.commit()
            conn.rollback()
            with self.assertRaises(ProgrammingError):
                conn.execute(text("ALTER TABLE titan.explanations ADD COLUMN extra int"))
                conn.commit()
            conn.rollback()


if __name__ == "__main__":
    unittest.main()
