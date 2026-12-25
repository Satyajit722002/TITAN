"""Transaction and session-lifecycle tests on an isolated PostgreSQL test database."""
from __future__ import annotations

import unittest
from datetime import datetime, timezone
from uuid import uuid4

from sqlalchemy import func, select

from src.database.exceptions import DatabaseIntegrityError
from src.database.models.prediction import PredictionRecord
from src.database.session import create_session_factory, session_scope, transaction_scope
from tests._pg_test_helper import IsolatedTestDatabase


def _make_record(**overrides) -> dict:
    base = {
        "schema_version": 1,
        "prediction_id": str(uuid4()),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model_name": "convnext_tiny",
        "experiment_id": "convnext_tiny_test_tx",
        "device": "cpu",
        "precision": "fp32",
        "checkpoint": "best",
        "predicted_class_index": 0,
        "predicted_class_name": "apple",
        "superclass": "fruit_and_vegetables",
        "confidence": 0.9,
        "prediction_margin": 0.85,
        "entropy": 0.3,
        "normalized_entropy": 0.06,
        "confidence_category": "high",
        "forward_latency_ms": 2.5,
        "latency_scope": "image",
        "top_k": [{"class_index": 0, "class_name": "apple", "superclass": "fruit_and_vegetables", "probability": 0.9}],
        "probabilities": [0.9] + [0.1 / 99] * 99,
        "image": {"format": "PNG", "image_size": 32},
        "checkpoint_metadata": {"epoch": 65},
    }
    base.update(overrides)
    return base


class DatabaseSessionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.iso = IsolatedTestDatabase("titan_test_sess").setup()
        cls.factory = create_session_factory(cls.iso.app_engine)

    @classmethod
    def tearDownClass(cls):
        cls.iso.teardown()

    def _count(self) -> int:
        with session_scope(self.factory, commit=False) as s:
            return int(s.execute(select(func.count(PredictionRecord.seq))).scalar_one())

    def test_explicit_commit_persists(self):
        before = self._count()
        with transaction_scope(self.factory) as s:
            s.add(PredictionRecord.from_record(_make_record()))
        self.assertEqual(self._count(), before + 1)

    def test_rollback_on_exception_and_pool_cleanup(self):
        before = self._count()
        with self.assertRaises(RuntimeError):
            with transaction_scope(self.factory) as s:
                s.add(PredictionRecord.from_record(_make_record()))
                s.flush()
                raise RuntimeError("simulated failure")
        self.assertEqual(self._count(), before)
        self.assertEqual(self.iso.app_engine.pool.checkedout(), 0)

    def test_constraint_violation_raises_integrity_error(self):
        before = self._count()
        with self.assertRaises(DatabaseIntegrityError):
            with transaction_scope(self.factory) as s:
                s.add(PredictionRecord.from_record(_make_record(confidence=1.5)))
        self.assertEqual(self._count(), before)

    def test_batch_transaction_atomicity(self):
        before = self._count()
        dup_id = str(uuid4())
        with self.assertRaises(DatabaseIntegrityError):
            with transaction_scope(self.factory) as s:
                s.add(PredictionRecord.from_record(_make_record(prediction_id=dup_id)))
                s.add(PredictionRecord.from_record(_make_record(prediction_id=dup_id)))
        self.assertEqual(self._count(), before)


if __name__ == "__main__":
    unittest.main()
