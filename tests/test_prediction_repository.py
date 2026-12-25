"""Repository and PredictionHistory PostgreSQL tests on an isolated test database."""
from __future__ import annotations

import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

from configs.inference_config import InferenceConfig
from src.database.exceptions import DatabaseIntegrityError
from src.database.repositories.prediction_repository import PredictionRepository
from src.database.session import create_session_factory
from src.inference.prediction_analysis import GROUPS, MEMBERSHIP, PredictionAnalyzer
from src.inference.prediction_history import PredictionHistory
from tests._pg_test_helper import IsolatedTestDatabase


class PredictionRepositoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.iso = IsolatedTestDatabase("titan_test_repo").setup()
        cls.factory = create_session_factory(cls.iso.app_engine)
        cls.repo = PredictionRepository(cls.factory)
        cls.history = PredictionHistory(repository=cls.repo)
        cls.c_conv = InferenceConfig("convnext_tiny", "convnext_tiny_repo")
        cls.c_swin = InferenceConfig("swin_tiny", "swin_tiny_repo")
        cls.a_conv = PredictionAnalyzer(cls.c_conv, sorted(MEMBERSHIP), sorted(GROUPS))
        cls.a_swin = PredictionAnalyzer(cls.c_swin, sorted(MEMBERSHIP), sorted(GROUPS))

    @classmethod
    def tearDownClass(cls):
        cls.iso.teardown()

    def _pred(self, cfg: InferenceConfig, *, conf: float = 0.95, latency: float = 3.2):
        rest = (1.0 - conf) / 99.0
        return dict(
            model_name=cfg.model_name,
            experiment_id=cfg.experiment_id,
            predicted_class_index=0,
            confidence=conf,
            probabilities=[conf] + [rest] * 99,
            forward_latency_ms=latency,
            checkpoint_metadata={"epoch": 65, "best_accuracy": 65.68, "nested": {"ok": True}},
            image={"format": "PNG", "original_width": 64, "original_height": 64, "image_size": 32, "source_path": "secret"},
        )

    def test_create_retrieve_filters_pagination_and_jsonb(self):
        r1 = self.history.save(self.c_conv, self.a_conv, self._pred(self.c_conv, conf=0.95))
        r2 = self.history.save(self.c_swin, self.a_swin, self._pred(self.c_swin, conf=0.40))
        self.assertNotIn("source_path", r1["image"])
        self.assertEqual(self.history.get(r1["prediction_id"]), r1)
        self.assertTrue(self.repo.exists(r2["prediction_id"]))
        self.assertEqual(self.history.get("00000000-0000-0000-0000-000000000000"), None)

        # Filtering by model, experiment, confidence category
        conv_rows = self.history.list_predictions(model_name="convnext_tiny")
        self.assertTrue(all(r["model_name"] == "convnext_tiny" for r in conv_rows))
        exp_rows = self.history.list_predictions(experiment_id="swin_tiny_repo")
        self.assertIn(r2["prediction_id"], [r["prediction_id"] for r in exp_rows])
        low_rows = self.history.list_predictions(confidence_category="low")
        self.assertIn(r2["prediction_id"], [r["prediction_id"] for r in low_rows])

        # Date range filtering (timezone-aware)
        ts = datetime.fromisoformat(r1["created_at"])
        ranged = self.history.list_predictions(
            start_time=ts - timedelta(seconds=5),
            end_time=ts + timedelta(seconds=5),
        )
        self.assertIn(r1["prediction_id"], [r["prediction_id"] for r in ranged])
        empty_range = self.history.list_predictions(start_time=ts + timedelta(hours=2))
        self.assertEqual(empty_range, [])

        # Pagination and count
        self.assertGreaterEqual(self.history.count(), 2)
        page1 = self.history.list_predictions(limit=1, offset=0)
        page2 = self.history.list_predictions(limit=1, offset=1)
        self.assertNotEqual(page1[0]["prediction_id"], page2[0]["prediction_id"])

        # Export JSON/CSV from PostgreSQL-backed history
        with tempfile.TemporaryDirectory() as tmp:
            jpath = Path(tmp) / "pg_export.json"
            cpath = Path(tmp) / "pg_export.csv"
            n_json = self.history.export(jpath, model_name="convnext_tiny")
            n_csv = self.history.export(cpath, model_name="convnext_tiny")
            self.assertEqual(n_json, n_csv)
            self.assertEqual(len(json.loads(jpath.read_text(encoding="utf-8"))), n_json)

    def test_batch_insert_and_duplicate_rejection(self):
        resp = dict(
            predictions=[
                dict(self._pred(self.c_conv), sample_index=0, batch_index=0),
                dict(self._pred(self.c_conv), sample_index=1, batch_index=0),
            ],
            batches=[dict(batch_index=0, samples=2, forward_latency_ms=4.5)],
            samples=2,
            checkpoint_metadata={"epoch": 65},
        )
        saved = self.history.save_batch(self.c_conv, self.a_conv, resp)
        self.assertEqual(len(saved), 2)
        self.assertEqual(saved[0]["latency_scope"], "batch")
        self.assertEqual(saved[1]["forward_latency_ms"], 4.5)

        with self.assertRaises(DatabaseIntegrityError):
            self.repo.create(saved[0])

    def test_no_silent_sqlite_fallback_on_db_failure(self):
        class FailingRepo:
            def create_batch(self, records):
                raise RuntimeError("PostgreSQL unavailable")

        failing = PredictionHistory(repository=FailingRepo())
        with self.assertRaises(RuntimeError):
            failing.save(self.c_conv, self.a_conv, self._pred(self.c_conv))


if __name__ == "__main__":
    unittest.main()
