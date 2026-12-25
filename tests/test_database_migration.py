"""End-to-end SQLite-to-PostgreSQL migration & Alembic round-trip tests (isolated DB)."""
from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from configs.inference_config import InferenceConfig
from scripts.migrate_prediction_history import migrate_prediction_history
from src.database.exceptions import DatabaseMigrationError
from src.database.repositories.prediction_repository import PredictionRepository
from src.database.session import create_session_factory
from src.inference.prediction_analysis import GROUPS, MEMBERSHIP, PredictionAnalyzer
from src.inference.prediction_history import PredictionHistory
from tests._pg_test_helper import IsolatedTestDatabase, PROJECT_ROOT


class DatabaseMigrationTests(unittest.TestCase):
    def setUp(self):
        self.iso = IsolatedTestDatabase("titan_test_mig").setup()
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.sqlite_path = self.root / "source.sqlite3"
        self.backup_dir = self.root / "backups"

        self.cfg = InferenceConfig("convnext_tiny", "convnext_tiny_mig")
        self.analyzer = PredictionAnalyzer(self.cfg, sorted(MEMBERSHIP), sorted(GROUPS))
        self.sqlite_hist = PredictionHistory(self.sqlite_path)
        p = dict(
            model_name=self.cfg.model_name,
            experiment_id=self.cfg.experiment_id,
            predicted_class_index=0,
            confidence=1.0,
            probabilities=[1.0] + [0.0] * 99,
            forward_latency_ms=2.25,
            checkpoint_metadata={"epoch": 65, "best_accuracy": 65.68},
            image={"format": "PNG", "original_width": 32, "original_height": 32, "image_size": 32},
        )
        self.rec1 = self.sqlite_hist.save(self.cfg, self.analyzer, p)
        batch = dict(
            predictions=[
                dict(p, sample_index=0, batch_index=0),
                dict(p, sample_index=1, batch_index=0),
            ],
            batches=[dict(batch_index=0, samples=2, forward_latency_ms=3.75)],
            samples=2,
            checkpoint_metadata={"epoch": 65},
        )
        self.batch_recs = self.sqlite_hist.save_batch(self.cfg, self.analyzer, batch)

    def tearDown(self):
        self.tmp.cleanup()
        self.iso.teardown()

    def test_dry_run_execute_idempotency_conflict_and_sequence_sync(self):
        orig_bytes = self.sqlite_path.read_bytes()

        # 1. Dry run makes zero writes and no backup
        dry = migrate_prediction_history(
            self.sqlite_path,
            self.iso.admin_engine,
            dry_run=True,
            backup_dir=None,
        )
        self.assertEqual(dry["mode"], "dry_run")
        self.assertEqual(dry["source_count"], 3)
        self.assertEqual(dry["would_insert"], 3)
        self.assertEqual(dry["destination_count_before"], 0)

        # 2. Execute migration with backup and full verification
        res = migrate_prediction_history(
            self.sqlite_path,
            self.iso.admin_engine,
            dry_run=False,
            backup_dir=self.backup_dir,
        )
        self.assertEqual(res["inserted"], 3)
        self.assertEqual(res["destination_count_after"], 3)
        self.assertTrue(res["integrity_verified"])
        self.assertEqual(res["sequence_synced_to"], 3)
        self.assertTrue(Path(res["backup_path"]).is_file())
        # Original SQLite DB completely untouched
        self.assertEqual(self.sqlite_path.read_bytes(), orig_bytes)

        # 3. Verify runtime titan_app can read all migrated records & insert new one without seq collision
        app_repo = PredictionRepository(create_session_factory(self.iso.app_engine))
        app_hist = PredictionHistory(repository=app_repo)
        self.assertEqual(app_hist.count(), 3)
        self.assertEqual(app_hist.get(self.rec1["prediction_id"]), self.rec1)
        new_rec = app_hist.save(
            self.cfg,
            self.analyzer,
            dict(
                model_name=self.cfg.model_name,
                experiment_id=self.cfg.experiment_id,
                predicted_class_index=0,
                confidence=1.0,
                probabilities=[1.0] + [0.0] * 99,
                forward_latency_ms=1.5,
                checkpoint_metadata={"epoch": 65},
                image={"format": "PNG"},
            ),
        )
        self.assertEqual(app_hist.count(), 4)
        self.assertIsNotNone(app_hist.get(new_rec["prediction_id"]))

        # 4. Idempotent re-run skips all 3 identical records
        rerun = migrate_prediction_history(
            self.sqlite_path,
            self.iso.admin_engine,
            dry_run=False,
            backup_dir=self.backup_dir,
        )
        self.assertEqual(rerun["inserted"], 0)
        self.assertEqual(rerun["skipped_existing"], 3)
        self.assertEqual(app_hist.count(), 4)

        # 5. Conflict detection aborts without overwriting
        import sqlite3, json
        from contextlib import closing
        conflict_db = self.root / "conflict.sqlite3"
        conflict_db.write_bytes(self.sqlite_path.read_bytes())
        with closing(sqlite3.connect(conflict_db)) as db, db:
            row = db.execute("SELECT seq, payload FROM predictions WHERE seq=1").fetchone()
            payload = json.loads(row[1])
            payload["forward_latency_ms"] = 999.0
            db.execute("UPDATE predictions SET payload=? WHERE seq=1", (json.dumps(payload),))
        with self.assertRaises(DatabaseMigrationError):
            migrate_prediction_history(
                conflict_db,
                self.iso.admin_engine,
                dry_run=False,
                backup_dir=self.backup_dir,
            )
        # PostgreSQL record remains unmodified
        self.assertEqual(app_hist.get(self.rec1["prediction_id"])["forward_latency_ms"], 2.25)

    def test_alembic_downgrade_and_reupgrade_on_isolated_db(self):
        down = subprocess.run(
            [sys.executable, "-m", "alembic", "-x", f"db_name={self.iso.db_name}", "downgrade", "base"],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
        )
        self.assertEqual(down.returncode, 0, msg=down.stderr + down.stdout)

        up = subprocess.run(
            [sys.executable, "-m", "alembic", "-x", f"db_name={self.iso.db_name}", "upgrade", "head"],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
        )
        self.assertEqual(up.returncode, 0, msg=up.stderr + up.stdout)


if __name__ == "__main__":
    unittest.main()
