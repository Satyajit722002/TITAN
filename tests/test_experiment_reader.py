
from __future__ import annotations

import json
import sys
import tempfile
import unittest

from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from src.analytics.experiment_reader import (
    ExperimentReader,
    discover_experiments,
)


class TestExperimentReader(unittest.TestCase):

    def setUp(self):

        self.temp_directory = tempfile.TemporaryDirectory()

        self.root = Path(self.temp_directory.name)

        self.experiment_dir = (
            self.root / "test_experiment"
        )

        self.experiment_dir.mkdir()

        self.config = {
            "model_name": "convnext_tiny",
            "epochs": 30,
            "num_classes": 100,
            "precision": "fp32",
            "batch_size": 32,
            "warmup_epochs": 5,
        }

        self.metadata = {
            "status": "interrupted",
            "model_name": "convnext_tiny",
            "completed_epochs": 3,
        }

        self.metrics = pd.DataFrame({
            "epoch": [1, 2, 3],
            "train_loss": [4.5, 4.1, 3.8],
            "val_loss": [4.4, 4.0, 3.7],
            "train_top1_accuracy": [5.0, 12.0, 20.0],
            "val_top1_accuracy": [6.0, 14.0, 22.0],
            "train_top5_accuracy": [20.0, 35.0, 45.0],
            "val_top5_accuracy": [22.0, 37.0, 47.0],
            "train_samples": [45000, 45000, 45000],
            "val_samples": [5000, 5000, 5000],
            "train_seconds": [500.0, 490.0, 480.0],
            "val_seconds": [30.0, 29.0, 28.0],
            "train_images_per_second": [
                90.0, 91.8367, 93.75
            ],
            "train_peak_vram_mib": [
                1500.0, 1520.0, 1510.0
            ],
        })

        self.write_json(
            "config.json",
            self.config,
        )

        self.write_json(
            "metadata.json",
            self.metadata,
        )

        self.write_metrics(self.metrics)

        self.reader = ExperimentReader(
            self.experiment_dir
        )

    def tearDown(self):

        self.temp_directory.cleanup()

    def write_json(self, filename, payload):

        path = self.experiment_dir / filename

        path.write_text(
            json.dumps(payload),
            encoding="utf-8",
        )

    def write_metrics(self, metrics):

        metrics.to_csv(
            self.experiment_dir / "metrics.csv",
            index=False,
        )

    def test_load_config(self):

        config = self.reader.load_config()

        self.assertEqual(
            config["model_name"],
            "convnext_tiny",
        )

        self.assertEqual(config["epochs"], 30)

    def test_load_metadata(self):

        metadata = self.reader.load_metadata()

        self.assertEqual(
            metadata["status"],
            "interrupted",
        )

    def test_load_valid_metrics(self):

        metrics = self.reader.load_metrics()

        self.assertEqual(len(metrics), 3)

        self.assertEqual(
            metrics["epoch"].tolist(),
            [1, 2, 3],
        )

    def test_unsorted_epochs(self):

        shuffled = self.metrics.iloc[
            [2, 0, 1]
        ]

        self.write_metrics(shuffled)

        metrics = self.reader.load_metrics()

        self.assertEqual(
            metrics["epoch"].tolist(),
            [1, 2, 3],
        )

    def test_missing_metrics_file(self):

        (
            self.experiment_dir / "metrics.csv"
        ).unlink()

        with self.assertRaises(FileNotFoundError):

            self.reader.load_metrics()

    def test_empty_metrics_file(self):

        self.write_metrics(
            self.metrics.iloc[:0]
        )

        with self.assertRaises(ValueError):

            self.reader.load_metrics()

    def test_missing_required_column(self):

        invalid = self.metrics.drop(
            columns=["train_loss"]
        )

        self.write_metrics(invalid)

        with self.assertRaises(ValueError):

            self.reader.load_metrics()

    def test_duplicate_epochs(self):

        invalid = self.metrics.copy()

        invalid["epoch"] = [1, 2, 2]

        self.write_metrics(invalid)

        with self.assertRaises(ValueError):

            self.reader.load_metrics()

    def test_non_contiguous_epochs(self):

        invalid = self.metrics.copy()

        invalid["epoch"] = [1, 2, 4]

        self.write_metrics(invalid)

        with self.assertRaises(ValueError):

            self.reader.load_metrics()

    def test_fractional_epoch(self):

        invalid = self.metrics.copy()

        invalid["epoch"] = [1, 2, 3.5]

        self.write_metrics(invalid)

        with self.assertRaises(ValueError):

            self.reader.load_metrics()

    def test_negative_loss(self):

        invalid = self.metrics.copy()

        invalid.loc[0, "train_loss"] = -1.0

        self.write_metrics(invalid)

        with self.assertRaises(ValueError):

            self.reader.load_metrics()

    def test_accuracy_above_100(self):

        invalid = self.metrics.copy()

        invalid.loc[
            0,
            "val_top1_accuracy",
        ] = 120.0

        self.write_metrics(invalid)

        with self.assertRaises(ValueError):

            self.reader.load_metrics()

    def test_negative_accuracy(self):

        invalid = self.metrics.copy()

        invalid.loc[
            0,
            "train_top1_accuracy",
        ] = -5.0

        self.write_metrics(invalid)

        with self.assertRaises(ValueError):

            self.reader.load_metrics()

    def test_nan_values(self):

        invalid = self.metrics.copy()

        invalid.loc[0, "val_loss"] = np.nan

        self.write_metrics(invalid)

        with self.assertRaises(ValueError):

            self.reader.load_metrics()

    def test_infinite_values(self):

        invalid = self.metrics.copy()

        invalid.loc[0, "val_loss"] = np.inf

        self.write_metrics(invalid)

        with self.assertRaises(ValueError):

            self.reader.load_metrics()

    def test_missing_optional_metadata(self):

        (
            self.experiment_dir / "metadata.json"
        ).unlink()

        metadata = self.reader.load_metadata()

        self.assertEqual(metadata, {})

    def test_missing_gpu_telemetry(self):

        telemetry = (
            self.reader.load_gpu_telemetry()
        )

        self.assertTrue(telemetry.empty)

    def test_multiple_gpu_telemetry_sessions(self):

        telemetry_dir = (
            self.experiment_dir / "telemetry"
        )

        telemetry_dir.mkdir()

        for session in (1, 2):

            frame = pd.DataFrame({
                "elapsed_seconds": [0.0, 1.0, 2.0],
                "temperature_c": [45.0, 50.0, 55.0],
                "free_vram_mib": [
                    2000.0, 1800.0, 1600.0
                ],
                "gpu_utilization_pct": [
                    60.0, 80.0, 90.0
                ],
                "power_w": [15.0, 20.0, 22.0],
            })

            frame.to_csv(
                telemetry_dir
                / f"gpu_session_{session}.csv",
                index=False,
            )

        telemetry = (
            self.reader.load_gpu_telemetry()
        )

        self.assertEqual(len(telemetry), 6)

        self.assertEqual(
            telemetry["source_file"].nunique(),
            2,
        )

    def test_invalid_telemetry_schema(self):

        telemetry_dir = (
            self.experiment_dir / "telemetry"
        )

        telemetry_dir.mkdir()

        pd.DataFrame({
            "unrelated_column": [1, 2, 3]
        }).to_csv(
            telemetry_dir / "gpu_invalid.csv",
            index=False,
        )

        telemetry = (
            self.reader.load_gpu_telemetry()
        )

        self.assertTrue(telemetry.empty)

    def test_experiment_overview(self):

        overview = self.reader.build_overview()

        self.assertEqual(
            overview["completed_epochs"],
            3,
        )

        self.assertEqual(
            overview["planned_epochs"],
            30,
        )

        self.assertEqual(
            overview["best_epoch"],
            3,
        )

        self.assertAlmostEqual(
            overview["best_validation_accuracy"],
            22.0,
        )

        self.assertAlmostEqual(
            overview["completion_percentage"],
            10.0,
        )

        self.assertAlmostEqual(
            overview["generalization_gap"],
            -2.0,
        )

    def test_experiment_discovery(self):

        experiments = discover_experiments(
            self.root
        )

        self.assertIn(
            self.experiment_dir,
            experiments,
        )

    def test_discovery_ignores_empty_experiments(self):

        empty_experiment = (
            self.root / "empty_experiment"
        )

        empty_experiment.mkdir()

        (
            empty_experiment / "config.json"
        ).write_text(
            "{}",
            encoding="utf-8",
        )

        (
            empty_experiment / "metrics.csv"
        ).touch()

        experiments = discover_experiments(
            self.root
        )

        self.assertNotIn(
            empty_experiment,
            experiments,
        )

    def test_discovery_missing_root(self):

        experiments = discover_experiments(
            self.root / "nonexistent"
        )

        self.assertEqual(experiments, [])


if __name__ == "__main__":

    unittest.main(verbosity=2)
