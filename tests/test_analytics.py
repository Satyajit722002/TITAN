
from __future__ import annotations

import json
import sys
import tempfile
import unittest

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

for path in (
    PROJECT_ROOT,
    PROJECT_ROOT / "src" / "analytics",
):

    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


from src.analytics.learning_curves import (
    LearningCurveVisualizer,
)

from src.analytics.optimization_analysis import (
    OptimizationAnalyzer,
)

from src.analytics.gpu_analysis import (
    GPUAnalyzer,
)

from src.analytics.model_diagnostics import (
    ModelDiagnostics,
    DiagnosticConfig,
)

from src.analytics.classification_analysis import (
    ClassificationAnalyzer,
)

from src.analytics.report_generator import (
    ReportGenerator,
)

from scripts.analyze_experiment import (
    AnalyticsPipeline,
)


class TestAnalytics(unittest.TestCase):

    def setUp(self):

        self.temp_directory = (
            tempfile.TemporaryDirectory()
        )

        self.addCleanup(
            self.temp_directory.cleanup
        )

        self.root = Path(
            self.temp_directory.name
        )

        self.experiment_dir = (
            self.root
            / "experiments"
            / "synthetic_experiment"
        )

        self.output_root = (
            self.root / "analytics"
        )

        self.experiment_dir.mkdir(
            parents=True
        )

        self.config = {
            "model_name": "convnext_tiny",
            "epochs": 30,
            "num_classes": 3,
            "precision": "fp32",
            "batch_size": 32,
            "warmup_epochs": 2,
            "optimizer": "adamw",
            "scheduler": "cosine",
            "learning_rate": 0.0001,
            "gradient_clip_norm": 1.0,
            "thermal_limit_c": 80,
            "min_free_vram_mib": 512,
        }

        self.metadata = {
            "status": "interrupted",
            "model_name": "convnext_tiny",
            "completed_epochs": 10,
        }

        self.class_names = [
            "class_a",
            "class_b",
            "class_c",
        ]

        epochs = np.arange(1, 11)

        self.metrics = pd.DataFrame({

            "epoch": epochs,

            "train_loss":
                np.linspace(2.0, 0.5, 10),

            "val_loss":
                np.linspace(2.1, 0.6, 10),

            "train_top1_accuracy":
                np.linspace(30, 85, 10),

            "val_top1_accuracy":
                np.linspace(25, 80, 10),

            "train_top5_accuracy":
                np.full(10, 100.0),

            "val_top5_accuracy":
                np.full(10, 100.0),

            "train_macro_f1":
                np.linspace(0.3, 0.85, 10),

            "val_macro_f1":
                np.linspace(0.25, 0.8, 10),

            "learning_rate":
                np.linspace(0.0001, 0.00001, 10),

            "mean_gradient_norm":
                np.linspace(2.0, 0.5, 10),

            "successful_updates":
                np.full(10, 10),

            "skipped_updates":
                np.zeros(10, dtype=int),

            "global_step":
                epochs * 10,

            "train_samples":
                np.full(10, 300),

            "val_samples":
                np.full(10, 30),

            "train_seconds":
                np.full(10, 3.0),

            "val_seconds":
                np.full(10, 1.0),

            "train_images_per_second":
                np.full(10, 100.0),

            "val_images_per_second":
                np.full(10, 30.0),

            "train_peak_vram_mib":
                np.full(10, 1500.0),

            "val_peak_vram_mib":
                np.full(10, 800.0),
        })

        self.write_json(
            "config.json",
            self.config,
        )

        self.write_json(
            "metadata.json",
            self.metadata,
        )

        self.write_json(
            "data_manifest.json",
            {
                "class_names": self.class_names
            },
        )

        self.write_metrics()

        self.create_gpu_telemetry()

        self.create_confusion_matrix()

    def write_json(self, filename, payload):

        path = self.experiment_dir / filename

        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        path.write_text(
            json.dumps(payload),
            encoding="utf-8",
        )

    def write_metrics(self):

        self.metrics.to_csv(
            self.experiment_dir / "metrics.csv",
            index=False,
        )

    def create_gpu_telemetry(self):

        telemetry_dir = (
            self.experiment_dir / "telemetry"
        )

        telemetry_dir.mkdir(
            exist_ok=True
        )

        for session in (1, 2):

            frame = pd.DataFrame({

                "elapsed_seconds":
                    [0.0, 1.0, 2.0],

                "temperature_c":
                    [45.0, 50.0, 55.0],

                "gpu_utilization_pct":
                    [60.0, 80.0, 100.0],

                "memory_utilization_pct":
                    [20.0, 30.0, 40.0],

                "total_vram_mib":
                    [4096.0] * 3,

                "used_vram_mib":
                    [1500.0, 1600.0, 1700.0],

                "free_vram_mib":
                    [2596.0, 2496.0, 2396.0],

                "power_w":
                    [10.0, 20.0, 30.0],

                "power_limit_w":
                    [30.0] * 3,

                "graphics_clock_mhz":
                    [1000.0, 1200.0, 1400.0],

                "memory_clock_mhz":
                    [1500.0] * 3,
            })

            frame.to_csv(
                telemetry_dir
                / f"gpu_session_{session}.csv",
                index=False,
            )

    def create_confusion_matrix(self):

        self.matrix = np.array([
            [8, 1, 1],
            [1, 8, 1],
            [1, 1, 8],
        ])

        validation_dir = (
            self.experiment_dir
            / "validation"
        )

        validation_dir.mkdir(
            exist_ok=True
        )

        pd.DataFrame(
            self.matrix,
            index=self.class_names,
            columns=self.class_names,
        ).to_csv(
            validation_dir
            / "confusion_matrix_epoch_0010.csv"
        )

    def analyzer_arguments(self):

        return {
            "experiment_dir":
                self.experiment_dir,

            "output_root":
                self.output_root,

            "dpi": 40,
        }

    # -----------------------------------------
    # Learning curve tests
    # -----------------------------------------

    def test_learning_curve_best_epoch(self):

        analyzer = LearningCurveVisualizer(
            **self.analyzer_arguments()
        )

        self.assertEqual(
            analyzer.best_epoch,
            10,
        )

        self.assertAlmostEqual(
            analyzer.best_accuracy,
            80.0,
        )

    def test_generalization_gap(self):

        analyzer = LearningCurveVisualizer(
            **self.analyzer_arguments()
        )

        gap = (
            analyzer.calculate_generalization_gap()
        )

        np.testing.assert_allclose(
            gap,
            np.full(10, 5.0),
        )

    # -----------------------------------------
    # Optimization tests
    # -----------------------------------------

    def test_optimizer_update_efficiency(self):

        analyzer = OptimizationAnalyzer(
            **self.analyzer_arguments()
        )

        efficiency = (
            analyzer.calculate_update_efficiency()
        )

        np.testing.assert_allclose(
            efficiency,
            np.full(10, 100.0),
        )

    def test_optimizer_skipped_updates(self):

        self.metrics["skipped_updates"] = 2

        self.write_metrics()

        analyzer = OptimizationAnalyzer(
            **self.analyzer_arguments()
        )

        efficiency = (
            analyzer.calculate_update_efficiency()
        )

        np.testing.assert_allclose(
            efficiency,
            np.full(10, 10 / 12 * 100),
        )

    def test_invalid_global_step(self):

        self.metrics.loc[
            9,
            "global_step",
        ] = 999

        self.write_metrics()

        with self.assertRaises(ValueError):

            OptimizationAnalyzer(
                **self.analyzer_arguments()
            )

    # -----------------------------------------
    # GPU analytics tests
    # -----------------------------------------

    def test_gpu_temperature_statistics(self):

        analyzer = GPUAnalyzer(
            **self.analyzer_arguments()
        )

        stats = analyzer.statistics(
            "temperature_c"
        )

        self.assertEqual(
            stats["samples"],
            6,
        )

        self.assertAlmostEqual(
            stats["minimum"],
            45.0,
        )

        self.assertAlmostEqual(
            stats["maximum"],
            55.0,
        )

        self.assertAlmostEqual(
            stats["mean"],
            50.0,
        )

    def test_gpu_multiple_sessions(self):

        analyzer = GPUAnalyzer(
            **self.analyzer_arguments()
        )

        self.assertEqual(
            analyzer.telemetry[
                "session_id"
            ].nunique(),
            2,
        )

    def test_gpu_energy_estimation(self):

        analyzer = GPUAnalyzer(
            **self.analyzer_arguments()
        )

        energy = analyzer.estimate_energy()

        # Each session:
        # 15 J + 25 J = 40 J.
        # Two sessions = 80 J.

        self.assertAlmostEqual(
            energy["estimated_energy_joules"],
            80.0,
        )

        self.assertAlmostEqual(
            energy["covered_seconds"],
            4.0,
        )

        self.assertAlmostEqual(
            energy["time_weighted_mean_power_w"],
            20.0,
        )

    def test_gpu_weighted_throughput(self):

        analyzer = GPUAnalyzer(
            **self.analyzer_arguments()
        )

        performance = (
            analyzer.epoch_performance()
        )

        self.assertAlmostEqual(
            performance["training"][
                "weighted_images_per_second"
            ],
            100.0,
        )

        self.assertAlmostEqual(
            performance["validation"][
                "weighted_images_per_second"
            ],
            30.0,
        )

    def test_gpu_thermal_warning(self):

        analyzer = GPUAnalyzer(
            **self.analyzer_arguments()
        )

        analyzer.telemetry.loc[
            0,
            "temperature_c",
        ] = 85.0

        diagnostics = (
            analyzer.build_diagnostics()
        )

        self.assertTrue(
            any(
                item["severity"] == "warning"
                and "temperature" in item["message"]
                for item in diagnostics
            )
        )

    def test_gpu_low_vram_warning(self):

        analyzer = GPUAnalyzer(
            **self.analyzer_arguments()
        )

        analyzer.telemetry.loc[
            0,
            "free_vram_mib",
        ] = 256.0

        diagnostics = (
            analyzer.build_diagnostics()
        )

        self.assertTrue(
            any(
                item["severity"] == "warning"
                and "VRAM" in item["message"]
                for item in diagnostics
            )
        )

    def test_missing_gpu_telemetry(self):

        for path in (
            self.experiment_dir
            / "telemetry"
        ).glob("*.csv"):

            path.unlink()

        analyzer = GPUAnalyzer(
            **self.analyzer_arguments()
        )

        self.assertTrue(
            analyzer.telemetry.empty
        )

        self.assertIsNone(
            analyzer.estimate_energy()
        )

    # -----------------------------------------
    # Model diagnostic tests
    # -----------------------------------------

    def test_healthy_learning_signal(self):

        analyzer = ModelDiagnostics(
            **self.analyzer_arguments()
        )

        trends = analyzer.calculate_trends()

        findings = analyzer.diagnose(
            trends
        )

        categories = {
            item["category"]
            for item in findings
        }

        self.assertIn(
            "healthy_learning_signal",
            categories,
        )

    def test_insufficient_training_evidence(self):

        self.metrics = self.metrics.iloc[
            :3
        ].copy()

        self.write_metrics()

        analyzer = ModelDiagnostics(
            **self.analyzer_arguments()
        )

        findings = analyzer.diagnose(
            analyzer.calculate_trends()
        )

        self.assertFalse(
            analyzer.sufficient_evidence()
        )

        self.assertEqual(
            findings[0]["category"],
            "insufficient_evidence",
        )

    def test_overfitting_detection(self):

        self.metrics[
            "train_top1_accuracy"
        ] = np.linspace(50, 95, 10)

        self.metrics[
            "val_top1_accuracy"
        ] = np.linspace(45, 35, 10)

        self.metrics[
            "val_loss"
        ] = np.linspace(1.0, 2.0, 10)

        self.write_metrics()

        analyzer = ModelDiagnostics(
            **self.analyzer_arguments()
        )

        findings = analyzer.diagnose(
            analyzer.calculate_trends()
        )

        self.assertTrue(
            any(
                item["category"]
                == "potential_overfitting"
                for item in findings
            )
        )

    def test_underfitting_detection(self):

        self.metrics[
            "train_top1_accuracy"
        ] = 20.0

        self.metrics[
            "val_top1_accuracy"
        ] = 19.0

        self.write_metrics()

        settings = DiagnosticConfig(
            training_accuracy_target=80.0
        )

        analyzer = ModelDiagnostics(
            **self.analyzer_arguments(),
            diagnostic_config=settings,
        )

        findings = analyzer.diagnose(
            analyzer.calculate_trends()
        )

        self.assertTrue(
            any(
                item["category"]
                == "potential_underfitting"
                for item in findings
            )
        )

    def test_validation_plateau(self):

        self.metrics[
            "val_top1_accuracy"
        ] = 70.0

        self.metrics[
            "val_loss"
        ] = 0.8

        self.write_metrics()

        analyzer = ModelDiagnostics(
            **self.analyzer_arguments()
        )

        findings = analyzer.diagnose(
            analyzer.calculate_trends()
        )

        self.assertTrue(
            any(
                item["category"]
                == "validation_plateau"
                for item in findings
            )
        )

    # -----------------------------------------
    # Classification tests
    # -----------------------------------------

    def test_confusion_matrix_loading(self):

        analyzer = ClassificationAnalyzer(
            **self.analyzer_arguments()
        )

        np.testing.assert_array_equal(
            analyzer.matrix,
            self.matrix,
        )

        self.assertEqual(
            analyzer.selected_epoch,
            10,
        )

    def test_classification_accuracy(self):

        analyzer = ClassificationAnalyzer(
            **self.analyzer_arguments()
        )

        overall = (
            analyzer.calculate_overall_metrics()
        )

        self.assertEqual(
            overall["total_samples"],
            30,
        )

        self.assertEqual(
            overall["correct_predictions"],
            24,
        )

        self.assertEqual(
            overall["incorrect_predictions"],
            6,
        )

        self.assertAlmostEqual(
            overall["accuracy_pct"],
            80.0,
        )

    def test_classification_macro_f1(self):

        analyzer = ClassificationAnalyzer(
            **self.analyzer_arguments()
        )

        overall = (
            analyzer.calculate_overall_metrics()
        )

        self.assertAlmostEqual(
            overall["macro_f1_score"],
            0.8,
        )

        self.assertAlmostEqual(
            overall["micro_f1_score"],
            0.8,
        )

    def test_normalized_confusion_matrix(self):

        analyzer = ClassificationAnalyzer(
            **self.analyzer_arguments()
        )

        np.testing.assert_allclose(
            analyzer.normalized_matrix.sum(
                axis=1
            ),
            np.ones(3),
        )

    def test_misclassification_count(self):

        analyzer = ClassificationAnalyzer(
            **self.analyzer_arguments()
        )

        errors = (
            analyzer.calculate_misclassifications()
        )

        self.assertEqual(
            int(errors["count"].sum()),
            6,
        )

    def test_confusion_matrix_accuracy_mismatch(self):

        self.metrics.loc[
            9,
            "val_top1_accuracy",
        ] = 95.0

        self.write_metrics()

        with self.assertRaises(
            FileNotFoundError
        ):

            ClassificationAnalyzer(
                **self.analyzer_arguments()
            )

    # -----------------------------------------
    # Report generator tests
    # -----------------------------------------

    def test_report_generation(self):

        generator = ReportGenerator(
            experiment_id="synthetic_experiment",
            output_root=self.output_root,
        )

        result = generator.generate(
            experiment_overview={
                "model_name": "convnext_tiny",
                "status": "interrupted",
                "completed_epochs": 10,
                "planned_epochs": 30,
            },

            module_results={
                "learning_curves": {
                    "status": "completed",
                    "duration_seconds": 0.5,
                    "summary": {},
                },
            },

            duration_seconds=0.5,
        )

        self.assertTrue(
            Path(result["html_path"]).is_file()
        )

        self.assertTrue(
            Path(result["json_path"]).is_file()
        )

        self.assertEqual(
            result["report"]["analytics_status"],
            "completed",
        )

    def test_partial_report_status(self):

        generator = ReportGenerator(
            experiment_id="synthetic_experiment",
            output_root=self.output_root,
        )

        result = generator.generate(
            experiment_overview={
                "model_name": "convnext_tiny",
            },

            module_results={

                "learning_curves": {
                    "status": "completed",
                    "duration_seconds": 0.1,
                    "summary": {},
                },

                "classification": {
                    "status": "failed",
                    "duration_seconds": 0.1,
                    "error": "Synthetic error",
                },
            },

            duration_seconds=0.2,
        )

        self.assertEqual(
            result["report"]["analytics_status"],
            "partial",
        )

        self.assertEqual(
            result["report"]["failed_modules"],
            1,
        )

    def test_html_escaping(self):

        generator = ReportGenerator(
            experiment_id="synthetic_experiment",
            output_root=self.output_root,
        )

        escaped = generator.escape(
            "<script>alert(1)</script>"
        )

        self.assertNotIn(
            "<script>",
            escaped,
        )

        self.assertIn(
            "&lt;script&gt;",
            escaped,
        )

    # -----------------------------------------
    # End-to-end integration tests
    # -----------------------------------------

    def test_complete_analytics_pipeline(self):

        pipeline = AnalyticsPipeline(
            **self.analyzer_arguments()
        )

        try:

            result = pipeline.run()

            report = result["report"]

            self.assertEqual(
                report["analytics_status"],
                "completed",
                msg=str(report["modules"]),
            )

            self.assertEqual(
                report["completed_modules"],
                5,
            )

            self.assertEqual(
                report["failed_modules"],
                0,
            )

            self.assertEqual(
                report["skipped_modules"],
                0,
            )

            self.assertTrue(
                Path(
                    result["html_path"]
                ).is_file()
            )

            self.assertTrue(
                Path(
                    result["json_path"]
                ).is_file()
            )

            self.assertTrue(
                (
                    pipeline.output_dir
                    / "analytics.log"
                ).is_file()
            )

            dashboards = list(
                self.output_root.rglob(
                    "*_dashboard.png"
                )
            )

            self.assertEqual(
                len(dashboards),
                5,
            )

            for dashboard in dashboards:

                self.assertGreater(
                    dashboard.stat().st_size,
                    0,
                )

        finally:

            pipeline.close()

    def test_pipeline_fail_fast(self):

        pipeline = AnalyticsPipeline(
            **self.analyzer_arguments(),
            fail_fast=True,
        )

        try:

            with patch.object(
                pipeline,
                "execute_module",
                return_value={
                    "status": "failed",
                    "duration_seconds": 0.0,
                    "error": "Synthetic failure",
                },
            ) as mocked:

                result = pipeline.run()

            self.assertEqual(
                mocked.call_count,
                1,
            )

            self.assertEqual(
                result["report"]["failed_modules"],
                1,
            )

            self.assertEqual(
                result["report"]["skipped_modules"],
                4,
            )

            self.assertEqual(
                result["report"]["analytics_status"],
                "failed",
            )

        finally:

            pipeline.close()


if __name__ == "__main__":

    unittest.main(verbosity=2)
