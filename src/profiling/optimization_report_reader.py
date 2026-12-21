
from __future__ import annotations

import json
import math
import sys

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

PROFILING_ROOT = (
    PROJECT_ROOT / "outputs" / "profiling"
)

OUTPUT_ROOT = (
    PROFILING_ROOT / "optimization_comparison"
)

MODELS = (
    "convnext_tiny",
    "convnext_small",
    "swin_tiny",
    "swin_small",
)

REPORT_TYPES = {
    "optimizer": {
        "directory": "optimizer_benchmark",
        "filename": "optimizer_benchmark_summary.json",
    },
    "precision": {
        "directory": "precision_benchmark",
        "filename": "precision_benchmark_summary.json",
    },
    "memory_layout": {
        "directory": "memory_layout_benchmark",
        "filename": "memory_layout_summary.json",
    },
    "batch_size": {
        "directory": "batch_size_benchmark",
        "filename": "batch_size_summary.json",
    },
    "activation_checkpoint": {
        "directory": "activation_checkpoint_benchmark",
        "filename": "activation_checkpoint_summary.json",
    },
    "end_to_end": {
        "directory": "end_to_end_benchmark",
        "filename": "end_to_end_summary.json",
    },
}


class OptimizationReportReader:

    def __init__(self):

        timestamp = datetime.now(
            timezone.utc
        ).strftime("%Y%m%dT%H%M%S_%fZ")

        self.output_dir = OUTPUT_ROOT / timestamp

        self.output_dir.mkdir(
            parents=True,
            exist_ok=False,
        )

        self.inventory = []
        self.rejected_reports = []

        self.reports = {
            model: {}
            for model in MODELS
        }

    # -----------------------------------------
    # JSON validation
    # -----------------------------------------

    @staticmethod
    def validate_finite_values(value):

        if isinstance(value, float):

            if not math.isfinite(value):
                raise ValueError(
                    "Non-finite numerical value."
                )

        elif isinstance(value, dict):

            for item in value.values():

                OptimizationReportReader.validate_finite_values(
                    item
                )

        elif isinstance(value, list):

            for item in value:

                OptimizationReportReader.validate_finite_values(
                    item
                )

    def load_report(
        self,
        path,
        model,
        report_type,
    ):

        with path.open(
            "r",
            encoding="utf-8-sig",
        ) as file:

            report = json.load(file)

        if not isinstance(report, dict):
            raise ValueError(
                "Report must be a JSON object."
            )

        self.validate_finite_values(report)

        reported_model = report.get(
            "model_name"
        )

        if reported_model is None:

            reported_model = report.get(
                "model"
            )

        if reported_model != model:

            raise ValueError(
                f"Model mismatch: {reported_model}"
            )

        allowed_statuses = {"completed"}

        if report_type == "batch_size":

            allowed_statuses.add(
                "bounded_search"
            )

        if report.get("status") not in allowed_statuses:

            raise ValueError(
                f"Unaccepted status: "
                f"{report.get('status')}"
            )

        configuration = report.get(
            "configuration"
        )

        if not isinstance(configuration, dict):

            raise ValueError(
                "Missing configuration metadata."
            )

        metrics = self.extract_metrics(
            report
        )

        if not metrics:

            raise ValueError(
                "No benchmark metrics found."
            )

        return report

    # -----------------------------------------
    # Extract report contents
    # -----------------------------------------

    @staticmethod
    def extract_metrics(report):

        possible_keys = (
            "metrics",
            "implementation_metrics",
            "pipeline_metrics",
            "configuration_metrics",
            "optimizer_metrics",
            "precision_metrics",
            "layout_metrics",
            "batch_size_metrics",
            "checkpoint_metrics",
            "activation_checkpoint_metrics",
            "benchmark_metrics",
            "aggregate_metrics",
            "aggregated_metrics",
            "results",
        )

        for key in possible_keys:

            value = report.get(key)

            if isinstance(value, (list, dict)) and value:
                return value

        return None

    @staticmethod
    def extract_recommendation(report):

        possible_keys = (
            "recommendation",
            "selection",
            "recommended_configuration",
            "recommended_implementation",
            "recommended_precision",
            "recommended_layout",
            "recommended_batch_size",
            "recommended",
            "provisional_recommendation",
            "recommended_optimizer",
            "fastest_configuration",
        )

        recommendations = {}

        for key in possible_keys:

            if key in report:

                recommendations[key] = (
                    report[key]
                )

        return recommendations

    # -----------------------------------------
    # Report discovery
    # -----------------------------------------

    def discover_report(
        self,
        model,
        report_type,
    ):

        specification = REPORT_TYPES[
            report_type
        ]

        search_root = (
            PROFILING_ROOT
            / specification["directory"]
            / model
        )

        filename = specification[
            "filename"
        ]

        candidates = sorted(
            search_root.rglob(filename),
            key=lambda path: (
                path.stat().st_mtime_ns,
                str(path),
            ),
            reverse=True,
        )

        for path in candidates:

            try:

                report = self.load_report(
                    path,
                    model,
                    report_type,
                )

                return path, report

            except (
                OSError,
                ValueError,
                TypeError,
            ) as error:

                self.rejected_reports.append({
                    "model": model,
                    "report_type": report_type,
                    "path": str(path),
                    "reason": str(error),
                })

        return None, None

    # -----------------------------------------
    # Collect all architecture reports
    # -----------------------------------------

    def collect_reports(self):

        for model in MODELS:

            print("\n" + "=" * 65)
            print(f"MODEL: {model}")
            print("=" * 65)

            for report_type in REPORT_TYPES:

                path, report = (
                    self.discover_report(
                        model,
                        report_type,
                    )
                )

                if report is None:

                    self.inventory.append({
                        "model": model,
                        "report_type": report_type,
                        "status": "missing_or_invalid",
                        "source": "",
                    })

                    print(
                        f"[MISSING] {report_type}"
                    )

                    continue

                recommendation = (
                    self.extract_recommendation(
                        report
                    )
                )

                self.reports[model][
                    report_type
                ] = {
                    "source": str(path),
                    "status": report["status"],
                    "configuration": report[
                        "configuration"
                    ],
                    "metrics": self.extract_metrics(
                        report
                    ),
                    "recommendation": recommendation,
                    "original_report": report,
                }

                self.inventory.append({
                    "model": model,
                    "report_type": report_type,
                    "status": report["status"],
                    "source": str(path),
                })

                print(
                    f"[FOUND] {report_type}"
                )

    # -----------------------------------------
    # Architecture coverage analysis
    # -----------------------------------------

    def analyze_coverage(self):

        coverage = []

        expected = len(REPORT_TYPES)

        for model in MODELS:

            available = self.reports[
                model
            ]

            missing = [
                report_type
                for report_type in REPORT_TYPES
                if report_type not in available
            ]

            coverage.append({
                "model": model,
                "expected_reports": expected,
                "available_reports": len(available),
                "missing_reports": len(missing),
                "coverage_pct": (
                    len(available)
                    / expected
                    * 100
                ),
                "missing_report_types": missing,
                "evidence_complete": (
                    len(missing) == 0
                ),
            })

        return coverage

    # -----------------------------------------
    # Consolidated recommendation evidence
    # -----------------------------------------

    def build_recommendation_evidence(self):

        evidence = {}

        for model in MODELS:

            evidence[model] = {}

            for report_type, report in (
                self.reports[model].items()
            ):

                evidence[model][report_type] = {
                    "source": report["source"],
                    "configuration":
                        report["configuration"],
                    "recommendation":
                        report["recommendation"],
                    "requires_combined_validation": True,
                }

        return evidence

    # -----------------------------------------
    # Export consolidated reports
    # -----------------------------------------

    def export_json(self, filename, data):

        path = self.output_dir / filename

        path.write_text(
            json.dumps(
                data,
                indent=4,
                allow_nan=False,
            ),
            encoding="utf-8",
        )

        return path

    def generate_reports(self):

        coverage = self.analyze_coverage()

        inventory_frame = pd.DataFrame(
            self.inventory
        )

        inventory_frame.to_csv(
            self.output_dir
            / "optimization_report_inventory.csv",
            index=False,
        )

        coverage_frame = pd.DataFrame(
            coverage
        )

        coverage_frame.to_csv(
            self.output_dir
            / "architecture_report_coverage.csv",
            index=False,
        )

        pd.DataFrame(
            self.rejected_reports,
            columns=[
                "model",
                "report_type",
                "path",
                "reason",
            ],
        ).to_csv(
            self.output_dir
            / "rejected_reports.csv",
            index=False,
        )

        self.export_json(
            "consolidated_benchmark_reports.json",
            self.reports,
        )

        self.export_json(
            "optimization_recommendation_evidence.json",
            self.build_recommendation_evidence(),
        )

        expected_reports = (
            len(MODELS)
            * len(REPORT_TYPES)
        )

        available_reports = sum(
            len(reports)
            for reports in self.reports.values()
        )

        summary = {
            "status": (
                "completed"
                if available_reports == expected_reports
                else "partial"
            ),
            "generated_at": datetime.now(
                timezone.utc
            ).isoformat(),
            "expected_reports": expected_reports,
            "available_reports": available_reports,
            "missing_reports": (
                expected_reports
                - available_reports
            ),
            "coverage_pct": (
                available_reports
                / expected_reports
                * 100
            ),
            "architecture_coverage": coverage,
            "rejected_report_count": len(
                self.rejected_reports
            ),
            "combined_validation_completed": False,
            "production_configuration_approved": False,
            "notes": [
                "Latest structurally valid report selected.",
                "Incomplete reports are excluded.",
                "Bounded batch-size searches are accepted.",
                "Report configurations may differ.",
                "Individual recommendations are provisional.",
                "Combined GPU validation is still required.",
            ],
        }

        self.export_json(
            "optimization_evidence_summary.json",
            summary,
        )

        return summary

    # -----------------------------------------
    # Central execution
    # -----------------------------------------

    def run(self):

        print("\n" + "=" * 65)
        print("TITAN - OPTIMIZATION REPORT READER")
        print("=" * 65)

        self.collect_reports()

        summary = self.generate_reports()

        print("\n" + "=" * 65)
        print("OPTIMIZATION EVIDENCE SUMMARY")
        print("=" * 65)

        coverage = pd.DataFrame(
            summary["architecture_coverage"]
        )

        print(
            coverage[
                [
                    "model",
                    "expected_reports",
                    "available_reports",
                    "coverage_pct",
                ]
            ].to_string(index=False)
        )

        print(
            f"\nExpected reports: "
            f"{summary['expected_reports']}"
        )

        print(
            f"Available reports: "
            f"{summary['available_reports']}"
        )

        print(
            f"Missing reports: "
            f"{summary['missing_reports']}"
        )

        print(
            f"Rejected reports: "
            f"{summary['rejected_report_count']}"
        )

        print(
            f"Coverage: "
            f"{summary['coverage_pct']:.2f}%"
        )

        print(
            f"Status: {summary['status']}"
        )

        print(
            f"\nOutput directory:\n"
            f"{self.output_dir}"
        )

        return summary


def main():

    reader = OptimizationReportReader()

    summary = reader.run()

    if summary["status"] != "completed":

        sys.exit(1)


if __name__ == "__main__":

    main()
