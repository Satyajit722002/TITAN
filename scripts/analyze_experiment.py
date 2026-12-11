
from __future__ import annotations

import argparse
import importlib
import logging
import sys
import time
import webbrowser

from pathlib import Path


PROJECT_ROOT = Path(
    __file__
).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:

    sys.path.insert(
        0,
        str(PROJECT_ROOT),
    )


from src.analytics.experiment_reader import (
    ExperimentReader,
    discover_experiments,
    EXPERIMENT_ROOT,
)

from src.analytics.report_generator import (
    ReportGenerator,
)


ANALYTICS_ROOT = (
    PROJECT_ROOT
    / "outputs"
    / "analytics"
)

MODULE_REGISTRY = (
    (
        "learning_curves",
        "learning_curves",
        "LearningCurveVisualizer",
    ),
    (
        "optimization",
        "optimization_analysis",
        "OptimizationAnalyzer",
    ),
    (
        "gpu_performance",
        "gpu_analysis",
        "GPUAnalyzer",
    ),
    (
        "model_diagnostics",
        "model_diagnostics",
        "ModelDiagnostics",
    ),
    (
        "classification",
        "classification_analysis",
        "ClassificationAnalyzer",
    ),
)


class AnalyticsPipeline:

    def __init__(
        self,
        experiment_dir,
        output_root=ANALYTICS_ROOT,
        dpi=200,
        classification_epoch=None,
        fail_fast=False,
    ):

        self.experiment_dir = Path(
            experiment_dir
        ).resolve()

        self.output_root = Path(
            output_root
        ).resolve()

        self.reader = ExperimentReader(
            self.experiment_dir
        )

        self.experiment_id = (
            self.reader.experiment_id
        )

        self.dpi = dpi

        self.classification_epoch = (
            classification_epoch
        )

        self.fail_fast = fail_fast

        self.module_results = {}

        self.output_dir = (
            self.output_root
            / self.experiment_id
            / "consolidated"
        )

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.logger = self.build_logger()

    def build_logger(self):

        logger = logging.getLogger(
            f"titan.analytics.{self.experiment_id}"
        )

        logger.setLevel(logging.INFO)

        logger.propagate = False

        for handler in list(logger.handlers):

            logger.removeHandler(handler)
            handler.close()

        handler = logging.FileHandler(
            self.output_dir / "analytics.log",
            mode="w",
            encoding="utf-8",
        )

        formatter = logging.Formatter(
            "%(asctime)s | "
            "%(levelname)s | "
            "%(message)s"
        )

        handler.setFormatter(formatter)

        logger.addHandler(handler)

        return logger

    def close(self):

        for handler in list(
            self.logger.handlers
        ):

            self.logger.removeHandler(
                handler
            )

            handler.close()

    def print_header(self):

        print("\n" + "=" * 70)

        print(
            "TITAN - CENTRALIZED "
            "ANALYTICS PIPELINE"
        )

        print("=" * 70)

        print(
            f"Experiment : {self.experiment_id}"
        )

        print(
            f"Output     : {self.output_dir}"
        )

        print(
            f"Modules    : {len(MODULE_REGISTRY)}"
        )

        print("=" * 70)

    def import_analyzer(
        self,
        module_name,
        class_name,
    ):

        # Support existing modules that use
        # direct imports from experiment_reader.

        analytics_path = str(
            PROJECT_ROOT
            / "src"
            / "analytics"
        )

        if analytics_path not in sys.path:

            sys.path.insert(
                0,
                analytics_path,
            )

        module = importlib.import_module(
            f"src.analytics.{module_name}"
        )

        return getattr(
            module,
            class_name,
        )

    def execute_module(
        self,
        name,
        module_name,
        class_name,
    ):

        start = time.perf_counter()

        self.logger.info(
            "Starting module: %s",
            name,
        )

        print("\n" + "-" * 70)

        print(
            "RUNNING: "
            + name.replace(
                "_",
                " ",
            ).upper()
        )

        print("-" * 70)

        try:

            analyzer_class = (
                self.import_analyzer(
                    module_name,
                    class_name,
                )
            )

            arguments = {
                "experiment_dir":
                    self.experiment_dir,

                "output_root":
                    self.output_root,

                "dpi":
                    self.dpi,
            }

            if name == "classification":

                arguments["epoch"] = (
                    self.classification_epoch
                )

            analyzer = analyzer_class(
                **arguments
            )

            summary = analyzer.run()

            if not isinstance(summary, dict):

                raise TypeError(
                    "Analyzer must return "
                    "a summary dictionary."
                )

            duration = (
                time.perf_counter() - start
            )

            result = {
                "status": "completed",

                "duration_seconds":
                    duration,

                "summary":
                    summary,
            }

            self.logger.info(
                "Completed module %s in %.2f seconds",
                name,
                duration,
            )

            print(
                f"\n[COMPLETED] {name} "
                f"({duration:.2f} seconds)"
            )

            return result

        except Exception as error:

            duration = (
                time.perf_counter() - start
            )

            self.logger.exception(
                "Module failed: %s",
                name,
            )

            print(
                f"\n[FAILED] {name}: {error}"
            )

            return {
                "status": "failed",

                "duration_seconds":
                    duration,

                "error_type":
                    type(error).__name__,

                "error":
                    str(error),
            }

    def run(self):

        start = time.perf_counter()

        self.module_results.clear()

        self.print_header()

        self.logger.info(
            "Analytics pipeline started."
        )

        # Validate the experiment before
        # running individual analytics modules.

        overview = (
            self.reader.build_overview()
        )

        halted = False

        for name, module_name, class_name in (
            MODULE_REGISTRY
        ):

            if halted:

                self.module_results[name] = {
                    "status": "skipped",

                    "duration_seconds": 0.0,

                    "error": (
                        "Skipped because fail-fast "
                        "mode stopped the pipeline."
                    ),
                }

                continue

            result = self.execute_module(
                name,
                module_name,
                class_name,
            )

            self.module_results[name] = (
                result
            )

            if (
                result["status"] == "failed"
                and self.fail_fast
            ):

                halted = True

        duration = (
            time.perf_counter() - start
        )

        generator = ReportGenerator(
            experiment_id=self.experiment_id,
            output_root=self.output_root,
        )

        generated = generator.generate(
            experiment_overview=overview,
            module_results=self.module_results,
            duration_seconds=duration,
        )

        report = generated["report"]

        self.logger.info(
            "Analytics finished with status: %s",
            report["analytics_status"],
        )

        print("\n" + "=" * 70)

        print(
            "TITAN - ANALYTICS "
            "EXECUTION SUMMARY"
        )

        print("=" * 70)

        for name, result in (
            self.module_results.items()
        ):

            print(
                f"{name:<25} "
                f"{result['status'].upper():<12} "
                f"{result['duration_seconds']:.2f}s"
            )

        print("-" * 70)

        print(
            f"Completed modules : "
            f"{report['completed_modules']}"
        )

        print(
            f"Failed modules    : "
            f"{report['failed_modules']}"
        )

        print(
            f"Skipped modules   : "
            f"{report['skipped_modules']}"
        )

        print(
            f"Analysis duration : "
            f"{duration:.2f} seconds"
        )

        print(
            f"Analytics status  : "
            f"{report['analytics_status'].upper()}"
        )

        print("\nHTML Report:")

        print(
            generated["html_path"]
        )

        print("\nJSON Report:")

        print(
            generated["json_path"]
        )

        print("=" * 70)

        return generated


def main():

    parser = argparse.ArgumentParser(
        description=(
            "TITAN Centralized "
            "Experiment Analytics"
        )
    )

    parser.add_argument(
        "--experiment",
        type=str,
        default=None,
    )

    parser.add_argument(
        "--root",
        type=Path,
        default=EXPERIMENT_ROOT,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=ANALYTICS_ROOT,
    )

    parser.add_argument(
        "--dpi",
        type=int,
        default=200,
    )

    parser.add_argument(
        "--epoch",
        type=int,
        default=None,
        help=(
            "Classification analysis epoch. "
            "Defaults to best validation epoch."
        ),
    )

    parser.add_argument(
        "--open",
        action="store_true",
        help=(
            "Open the consolidated HTML report."
        ),
    )

    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help=(
            "Stop executing additional modules "
            "after the first failure."
        ),
    )

    args = parser.parse_args()

    if args.dpi <= 0:

        parser.error(
            "--dpi must be positive."
        )

    if (
        args.epoch is not None
        and args.epoch <= 0
    ):

        parser.error(
            "--epoch must be positive."
        )

    if args.experiment:

        if (
            Path(args.experiment).name
            != args.experiment
            or args.experiment in (".", "..")
        ):

            parser.error(
                "Invalid experiment ID."
            )

        experiment_dir = (
            args.root / args.experiment
        )

    else:

        experiments = discover_experiments(
            args.root
        )

        if not experiments:

            print(
                "No experiments with completed "
                "epoch metrics found."
            )

            return 1

        experiment_dir = experiments[0]

    pipeline = AnalyticsPipeline(
        experiment_dir=experiment_dir,
        output_root=args.output,
        dpi=args.dpi,
        classification_epoch=args.epoch,
        fail_fast=args.fail_fast,
    )

    try:

        result = pipeline.run()

        if args.open:

            report_path = Path(
                result["html_path"]
            ).resolve()

            opened = webbrowser.open(
                report_path.as_uri()
            )

            if not opened:

                print(
                    "Browser could not be opened "
                    "automatically. Open the HTML "
                    "report manually."
                )

        if (
            result["report"]["analytics_status"]
            != "completed"
        ):

            return 1

        return 0

    finally:

        pipeline.close()


if __name__ == "__main__":

    raise SystemExit(main())
