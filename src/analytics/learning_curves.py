
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

# Non-interactive backend for automated reporting.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from matplotlib.ticker import MaxNLocator

from experiment_reader import (
    ExperimentReader,
    discover_experiments,
    EXPERIMENT_ROOT,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

ANALYTICS_ROOT = (
    PROJECT_ROOT
    / "outputs"
    / "analytics"
)

TRAIN_COLOR = "#2563EB"
VALIDATION_COLOR = "#F97316"
BEST_COLOR = "#16A34A"
GAP_COLOR = "#9333EA"


class LearningCurveVisualizer:

    def __init__(
        self,
        experiment_dir,
        output_root=ANALYTICS_ROOT,
        dpi=200,
    ):

        self.reader = ExperimentReader(experiment_dir)

        self.experiment_id = self.reader.experiment_id

        self.config = self.reader.load_config()
        self.metadata = self.reader.load_metadata()
        self.metrics = self.reader.load_metrics()

        self.model_name = self.config.get(
            "model_name",
            "unknown",
        )

        self.output_dir = (
            Path(output_root)
            / self.experiment_id
            / "learning_curves"
        )

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.dpi = dpi

        self.epochs = self.metrics[
            "epoch"
        ].to_numpy(dtype=int)

        self.best_index = self.metrics[
            "val_top1_accuracy"
        ].idxmax()

        self.best_epoch = int(
            self.metrics.loc[
                self.best_index,
                "epoch",
            ]
        )

        self.best_accuracy = float(
            self.metrics.loc[
                self.best_index,
                "val_top1_accuracy",
            ]
        )

        self.generated_files = []

    def configure_axis(
        self,
        ax,
        title,
        ylabel,
    ):

        ax.set_title(
            title,
            fontsize=12,
            fontweight="bold",
            pad=12,
        )

        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)

        ax.xaxis.set_major_locator(
            MaxNLocator(
                integer=True,
                nbins=10,
            )
        )

        ax.grid(
            True,
            linestyle="--",
            alpha=0.25,
        )

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        if len(self.epochs) == 1:

            epoch = self.epochs[0]

            ax.set_xlim(
                epoch - 0.5,
                epoch + 0.5,
            )

            ax.set_xticks([epoch])

        else:

            ax.set_xlim(
                self.epochs[0],
                self.epochs[-1],
            )

    def save_figure(
        self,
        fig,
        filename,
    ):

        path = self.output_dir / filename

        try:

            fig.savefig(
                path,
                dpi=self.dpi,
                bbox_inches="tight",
                facecolor="white",
            )

        finally:

            plt.close(fig)

        self.generated_files.append(str(path))

        print(f"[SAVED] {filename}")

        return path

    def plot_metric_pair(
        self,
        ax,
        train_column,
        val_column,
        title,
        ylabel,
        limits=None,
        mark_best=False,
    ):

        required = {
            train_column,
            val_column,
        }

        if not required.issubset(
            self.metrics.columns
        ):

            ax.text(
                0.5,
                0.5,
                "Metric not available",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )

            ax.set_title(title)
            ax.set_axis_off()

            return False

        train_values = pd.to_numeric(
            self.metrics[train_column],
            errors="raise",
        ).to_numpy(dtype=float)

        val_values = pd.to_numeric(
            self.metrics[val_column],
            errors="raise",
        ).to_numpy(dtype=float)

        if not (
            np.isfinite(train_values).all()
            and np.isfinite(val_values).all()
        ):

            raise ValueError(
                f"Invalid numerical values: {title}"
            )

        if limits is not None:

            lower, upper = limits

            for values in (
                train_values,
                val_values,
            ):

                if (
                    (values < lower).any()
                    or (values > upper).any()
                ):

                    raise ValueError(
                        f"Out-of-range values: {title}"
                    )

        ax.plot(
            self.epochs,
            train_values,
            color=TRAIN_COLOR,
            marker="o",
            markersize=4,
            linewidth=2,
            label="Training",
        )

        ax.plot(
            self.epochs,
            val_values,
            color=VALIDATION_COLOR,
            marker="s",
            markersize=4,
            linewidth=2,
            label="Validation",
        )

        if mark_best:

            ax.axvline(
                self.best_epoch,
                color=BEST_COLOR,
                linestyle="--",
                alpha=0.7,
                label=(
                    f"Best Top-1 epoch: "
                    f"{self.best_epoch}"
                ),
            )

        self.configure_axis(
            ax,
            title,
            ylabel,
        )

        if limits is not None:
            ax.set_ylim(*limits)

        ax.legend(
            loc="best",
            fontsize=8,
        )

        return True

    def draw_loss(self, ax):

        return self.plot_metric_pair(
            ax=ax,
            train_column="train_loss",
            val_column="val_loss",
            title="Training and Validation Loss",
            ylabel="Cross-Entropy Loss",
        )

    def draw_top1_accuracy(self, ax):

        return self.plot_metric_pair(
            ax=ax,
            train_column="train_top1_accuracy",
            val_column="val_top1_accuracy",
            title="Top-1 Accuracy",
            ylabel="Accuracy (%)",
            limits=(0, 100),
            mark_best=True,
        )

    def draw_top5_accuracy(self, ax):

        return self.plot_metric_pair(
            ax=ax,
            train_column="train_top5_accuracy",
            val_column="val_top5_accuracy",
            title="Top-5 Accuracy",
            ylabel="Accuracy (%)",
            limits=(0, 100),
        )

    def draw_macro_f1(self, ax):

        return self.plot_metric_pair(
            ax=ax,
            train_column="train_macro_f1",
            val_column="val_macro_f1",
            title="Macro F1-Score",
            ylabel="F1-Score",
            limits=(0, 1),
        )

    def calculate_generalization_gap(self):

        return (
            self.metrics["train_top1_accuracy"]
            - self.metrics["val_top1_accuracy"]
        ).to_numpy(dtype=float)

    def draw_generalization_gap(self, ax):

        gap = self.calculate_generalization_gap()

        ax.plot(
            self.epochs,
            gap,
            color=GAP_COLOR,
            marker="o",
            linewidth=2,
            label="Train - Validation",
        )

        ax.fill_between(
            self.epochs,
            0,
            gap,
            where=(gap >= 0),
            color=GAP_COLOR,
            alpha=0.12,
        )

        ax.fill_between(
            self.epochs,
            0,
            gap,
            where=(gap < 0),
            color=BEST_COLOR,
            alpha=0.12,
        )

        ax.axhline(
            0,
            color="gray",
            linestyle="--",
            linewidth=1,
        )

        self.configure_axis(
            ax,
            "Generalization Gap",
            "Percentage Points",
        )

        ax.legend(fontsize=8)

        return True

    def draw_validation_progress(self, ax):

        accuracy = self.metrics[
            "val_top1_accuracy"
        ].to_numpy(dtype=float)

        best_so_far = np.maximum.accumulate(
            accuracy
        )

        ax.plot(
            self.epochs,
            accuracy,
            color=VALIDATION_COLOR,
            marker="o",
            linewidth=2,
            label="Validation Top-1",
        )

        ax.plot(
            self.epochs,
            best_so_far,
            color=BEST_COLOR,
            linestyle="--",
            linewidth=2,
            label="Best So Far",
        )

        ax.scatter(
            self.best_epoch,
            self.best_accuracy,
            color=BEST_COLOR,
            s=65,
            zorder=5,
        )

        self.configure_axis(
            ax,
            "Validation Progress",
            "Accuracy (%)",
        )

        ax.set_ylim(0, 100)

        ax.legend(fontsize=8)

        return True

    def generate_individual_plots(self):

        plots = [
            (
                self.draw_loss,
                "01_loss_curves.png",
            ),
            (
                self.draw_top1_accuracy,
                "02_top1_accuracy.png",
            ),
            (
                self.draw_top5_accuracy,
                "03_top5_accuracy.png",
            ),
            (
                self.draw_macro_f1,
                "04_macro_f1.png",
            ),
            (
                self.draw_generalization_gap,
                "05_generalization_gap.png",
            ),
            (
                self.draw_validation_progress,
                "06_validation_progress.png",
            ),
        ]

        for draw_function, filename in plots:

            fig, ax = plt.subplots(
                figsize=(10, 5),
            )

            try:

                available = draw_function(ax)

                if not available:

                    print(
                        f"[SKIPPED] {filename}: "
                        f"metric unavailable"
                    )

                    continue

                fig.suptitle(
                    self.model_name,
                    fontsize=14,
                    fontweight="bold",
                )

                fig.tight_layout()

                self.save_figure(
                    fig,
                    filename,
                )

            finally:

                plt.close(fig)

    def generate_dashboard(self):

        fig, axes = plt.subplots(
            nrows=3,
            ncols=2,
            figsize=(16, 15),
        )

        try:

            self.draw_loss(axes[0, 0])

            self.draw_top1_accuracy(
                axes[0, 1]
            )

            self.draw_top5_accuracy(
                axes[1, 0]
            )

            self.draw_macro_f1(
                axes[1, 1]
            )

            self.draw_generalization_gap(
                axes[2, 0]
            )

            self.draw_validation_progress(
                axes[2, 1]
            )

            status = self.metadata.get(
                "status",
                "unknown",
            )

            completed = len(self.epochs)

            planned = self.config.get(
                "epochs",
                completed,
            )

            fig.suptitle(
                "TITAN - Learning Curve Dashboard\n"
                f"{self.model_name} | "
                f"{completed}/{planned} epochs | "
                f"Status: {status}",
                fontsize=18,
                fontweight="bold",
            )

            fig.text(
                0.5,
                0.015,
                f"Experiment: {self.experiment_id}",
                ha="center",
                fontsize=9,
            )

            fig.tight_layout(
                rect=(0, 0.035, 1, 0.94)
            )

            return self.save_figure(
                fig,
                "learning_curves_dashboard.png",
            )

        finally:

            plt.close(fig)

    def generate_summary(self):

        first = self.metrics.iloc[0]
        latest = self.metrics.iloc[-1]

        gap = self.calculate_generalization_gap()

        summary = {
            "experiment_id": self.experiment_id,
            "model_name": self.model_name,

            "status": self.metadata.get(
                "status",
                "unknown",
            ),

            "completed_epochs": int(
                latest["epoch"]
            ),

            "planned_epochs": int(
                self.config.get(
                    "epochs",
                    latest["epoch"],
                )
            ),

            "best_epoch": self.best_epoch,

            "best_validation_top1_accuracy":
                self.best_accuracy,

            "initial_training_loss": float(
                first["train_loss"]
            ),

            "latest_training_loss": float(
                latest["train_loss"]
            ),

            "initial_validation_loss": float(
                first["val_loss"]
            ),

            "latest_validation_loss": float(
                latest["val_loss"]
            ),

            "training_loss_reduction": float(
                first["train_loss"]
                - latest["train_loss"]
            ),

            "validation_loss_reduction": float(
                first["val_loss"]
                - latest["val_loss"]
            ),

            "validation_accuracy_improvement_pp":
                float(
                    latest["val_top1_accuracy"]
                    - first["val_top1_accuracy"]
                ),

            "latest_generalization_gap_pp":
                float(gap[-1]),

            "mean_generalization_gap_pp":
                float(np.mean(gap)),

            "maximum_generalization_gap_pp":
                float(np.max(gap)),

            "trend_analysis_available":
                len(self.epochs) >= 2,

            "generated_plots":
                len(self.generated_files),

            "generated_files":
                self.generated_files,

            "output_directory":
                str(self.output_dir),

            "notes": [
                "Accuracy values are percentages.",
                "F1-score values range from 0 to 1.",
                "Generalization gap uses percentage points.",
                "Training and validation loss may use "
                "different label smoothing settings.",
                "Incomplete experiments do not establish "
                "final model performance.",
            ],
        }

        if len(self.epochs) == 1:

            summary["notes"].append(
                "Only one completed epoch is available. "
                "Learning trends cannot yet be assessed."
            )

        path = (
            self.output_dir
            / "learning_curve_summary.json"
        )

        with path.open(
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                summary,
                file,
                indent=4,
                allow_nan=False,
            )

        print(f"[SAVED] {path.name}")

        return summary

    def run(self):

        self.generated_files.clear()

        print("\n" + "=" * 65)
        print("TITAN - LEARNING CURVE VISUALIZATION")
        print("=" * 65)

        print(
            f"Experiment : {self.experiment_id}"
        )

        print(
            f"Model      : {self.model_name}"
        )

        print(
            f"Epochs     : {len(self.epochs)}"
        )

        print(
            f"Best epoch : {self.best_epoch}"
        )

        print(
            f"Best Top-1 : "
            f"{self.best_accuracy:.4f}%"
        )

        print("\nGenerating visualizations...\n")

        self.generate_individual_plots()

        self.generate_dashboard()

        summary = self.generate_summary()

        print("\n" + "=" * 65)
        print("VISUALIZATION COMPLETED")
        print("=" * 65)

        print(
            f"Generated plots: "
            f"{summary['generated_plots']}"
        )

        print(
            f"Output directory:\n"
            f"{self.output_dir}"
        )

        if len(self.epochs) == 1:

            print(
                "\nNOTE: Only one epoch is available. "
                "Graphs contain individual data points "
                "rather than learning trends."
            )

        return summary


def main():

    parser = argparse.ArgumentParser(
        description=(
            "TITAN Automated Learning "
            "Curve Visualization"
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

    args = parser.parse_args()

    if args.dpi <= 0:

        parser.error(
            "--dpi must be positive."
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

            return

        experiment_dir = experiments[0]

    visualizer = LearningCurveVisualizer(
        experiment_dir=experiment_dir,
        output_root=args.output,
        dpi=args.dpi,
    )

    visualizer.run()


if __name__ == "__main__":
    main()
