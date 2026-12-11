
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from matplotlib.ticker import MaxNLocator

if __package__:
    from .experiment_reader import (
        ExperimentReader,
        discover_experiments,
        EXPERIMENT_ROOT,
    )
else:
    from experiment_reader import (
        ExperimentReader,
        discover_experiments,
        EXPERIMENT_ROOT,
    )


PROJECT_ROOT = Path(__file__).resolve().parents[2]

ANALYTICS_ROOT = (
    PROJECT_ROOT / "outputs" / "analytics"
)

REQUIRED_COLUMNS = (
    "learning_rate",
    "mean_gradient_norm",
    "successful_updates",
    "skipped_updates",
    "global_step",
)

COLORS = {
    "learning_rate": "#2563EB",
    "gradient": "#9333EA",
    "successful": "#16A34A",
    "skipped": "#DC2626",
    "threshold": "#F97316",
    "progress": "#0891B2",
}


class OptimizationAnalyzer:

    def __init__(
        self,
        experiment_dir,
        output_root=ANALYTICS_ROOT,
        dpi=200,
    ):

        self.reader = ExperimentReader(
            experiment_dir
        )

        self.experiment_id = (
            self.reader.experiment_id
        )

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
            / "optimization"
        )

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.dpi = dpi
        self.generated_files = []

        self.epochs = self.metrics[
            "epoch"
        ].to_numpy(dtype=int)

        self.planned_epochs = int(
            self.config.get(
                "epochs",
                len(self.epochs),
            )
        )

        self.warmup_epochs = int(
            self.config.get(
                "warmup_epochs",
                0,
            )
        )

        self.gradient_clip_norm = float(
            self.config.get(
                "gradient_clip_norm",
                0,
            ) or 0
        )

        self.validate_optimization_metrics()

    def validate_optimization_metrics(self):

        missing = [
            column
            for column in REQUIRED_COLUMNS
            if column not in self.metrics.columns
        ]

        if missing:
            raise ValueError(
                f"Missing optimization metrics: {missing}"
            )

        for column in REQUIRED_COLUMNS:

            self.metrics[column] = pd.to_numeric(
                self.metrics[column],
                errors="raise",
            )

            values = self.metrics[
                column
            ].to_numpy(dtype=float)

            if not np.isfinite(values).all():
                raise ValueError(
                    f"Non-finite values: {column}"
                )

            if (values < 0).any():
                raise ValueError(
                    f"Negative values: {column}"
                )

        integer_columns = (
            "successful_updates",
            "skipped_updates",
            "global_step",
        )

        for column in integer_columns:

            values = self.metrics[
                column
            ].to_numpy(dtype=float)

            if not np.equal(
                values,
                np.floor(values),
            ).all():

                raise ValueError(
                    f"Non-integer values: {column}"
                )

        global_steps = self.metrics[
            "global_step"
        ].to_numpy(dtype=np.int64)

        successful = self.metrics[
            "successful_updates"
        ].to_numpy(dtype=np.int64)

        expected_steps = np.cumsum(successful)

        if not np.array_equal(
            global_steps,
            expected_steps,
        ):

            raise ValueError(
                "Global optimizer steps do not match "
                "cumulative successful updates."
            )

        if self.planned_epochs < len(self.epochs):
            raise ValueError(
                "Completed epochs exceed planned epochs."
            )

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

        ax.set_xlim(
            self.epochs[0] - 0.5,
            self.epochs[-1] + 0.5,
        )

        if len(self.epochs) == 1:
            ax.set_xticks(self.epochs)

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

    def calculate_update_efficiency(self):

        successful = self.metrics[
            "successful_updates"
        ].to_numpy(dtype=float)

        skipped = self.metrics[
            "skipped_updates"
        ].to_numpy(dtype=float)

        attempted = successful + skipped

        efficiency = np.divide(
            successful,
            attempted,
            out=np.full_like(
                successful,
                np.nan,
            ),
            where=attempted > 0,
        ) * 100

        return efficiency

    def draw_learning_rate(self, ax):

        rates = self.metrics[
            "learning_rate"
        ].to_numpy(dtype=float)

        ax.plot(
            self.epochs,
            rates,
            color=COLORS["learning_rate"],
            marker="o",
            linewidth=2,
            label="Next-update learning rate",
        )

        if self.warmup_epochs > 0:

            warmup_end = min(
                self.warmup_epochs,
                self.epochs[-1],
            )

            ax.axvspan(
                0.5,
                warmup_end + 0.5,
                color="#16A34A",
                alpha=0.08,
                label="Planned warmup epochs",
            )

            if self.warmup_epochs < self.epochs[-1]:

                ax.axvline(
                    self.warmup_epochs + 0.5,
                    color=COLORS["threshold"],
                    linestyle="--",
                    alpha=0.8,
                )

        self.configure_axis(
            ax,
            "Learning Rate Schedule",
            "Learning Rate",
        )

        ax.ticklabel_format(
            axis="y",
            style="sci",
            scilimits=(0, 0),
        )

        ax.set_ylim(bottom=0)

        ax.legend(fontsize=8)

    def draw_gradient_norm(self, ax):

        gradients = self.metrics[
            "mean_gradient_norm"
        ].to_numpy(dtype=float)

        ax.plot(
            self.epochs,
            gradients,
            color=COLORS["gradient"],
            marker="o",
            linewidth=2,
            label="Mean pre-clipping gradient norm",
        )

        if self.gradient_clip_norm > 0:

            ax.axhline(
                self.gradient_clip_norm,
                color=COLORS["threshold"],
                linestyle="--",
                linewidth=1.5,
                label=(
                    f"Clipping threshold: "
                    f"{self.gradient_clip_norm:g}"
                ),
            )

        self.configure_axis(
            ax,
            "Gradient Norm Analysis",
            "Gradient L2 Norm",
        )

        ax.set_ylim(bottom=0)

        ax.legend(fontsize=8)

    def draw_optimizer_updates(self, ax):

        successful = self.metrics[
            "successful_updates"
        ].to_numpy(dtype=int)

        skipped = self.metrics[
            "skipped_updates"
        ].to_numpy(dtype=int)

        ax.bar(
            self.epochs,
            successful,
            width=0.65,
            color=COLORS["successful"],
            label="Successful updates",
        )

        ax.bar(
            self.epochs,
            skipped,
            bottom=successful,
            width=0.65,
            color=COLORS["skipped"],
            label="Skipped updates",
        )

        self.configure_axis(
            ax,
            "Optimizer Updates",
            "Update Count",
        )

        ax.yaxis.set_major_locator(
            MaxNLocator(integer=True)
        )

        ax.legend(fontsize=8)

    def draw_update_efficiency(self, ax):

        efficiency = (
            self.calculate_update_efficiency()
        )

        ax.plot(
            self.epochs,
            efficiency,
            color=COLORS["successful"],
            marker="o",
            linewidth=2,
            label="Successful update percentage",
        )

        ax.axhline(
            100,
            color="gray",
            linestyle="--",
            alpha=0.6,
            label="100% successful",
        )

        self.configure_axis(
            ax,
            "Optimizer Update Efficiency",
            "Successful Updates (%)",
        )

        ax.set_ylim(0, 105)

        ax.legend(fontsize=8)

    def draw_global_steps(self, ax):

        steps = self.metrics[
            "global_step"
        ].to_numpy(dtype=int)

        ax.plot(
            np.insert(self.epochs, 0, 0),
            np.insert(steps, 0, 0),
            color=COLORS["progress"],
            marker="o",
            linewidth=2,
            label="Cumulative successful updates",
        )

        self.configure_axis(
            ax,
            "Global Optimization Progress",
            "Global Optimizer Step",
        )

        ax.set_xlim(
            0,
            self.epochs[-1] + 0.5,
        )

        ax.set_ylim(bottom=0)

        ax.legend(fontsize=8)

    def draw_skipped_updates(self, ax):

        skipped = self.metrics[
            "skipped_updates"
        ].to_numpy(dtype=int)

        ax.bar(
            self.epochs,
            skipped,
            color=COLORS["skipped"],
            width=0.65,
            label="Skipped updates",
        )

        self.configure_axis(
            ax,
            "Skipped Optimizer Updates",
            "Skipped Update Count",
        )

        ax.set_ylim(
            0,
            max(1, int(skipped.max()) * 1.15),
        )

        ax.yaxis.set_major_locator(
            MaxNLocator(integer=True)
        )

        ax.legend(fontsize=8)

    def generate_individual_plots(self):

        plots = (
            (
                self.draw_learning_rate,
                "01_learning_rate.png",
            ),
            (
                self.draw_gradient_norm,
                "02_gradient_norm.png",
            ),
            (
                self.draw_optimizer_updates,
                "03_optimizer_updates.png",
            ),
            (
                self.draw_update_efficiency,
                "04_update_efficiency.png",
            ),
            (
                self.draw_global_steps,
                "05_global_steps.png",
            ),
            (
                self.draw_skipped_updates,
                "06_skipped_updates.png",
            ),
        )

        for draw_function, filename in plots:

            fig, ax = plt.subplots(
                figsize=(10, 5),
            )

            try:

                draw_function(ax)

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

            self.draw_learning_rate(
                axes[0, 0]
            )

            self.draw_gradient_norm(
                axes[0, 1]
            )

            self.draw_optimizer_updates(
                axes[1, 0]
            )

            self.draw_update_efficiency(
                axes[1, 1]
            )

            self.draw_global_steps(
                axes[2, 0]
            )

            self.draw_skipped_updates(
                axes[2, 1]
            )

            status = self.metadata.get(
                "status",
                "unknown",
            )

            optimizer = self.config.get(
                "optimizer",
                "unknown",
            )

            precision = self.config.get(
                "precision",
                "unknown",
            )

            fig.suptitle(
                "TITAN - Optimization Dashboard\n"
                f"{self.model_name} | "
                f"{optimizer.upper()} | "
                f"{precision.upper()} | "
                f"{len(self.epochs)}/"
                f"{self.planned_epochs} epochs | "
                f"{status}",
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
                "optimization_dashboard.png",
            )

        finally:

            plt.close(fig)

    def build_diagnostics(self):

        diagnostics = []

        gradients = self.metrics[
            "mean_gradient_norm"
        ].to_numpy(dtype=float)

        skipped = int(
            self.metrics[
                "skipped_updates"
            ].sum()
        )

        successful = int(
            self.metrics[
                "successful_updates"
            ].sum()
        )

        attempted = successful + skipped

        if skipped == 0 and successful > 0:

            diagnostics.append({
                "severity": "info",
                "category": "optimizer_updates",
                "message": (
                    "No skipped optimizer updates "
                    "in the recorded epochs."
                ),
            })

        elif skipped > 0:

            diagnostics.append({
                "severity": "warning",
                "category": "optimizer_updates",
                "message": (
                    f"{skipped} optimizer updates "
                    "were skipped. Inspect precision "
                    "and numerical stability."
                ),
            })

        if attempted == 0:

            diagnostics.append({
                "severity": "warning",
                "category": "optimizer_updates",
                "message": (
                    "No attempted optimizer updates "
                    "were recorded."
                ),
            })

        if self.gradient_clip_norm > 0:

            above_threshold = int(
                np.sum(
                    gradients
                    > self.gradient_clip_norm
                )
            )

            if above_threshold > 0:

                diagnostics.append({
                    "severity": "info",
                    "category": "gradient_clipping",
                    "message": (
                        f"{above_threshold} epoch(s) "
                        "have a mean gradient norm "
                        "above the clipping threshold. "
                        "This does not establish "
                        "exploding gradients."
                    ),
                })

        if len(self.epochs) < 3:

            diagnostics.append({
                "severity": "info",
                "category": "trend_analysis",
                "message": (
                    "Fewer than three completed "
                    "epochs are available. "
                    "Optimization trends cannot "
                    "be assessed reliably."
                ),
            })

        if self.epochs[-1] <= self.warmup_epochs:

            diagnostics.append({
                "severity": "info",
                "category": "learning_rate",
                "message": (
                    "Recorded epochs are within "
                    "the planned warmup period. "
                    "Full cosine decay behaviour "
                    "has not yet been observed."
                ),
            })

        return diagnostics

    def generate_summary(self):

        rates = self.metrics[
            "learning_rate"
        ].to_numpy(dtype=float)

        gradients = self.metrics[
            "mean_gradient_norm"
        ].to_numpy(dtype=float)

        successful = int(
            self.metrics[
                "successful_updates"
            ].sum()
        )

        skipped = int(
            self.metrics[
                "skipped_updates"
            ].sum()
        )

        attempted = successful + skipped

        efficiency = (
            successful / attempted * 100
            if attempted > 0
            else None
        )

        above_threshold = (
            int(
                np.sum(
                    gradients
                    > self.gradient_clip_norm
                )
            )
            if self.gradient_clip_norm > 0
            else None
        )

        summary = {
            "experiment_id": self.experiment_id,
            "model_name": self.model_name,

            "status": self.metadata.get(
                "status",
                "unknown",
            ),

            "optimizer": self.config.get(
                "optimizer",
                "unknown",
            ),

            "scheduler": self.config.get(
                "scheduler",
                "unknown",
            ),

            "precision": self.config.get(
                "precision",
                "unknown",
            ),

            "completed_epochs": len(self.epochs),

            "planned_epochs": self.planned_epochs,

            "warmup_epochs": self.warmup_epochs,

            "learning_rate": {
                "configured_base": self.config.get(
                    "learning_rate"
                ),
                "first_recorded": float(rates[0]),
                "latest_recorded": float(rates[-1]),
                "minimum_recorded": float(rates.min()),
                "maximum_recorded": float(rates.max()),
            },

            "gradient_analysis": {
                "clipping_threshold":
                    self.gradient_clip_norm,

                "first_epoch_mean_norm":
                    float(gradients[0]),

                "latest_epoch_mean_norm":
                    float(gradients[-1]),

                "mean_of_epoch_mean_norms":
                    float(gradients.mean()),

                "maximum_epoch_mean_norm":
                    float(gradients.max()),

                "epochs_mean_above_clip_threshold":
                    above_threshold,
            },

            "optimizer_updates": {
                "attempted": attempted,
                "successful": successful,
                "skipped": skipped,
                "success_percentage": efficiency,
                "global_step": int(
                    self.metrics[
                        "global_step"
                    ].iloc[-1]
                ),
            },

            "diagnostics": self.build_diagnostics(),

            "generated_plots": len(
                self.generated_files
            ),

            "generated_files": self.generated_files,

            "notes": [
                "Recorded learning rates represent "
                "the next-update rate at epoch end.",

                "Gradient norms are epoch-level means "
                "of pre-clipping gradient norms.",

                "Epoch means cannot reveal every "
                "individual gradient spike.",

                "Update efficiency is the percentage "
                "of attempted updates that succeeded, "
                "not computational efficiency.",

                "Incomplete experiments cannot "
                "establish final convergence.",
            ],
        }

        path = (
            self.output_dir
            / "optimization_summary.json"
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
        print("TITAN - OPTIMIZATION ANALYTICS")
        print("=" * 65)

        print(
            f"Experiment : {self.experiment_id}"
        )

        print(
            f"Model      : {self.model_name}"
        )

        print(
            f"Epochs     : {len(self.epochs)}"
            f"/{self.planned_epochs}"
        )

        print("\nGenerating optimization plots...\n")

        self.generate_individual_plots()
        self.generate_dashboard()

        summary = self.generate_summary()

        updates = summary["optimizer_updates"]

        print("\n" + "=" * 65)
        print("OPTIMIZATION SUMMARY")
        print("=" * 65)

        print(
            f"Successful updates : "
            f"{updates['successful']}"
        )

        print(
            f"Skipped updates    : "
            f"{updates['skipped']}"
        )

        efficiency = updates["success_percentage"]

        if efficiency is not None:

            print(
                f"Update efficiency  : "
                f"{efficiency:.4f}%"
            )

        else:

            print(
                "Update efficiency  : N/A"
            )

        print(
            f"Global step        : "
            f"{updates['global_step']}"
        )

        print("\nDiagnostics:")

        for item in summary["diagnostics"]:

            print(
                f"[{item['severity'].upper()}] "
                f"{item['message']}"
            )

        print("\n" + "=" * 65)
        print("OPTIMIZATION ANALYSIS COMPLETED")
        print("=" * 65)

        print(
            f"Generated plots: "
            f"{summary['generated_plots']}"
        )

        print(
            f"Output directory:\n"
            f"{self.output_dir}"
        )

        return summary


def main():

    parser = argparse.ArgumentParser(
        description=(
            "TITAN Learning Rate, Gradient "
            "and Optimization Analysis"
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

    analyzer = OptimizationAnalyzer(
        experiment_dir=experiment_dir,
        output_root=args.output,
        dpi=args.dpi,
    )

    analyzer.run()


if __name__ == "__main__":
    main()
