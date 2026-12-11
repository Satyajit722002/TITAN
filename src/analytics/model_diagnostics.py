
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, asdict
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

TRAIN_COLOR = "#2563EB"
VALIDATION_COLOR = "#F97316"
WARNING_COLOR = "#DC2626"
SUCCESS_COLOR = "#16A34A"
GAP_COLOR = "#9333EA"


@dataclass(frozen=True)
class DiagnosticConfig:

    minimum_epochs: int = 10

    observation_window: int = 5

    generalization_gap_pp: float = 10.0

    significant_accuracy_change_pp: float = 1.0

    plateau_accuracy_tolerance_pp: float = 0.5

    plateau_loss_tolerance_pct: float = 2.0

    loss_deterioration_pct: float = 5.0

    instability_threshold_pp: float = 2.0

    training_accuracy_target: float | None = None

    def validate(self):

        if self.observation_window < 3:
            raise ValueError(
                "Observation window must be at least 3."
            )

        if self.minimum_epochs < self.observation_window:
            raise ValueError(
                "Minimum epochs must be greater than "
                "or equal to the observation window."
            )

        thresholds = (
            self.generalization_gap_pp,
            self.significant_accuracy_change_pp,
            self.plateau_accuracy_tolerance_pp,
            self.plateau_loss_tolerance_pct,
            self.loss_deterioration_pct,
            self.instability_threshold_pp,
        )

        if any(
            not np.isfinite(value) or value <= 0
            for value in thresholds
        ):
            raise ValueError(
                "Diagnostic thresholds must be "
                "finite and positive."
            )

        if self.training_accuracy_target is not None:

            if not (
                0 < self.training_accuracy_target <= 100
            ):
                raise ValueError(
                    "Training accuracy target must "
                    "be between 0 and 100."
                )


class ModelDiagnostics:

    def __init__(
        self,
        experiment_dir,
        output_root=ANALYTICS_ROOT,
        diagnostic_config=None,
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

        self.settings = (
            diagnostic_config
            or DiagnosticConfig()
        )

        self.settings.validate()

        if dpi <= 0:
            raise ValueError("DPI must be positive.")

        self.dpi = dpi

        self.output_dir = (
            Path(output_root)
            / self.experiment_id
            / "model_diagnostics"
        )

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.generated_files = []

        self.epochs = self.metrics[
            "epoch"
        ].to_numpy(dtype=int)

        self.train_accuracy = self.metrics[
            "train_top1_accuracy"
        ].to_numpy(dtype=float)

        self.val_accuracy = self.metrics[
            "val_top1_accuracy"
        ].to_numpy(dtype=float)

        self.train_loss = self.metrics[
            "train_loss"
        ].to_numpy(dtype=float)

        self.val_loss = self.metrics[
            "val_loss"
        ].to_numpy(dtype=float)

        self.generalization_gap = (
            self.train_accuracy
            - self.val_accuracy
        )

        self.completed_epochs = len(self.epochs)

        self.planned_epochs = int(
            self.config.get(
                "epochs",
                self.completed_epochs,
            )
        )

        self.warmup_epochs = int(
            self.config.get(
                "warmup_epochs",
                0,
            )
        )

        self.best_index = int(
            np.argmax(self.val_accuracy)
        )

        self.best_epoch = int(
            self.epochs[self.best_index]
        )

        self.best_accuracy = float(
            self.val_accuracy[self.best_index]
        )

    @staticmethod
    def calculate_slope(values):

        values = np.asarray(
            values,
            dtype=float,
        )

        if len(values) < 2:
            return None

        x = np.arange(
            len(values),
            dtype=float,
        )

        slope = np.polyfit(
            x,
            values,
            deg=1,
        )[0]

        return float(slope)

    @staticmethod
    def percentage_change(first, last):

        if abs(first) < 1e-12:
            return None

        return float(
            (last - first)
            / abs(first)
            * 100
        )

    def calculate_trends(self):

        window = min(
            self.settings.observation_window,
            self.completed_epochs,
        )

        train_acc = self.train_accuracy[-window:]
        val_acc = self.val_accuracy[-window:]

        train_loss = self.train_loss[-window:]
        val_loss = self.val_loss[-window:]

        gap = self.generalization_gap[-window:]

        train_acc_slope = self.calculate_slope(
            train_acc
        )

        val_acc_slope = self.calculate_slope(
            val_acc
        )

        # Measure instability around the fitted
        # validation accuracy trend.

        instability = None

        if window >= 3:

            x = np.arange(
                window,
                dtype=float,
            )

            coefficients = np.polyfit(
                x,
                val_acc,
                deg=1,
            )

            fitted = np.polyval(
                coefficients,
                x,
            )

            residuals = val_acc - fitted

            instability = float(
                np.sqrt(
                    np.mean(residuals ** 2)
                )
            )

        return {
            "observation_window": window,

            "training_accuracy_change_pp":
                float(train_acc[-1] - train_acc[0]),

            "validation_accuracy_change_pp":
                float(val_acc[-1] - val_acc[0]),

            "training_accuracy_slope_pp_per_epoch":
                train_acc_slope,

            "validation_accuracy_slope_pp_per_epoch":
                val_acc_slope,

            "training_loss_change_pct":
                self.percentage_change(
                    train_loss[0],
                    train_loss[-1],
                ),

            "validation_loss_change_pct":
                self.percentage_change(
                    val_loss[0],
                    val_loss[-1],
                ),

            "training_loss_slope":
                self.calculate_slope(train_loss),

            "validation_loss_slope":
                self.calculate_slope(val_loss),

            "mean_generalization_gap_pp":
                float(gap.mean()),

            "latest_generalization_gap_pp":
                float(gap[-1]),

            "generalization_gap_change_pp":
                float(gap[-1] - gap[0]),

            "validation_accuracy_range_pp":
                float(np.ptp(val_acc)),

            "validation_instability_pp":
                instability,

            "epochs_since_best":
                int(
                    self.epochs[-1]
                    - self.best_epoch
                ),

            "validation_accuracy_drop_from_best_pp":
                float(
                    self.best_accuracy
                    - self.val_accuracy[-1]
                ),
        }

    def sufficient_evidence(self):

        enough_epochs = (
            self.completed_epochs
            >= self.settings.minimum_epochs
        )

        enough_post_warmup = (
            self.completed_epochs
            - self.warmup_epochs
            >= self.settings.observation_window
        )

        return (
            enough_epochs
            and enough_post_warmup
        )

    @staticmethod
    def diagnostic(
        category,
        severity,
        message,
        recommendation,
    ):

        return {
            "category": category,
            "severity": severity,
            "message": message,
            "recommendation": recommendation,
        }

    def evaluate_overfitting(self, trends):

        settings = self.settings

        training_improving = (
            trends["training_accuracy_change_pp"]
            >= settings.significant_accuracy_change_pp
        )

        validation_stagnating = (
            trends["validation_accuracy_change_pp"]
            <= settings.plateau_accuracy_tolerance_pp
        )

        large_gap = (
            trends["mean_generalization_gap_pp"]
            >= settings.generalization_gap_pp
        )

        widening_gap = (
            trends["generalization_gap_change_pp"]
            >= settings.significant_accuracy_change_pp
        )

        validation_loss_change = trends[
            "validation_loss_change_pct"
        ]

        loss_deteriorating = (
            validation_loss_change is not None
            and validation_loss_change
            >= settings.loss_deterioration_pct
        )

        if (
            training_improving
            and validation_stagnating
            and (large_gap or widening_gap)
        ):

            return self.diagnostic(
                "potential_overfitting",
                "warning",
                "Training accuracy is improving "
                "while validation accuracy is "
                "stagnating or deteriorating.",
                "Inspect augmentation, regularization, "
                "weight decay and early stopping.",
            )

        if (
            trends["training_loss_slope"] < 0
            and loss_deteriorating
            and (large_gap or widening_gap)
        ):

            return self.diagnostic(
                "potential_overfitting",
                "warning",
                "Training loss is decreasing while "
                "validation loss is deteriorating.",
                "Inspect validation behaviour and "
                "the best saved checkpoint.",
            )

        if large_gap:

            return self.diagnostic(
                "large_generalization_gap",
                "info",
                "A substantial training-validation "
                "accuracy gap is present.",
                "Investigate the gap alongside "
                "augmentation and learning trends. "
                "A gap alone does not prove overfitting.",
            )

        return None

    def evaluate_underfitting(self, trends):

        target = (
            self.settings.training_accuracy_target
        )

        if target is None:
            return None

        recent_train = self.train_accuracy[
            -self.settings.observation_window:
        ]

        recent_val = self.val_accuracy[
            -self.settings.observation_window:
        ]

        below_target = (
            recent_train.mean() < target
            and recent_val.mean() < target
        )

        limited_progress = (
            abs(
                trends["training_accuracy_change_pp"]
            )
            <= self.settings.plateau_accuracy_tolerance_pp

            and abs(
                trends["validation_accuracy_change_pp"]
            )
            <= self.settings.plateau_accuracy_tolerance_pp
        )

        small_gap = (
            abs(
                trends["mean_generalization_gap_pp"]
            )
            < self.settings.generalization_gap_pp
        )

        if (
            below_target
            and limited_progress
            and small_gap
        ):

            return self.diagnostic(
                "potential_underfitting",
                "warning",
                "Training and validation accuracy "
                "remain below the supplied target "
                "with limited recent improvement.",
                "Inspect model capacity, learning rate, "
                "training duration and regularization.",
            )

        return None

    def evaluate_plateau(self, trends):

        window = self.settings.observation_window

        recent_loss = self.val_loss[-window:]

        mean_loss = float(
            np.mean(recent_loss)
        )

        loss_range_pct = (
            float(np.ptp(recent_loss))
            / max(abs(mean_loss), 1e-12)
            * 100
        )

        accuracy_stable = (
            trends["validation_accuracy_range_pp"]
            <= self.settings.plateau_accuracy_tolerance_pp
        )

        loss_stable = (
            loss_range_pct
            <= self.settings.plateau_loss_tolerance_pct
        )

        if accuracy_stable and loss_stable:

            return self.diagnostic(
                "validation_plateau",
                "info",
                "Validation accuracy and loss show "
                "limited variation across the "
                "recent observation window.",
                "Review the learning rate schedule "
                "and early stopping criteria. "
                "A plateau does not prove convergence.",
            )

        return None

    def evaluate_instability(self, trends):

        instability = trends[
            "validation_instability_pp"
        ]

        if instability is None:
            return None

        if (
            instability
            >= self.settings.instability_threshold_pp
        ):

            return self.diagnostic(
                "validation_instability",
                "warning",
                "Validation accuracy fluctuates "
                "substantially around its fitted trend.",
                "Inspect learning rate, gradient norms, "
                "validation data and numerical stability.",
            )

        return None

    def evaluate_healthy_learning(self, trends):

        threshold = (
            self.settings.significant_accuracy_change_pp
        )

        if (
            trends["training_accuracy_change_pp"]
            >= threshold

            and trends["validation_accuracy_change_pp"]
            >= threshold

            and trends["validation_loss_slope"] < 0

            and trends["mean_generalization_gap_pp"]
            < self.settings.generalization_gap_pp

            and trends["generalization_gap_change_pp"]
            < threshold
        ):

            return self.diagnostic(
                "healthy_learning_signal",
                "info",
                "Training and validation accuracy "
                "are improving with decreasing "
                "validation loss.",
                "Continue monitoring the learning "
                "curves and validation performance.",
            )

        return None

    def diagnose(self, trends):

        findings = []

        if not self.sufficient_evidence():

            findings.append(
                self.diagnostic(
                    "insufficient_evidence",
                    "info",
                    "Not enough completed post-warmup "
                    "epochs for reliable trend-based "
                    "diagnostics.",
                    "Collect more completed epochs "
                    "before assessing learning behaviour.",
                )
            )

            return findings

        evaluators = (
            self.evaluate_overfitting,
            self.evaluate_underfitting,
            self.evaluate_plateau,
            self.evaluate_instability,
        )

        for evaluator in evaluators:

            result = evaluator(trends)

            if result is not None:
                findings.append(result)

        has_warning = any(
            item["severity"] == "warning"
            for item in findings
        )

        if not has_warning:

            healthy = (
                self.evaluate_healthy_learning(trends)
            )

            if healthy is not None:
                findings.append(healthy)

        if not findings:

            findings.append(
                self.diagnostic(
                    "no_rule_triggered",
                    "info",
                    "No configured diagnostic rule "
                    "was triggered.",
                    "Continue monitoring. This does "
                    "not guarantee healthy convergence.",
                )
            )

        return findings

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

        if self.completed_epochs == 1:
            ax.set_xticks(self.epochs)

    def mark_observation_window(self, ax):

        window = min(
            self.settings.observation_window,
            self.completed_epochs,
        )

        ax.axvspan(
            self.epochs[-window] - 0.5,
            self.epochs[-1] + 0.5,
            color="#94A3B8",
            alpha=0.12,
            label="Observation window",
        )

    def draw_accuracy_diagnostics(self, ax):

        ax.plot(
            self.epochs,
            self.train_accuracy,
            color=TRAIN_COLOR,
            marker="o",
            label="Training accuracy",
        )

        ax.plot(
            self.epochs,
            self.val_accuracy,
            color=VALIDATION_COLOR,
            marker="s",
            label="Validation accuracy",
        )

        ax.axvline(
            self.best_epoch,
            color=SUCCESS_COLOR,
            linestyle="--",
            label=f"Best epoch: {self.best_epoch}",
        )

        target = (
            self.settings.training_accuracy_target
        )

        if target is not None:

            ax.axhline(
                target,
                color=WARNING_COLOR,
                linestyle=":",
                label="Supplied accuracy target",
            )

        self.mark_observation_window(ax)

        self.configure_axis(
            ax,
            "Accuracy Behaviour",
            "Accuracy (%)",
        )

        ax.set_ylim(0, 100)
        ax.legend(fontsize=8)

    def draw_loss_diagnostics(self, ax):

        ax.plot(
            self.epochs,
            self.train_loss,
            color=TRAIN_COLOR,
            marker="o",
            label="Training loss",
        )

        ax.plot(
            self.epochs,
            self.val_loss,
            color=VALIDATION_COLOR,
            marker="s",
            label="Validation loss",
        )

        self.mark_observation_window(ax)

        self.configure_axis(
            ax,
            "Loss Behaviour",
            "Cross-Entropy Loss",
        )

        ax.set_ylim(bottom=0)
        ax.legend(fontsize=8)

    def draw_generalization_gap(self, ax):

        ax.plot(
            self.epochs,
            self.generalization_gap,
            color=GAP_COLOR,
            marker="o",
            label="Train - Validation",
        )

        ax.axhline(
            self.settings.generalization_gap_pp,
            color=WARNING_COLOR,
            linestyle="--",
            label="Configured warning threshold",
        )

        ax.axhline(
            0,
            color="gray",
            linestyle=":",
        )

        self.mark_observation_window(ax)

        self.configure_axis(
            ax,
            "Generalization Gap",
            "Percentage Points",
        )

        ax.legend(fontsize=8)

    def draw_validation_improvement(self, ax):

        if self.completed_epochs < 2:

            ax.set_title(
                "Epoch-to-Epoch Improvement"
            )

            ax.text(
                0.5,
                0.5,
                "At least two epochs required",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )

            ax.set_axis_off()

            return

        changes = np.diff(self.val_accuracy)

        colors = np.where(
            changes >= 0,
            SUCCESS_COLOR,
            WARNING_COLOR,
        )

        ax.bar(
            self.epochs[1:],
            changes,
            color=colors,
            width=0.65,
        )

        ax.axhline(
            0,
            color="gray",
            linestyle="--",
        )

        self.configure_axis(
            ax,
            "Validation Accuracy Improvement",
            "Change (Percentage Points)",
        )

    def draw_best_accuracy_distance(self, ax):

        best_so_far = np.maximum.accumulate(
            self.val_accuracy
        )

        distance = (
            best_so_far - self.val_accuracy
        )

        ax.plot(
            self.epochs,
            distance,
            color=WARNING_COLOR,
            marker="o",
            label="Distance from best-so-far accuracy",
        )

        self.configure_axis(
            ax,
            "Validation Performance Drawdown",
            "Percentage Points",
        )

        ax.set_ylim(bottom=0)
        ax.legend(fontsize=8)

    def draw_rolling_accuracy(self, ax):

        window = self.settings.observation_window

        rolling = pd.Series(
            self.val_accuracy
        ).rolling(
            window=window,
            min_periods=window,
        ).mean()

        ax.plot(
            self.epochs,
            self.val_accuracy,
            color=VALIDATION_COLOR,
            marker="o",
            alpha=0.6,
            label="Validation accuracy",
        )

        if rolling.notna().any():

            ax.plot(
                self.epochs,
                rolling,
                color=TRAIN_COLOR,
                linewidth=2,
                label=f"{window}-epoch rolling mean",
            )

        else:

            ax.text(
                0.5,
                0.1,
                "Insufficient epochs for rolling mean",
                ha="center",
                transform=ax.transAxes,
                fontsize=9,
            )

        self.configure_axis(
            ax,
            "Smoothed Validation Trend",
            "Accuracy (%)",
        )

        ax.set_ylim(0, 100)
        ax.legend(fontsize=8)

    def save_figure(self, fig, filename):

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

    def generate_dashboard(self, findings):

        fig, axes = plt.subplots(
            nrows=3,
            ncols=2,
            figsize=(16, 15),
        )

        try:

            self.draw_accuracy_diagnostics(
                axes[0, 0]
            )

            self.draw_loss_diagnostics(
                axes[0, 1]
            )

            self.draw_generalization_gap(
                axes[1, 0]
            )

            self.draw_validation_improvement(
                axes[1, 1]
            )

            self.draw_best_accuracy_distance(
                axes[2, 0]
            )

            self.draw_rolling_accuracy(
                axes[2, 1]
            )

            categories = ", ".join(
                item["category"].replace("_", " ")
                for item in findings
            )

            fig.suptitle(
                "TITAN - Model Diagnostics Dashboard\n"
                f"{self.model_name} | "
                f"{self.completed_epochs}/"
                f"{self.planned_epochs} epochs",
                fontsize=18,
                fontweight="bold",
            )

            fig.text(
                0.5,
                0.025,
                f"Findings: {categories}",
                ha="center",
                fontsize=10,
                wrap=True,
            )

            fig.text(
                0.5,
                0.01,
                f"Experiment: {self.experiment_id}",
                ha="center",
                fontsize=8,
            )

            fig.tight_layout(
                rect=(0, 0.05, 1, 0.94)
            )

            return self.save_figure(
                fig,
                "model_diagnostics_dashboard.png",
            )

        finally:

            plt.close(fig)

    def generate_summary(
        self,
        trends,
        findings,
    ):

        warning_count = sum(
            item["severity"] == "warning"
            for item in findings
        )

        summary = {
            "experiment_id": self.experiment_id,

            "model_name": self.model_name,

            "experiment_status":
                self.metadata.get(
                    "status",
                    "unknown",
                ),

            "completed_epochs":
                self.completed_epochs,

            "planned_epochs":
                self.planned_epochs,

            "warmup_epochs":
                self.warmup_epochs,

            "sufficient_evidence":
                self.sufficient_evidence(),

            "best_epoch":
                self.best_epoch,

            "best_validation_accuracy":
                self.best_accuracy,

            "latest_training_accuracy":
                float(self.train_accuracy[-1]),

            "latest_validation_accuracy":
                float(self.val_accuracy[-1]),

            "latest_training_loss":
                float(self.train_loss[-1]),

            "latest_validation_loss":
                float(self.val_loss[-1]),

            "diagnostic_configuration":
                asdict(self.settings),

            "underfitting_rule_enabled":
                self.settings.training_accuracy_target
                is not None,

            "recent_trends":
                trends,

            "warning_count":
                warning_count,

            "findings":
                findings,

            "generated_files":
                self.generated_files,

            "notes": [
                "Diagnostic rules are configurable "
                "heuristics, not definitive conclusions.",

                "Training and validation loss may "
                "use different label smoothing.",

                "Training accuracy is measured while "
                "the model is being updated and "
                "may include data augmentation.",

                "A generalization gap alone does "
                "not establish overfitting.",

                "Underfitting detection requires "
                "an explicitly supplied accuracy target.",

                "A validation plateau does not "
                "prove mathematical convergence.",

                "Incomplete experiments cannot "
                "establish final model performance.",

                "The engine does not modify model "
                "weights or training hyperparameters.",
            ],
        }

        path = (
            self.output_dir
            / "model_diagnostics_summary.json"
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
        print("TITAN - AUTOMATED MODEL DIAGNOSTICS")
        print("=" * 65)

        print(
            f"Experiment : {self.experiment_id}"
        )

        print(
            f"Model      : {self.model_name}"
        )

        print(
            f"Epochs     : "
            f"{self.completed_epochs}/"
            f"{self.planned_epochs}"
        )

        trends = self.calculate_trends()

        findings = self.diagnose(trends)

        self.generate_dashboard(findings)

        summary = self.generate_summary(
            trends,
            findings,
        )

        print("\n" + "=" * 65)
        print("DIAGNOSTIC FINDINGS")
        print("=" * 65)

        for item in findings:

            print(
                f"\n[{item['severity'].upper()}] "
                f"{item['category']}"
            )

            print(item["message"])

            print(
                "Recommendation: "
                + item["recommendation"]
            )

        print(
            f"\nWarnings: "
            f"{summary['warning_count']}"
        )

        print("\n" + "=" * 65)
        print("MODEL DIAGNOSTICS COMPLETED")
        print("=" * 65)

        print(
            f"Output directory:\n"
            f"{self.output_dir}"
        )

        return summary


def main():

    parser = argparse.ArgumentParser(
        description=(
            "TITAN Automated Model Diagnostics"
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
        "--minimum-epochs",
        type=int,
        default=10,
    )

    parser.add_argument(
        "--window",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--gap-threshold",
        type=float,
        default=10.0,
    )

    parser.add_argument(
        "--training-accuracy-target",
        type=float,
        default=None,
    )

    parser.add_argument(
        "--dpi",
        type=int,
        default=200,
    )

    args = parser.parse_args()

    settings = DiagnosticConfig(
        minimum_epochs=args.minimum_epochs,
        observation_window=args.window,
        generalization_gap_pp=args.gap_threshold,
        training_accuracy_target=(
            args.training_accuracy_target
        ),
    )

    settings.validate()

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

    analyzer = ModelDiagnostics(
        experiment_dir=experiment_dir,
        output_root=args.output,
        diagnostic_config=settings,
        dpi=args.dpi,
    )

    analyzer.run()


if __name__ == "__main__":
    main()
