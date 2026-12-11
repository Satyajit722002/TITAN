
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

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


class ClassificationAnalyzer:

    def __init__(
        self,
        experiment_dir,
        output_root=ANALYTICS_ROOT,
        dpi=200,
        epoch=None,
    ):

        self.reader = ExperimentReader(
            experiment_dir
        )

        self.experiment_dir = Path(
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

        self.num_classes = int(
            self.config.get("num_classes", 100)
        )

        if self.num_classes < 2:
            raise ValueError(
                "At least two classes are required."
            )

        if dpi <= 0:
            raise ValueError(
                "DPI must be positive."
            )

        self.dpi = dpi

        self.best_epoch = int(
            self.metrics.loc[
                self.metrics[
                    "val_top1_accuracy"
                ].idxmax(),
                "epoch",
            ]
        )

        self.selected_epoch = (
            self.best_epoch
            if epoch is None
            else int(epoch)
        )

        if self.selected_epoch not in set(
            self.metrics["epoch"]
        ):
            raise ValueError(
                "Selected epoch is not recorded."
            )

        self.output_dir = (
            Path(output_root)
            / self.experiment_id
            / "classification"
            / f"epoch_{self.selected_epoch:04d}"
        )

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.generated_files = []

        self.class_names = (
            self.load_class_names()
        )

        self.matrix, self.source_file = (
            self.load_confusion_matrix()
        )

        self.normalized_matrix = (
            self.normalize_confusion_matrix()
        )

        self.class_metrics = (
            self.calculate_class_metrics()
        )

    def load_class_names(self):

        manifest = (
            self.experiment_dir
            / "data_manifest.json"
        )

        if manifest.exists():

            with manifest.open(
                "r",
                encoding="utf-8-sig",
            ) as file:

                payload = json.load(file)

            names = payload.get("class_names")

            if (
                isinstance(names, list)
                and len(names) == self.num_classes
                and all(
                    isinstance(name, str)
                    and name.strip()
                    for name in names
                )
                and len(set(names)) == self.num_classes
            ):
                return names

        return [
            f"class_{index:03d}"
            for index in range(self.num_classes)
        ]

    @staticmethod
    def extract_epoch(path):

        for part in reversed(path.parts):

            match = re.search(
                r"epoch[_\-\s]*(\d+)",
                part,
                flags=re.IGNORECASE,
            )

            if match:
                return int(match.group(1))

        return None

    def discover_matrix_files(self):

        validation_dir = (
            self.experiment_dir
            / "validation"
        )

        if not validation_dir.exists():

            raise FileNotFoundError(
                f"Validation directory not found: "
                f"{validation_dir}"
            )

        candidates = []

        for path in validation_dir.rglob("*"):

            if not path.is_file():
                continue

            if path.suffix.lower() not in (
                ".csv",
                ".json",
            ):
                continue

            if "confusion" not in path.name.lower():
                continue

            if "normalized" in path.name.lower():
                continue

            if self.extract_epoch(
                path.relative_to(validation_dir)
            ) == self.selected_epoch:

                candidates.append(path)

        return sorted(candidates)

    def validate_matrix(self, matrix):

        matrix = np.asarray(
            matrix,
            dtype=np.float64,
        )

        expected_shape = (
            self.num_classes,
            self.num_classes,
        )

        if matrix.shape != expected_shape:

            raise ValueError(
                f"Expected matrix shape "
                f"{expected_shape}, "
                f"received {matrix.shape}."
            )

        if not np.isfinite(matrix).all():
            raise ValueError(
                "Confusion matrix contains "
                "non-finite values."
            )

        if (matrix < 0).any():
            raise ValueError(
                "Confusion matrix contains "
                "negative counts."
            )

        if not np.equal(
            matrix,
            np.floor(matrix),
        ).all():

            raise ValueError(
                "Confusion matrix must contain "
                "integer sample counts."
            )

        if matrix.sum() <= 0:
            raise ValueError(
                "Confusion matrix is empty."
            )

        return matrix.astype(np.int64)

    def read_matrix_file(self, path):

        if path.suffix.lower() == ".json":

            with path.open(
                "r",
                encoding="utf-8-sig",
            ) as file:

                payload = json.load(file)

            if isinstance(payload, dict):

                payload = payload.get(
                    "confusion_matrix"
                )

            if payload is None:
                raise ValueError(
                    "Confusion matrix missing in JSON."
                )

            return self.validate_matrix(payload)

        # Support CSV matrices with or without
        # row labels and column headers.

        formats = (
            {"header": 0, "index_col": 0},
            {"header": None},
            {"header": 0},
            {"header": None, "index_col": 0},
        )

        for options in formats:

            try:

                frame = pd.read_csv(
                    path,
                    **options,
                )

                numeric = frame.apply(
                    pd.to_numeric,
                    errors="raise",
                )

                return self.validate_matrix(
                    numeric.to_numpy()
                )

            except (
                ValueError,
                TypeError,
                pd.errors.ParserError,
            ):

                continue

        raise ValueError(
            f"Unsupported confusion matrix "
            f"CSV format: {path}"
        )

    def validate_against_epoch(self, matrix):

        record = self.metrics.loc[
            self.metrics["epoch"]
            == self.selected_epoch
        ].iloc[0]

        total = int(matrix.sum())

        accuracy = float(
            np.trace(matrix) / total * 100
        )

        expected_accuracy = float(
            record["val_top1_accuracy"]
        )

        if not np.isclose(
            accuracy,
            expected_accuracy,
            atol=0.02,
            rtol=0,
        ):

            raise ValueError(
                "Confusion matrix accuracy does "
                "not match recorded validation "
                "accuracy."
            )

        if (
            "val_samples" in record.index
            and pd.notna(record["val_samples"])
        ):

            expected_samples = int(
                record["val_samples"]
            )

            if total != expected_samples:

                raise ValueError(
                    "Confusion matrix sample count "
                    "does not match recorded "
                    "validation sample count."
                )

    def load_confusion_matrix(self):

        candidates = self.discover_matrix_files()

        errors = []

        for path in candidates:

            try:

                matrix = self.read_matrix_file(
                    path
                )

                self.validate_against_epoch(
                    matrix
                )

                return matrix, path

            except (
                ValueError,
                TypeError,
                OSError,
            ) as error:

                errors.append(
                    f"{path.name}: {error}"
                )

        # Fallback: validation report JSON files
        # containing an embedded confusion matrix.

        validation_dir = (
            self.experiment_dir
            / "validation"
        )

        for path in sorted(
            validation_dir.rglob("*.json")
        ):

            try:

                with path.open(
                    "r",
                    encoding="utf-8-sig",
                ) as file:

                    payload = json.load(file)

                if not isinstance(payload, dict):
                    continue

                report_epoch = payload.get(
                    "epoch",
                    self.extract_epoch(
                        path.relative_to(
                            validation_dir
                        )
                    ),
                )

                if report_epoch is None:
                    continue

                if int(report_epoch) != self.selected_epoch:
                    continue

                if "confusion_matrix" not in payload:
                    continue

                matrix = self.validate_matrix(
                    payload["confusion_matrix"]
                )

                self.validate_against_epoch(
                    matrix
                )

                return matrix, path

            except (
                ValueError,
                TypeError,
                OSError,
            ) as error:

                errors.append(
                    f"{path.name}: {error}"
                )

        raise FileNotFoundError(
            f"No valid confusion matrix found "
            f"for epoch {self.selected_epoch}. "
            f"Details: {errors}"
        )

    @staticmethod
    def safe_divide(numerator, denominator):

        numerator = np.asarray(
            numerator,
            dtype=float,
        )

        denominator = np.asarray(
            denominator,
            dtype=float,
        )

        return np.divide(
            numerator,
            denominator,
            out=np.zeros_like(
                numerator,
                dtype=float,
            ),
            where=denominator != 0,
        )

    def normalize_confusion_matrix(self):

        support = self.matrix.sum(
            axis=1,
            keepdims=True,
        )

        return self.safe_divide(
            self.matrix,
            support,
        )

    def calculate_class_metrics(self):

        true_positive = np.diag(
            self.matrix
        )

        support = self.matrix.sum(axis=1)

        predicted_count = self.matrix.sum(
            axis=0
        )

        false_positive = (
            predicted_count - true_positive
        )

        false_negative = (
            support - true_positive
        )

        precision = self.safe_divide(
            true_positive,
            predicted_count,
        )

        recall = self.safe_divide(
            true_positive,
            support,
        )

        f1 = self.safe_divide(
            2 * precision * recall,
            precision + recall,
        )

        return pd.DataFrame({
            "class_index": np.arange(
                self.num_classes
            ),
            "class_name": self.class_names,
            "support": support,
            "predicted_count": predicted_count,
            "true_positive": true_positive,
            "false_positive": false_positive,
            "false_negative": false_negative,
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
        })

    def calculate_overall_metrics(self):

        total = int(self.matrix.sum())

        correct = int(
            np.trace(self.matrix)
        )

        support = self.class_metrics[
            "support"
        ].to_numpy(dtype=float)

        result = {
            "total_samples": total,
            "correct_predictions": correct,
            "incorrect_predictions": total - correct,
            "accuracy_pct": correct / total * 100,
        }

        for metric in (
            "precision",
            "recall",
            "f1_score",
        ):

            values = self.class_metrics[
                metric
            ].to_numpy(dtype=float)

            result[f"macro_{metric}"] = float(
                values.mean()
            )

            result[f"weighted_{metric}"] = float(
                np.average(
                    values,
                    weights=support,
                )
            )

        result["micro_precision"] = correct / total
        result["micro_recall"] = correct / total
        result["micro_f1_score"] = correct / total

        return result

    def calculate_misclassifications(self):

        errors = self.matrix.copy()

        np.fill_diagonal(errors, 0)

        actual_indices, predicted_indices = (
            np.nonzero(errors)
        )

        records = []

        for actual, predicted in zip(
            actual_indices,
            predicted_indices,
        ):

            count = int(
                errors[actual, predicted]
            )

            support = int(
                self.matrix[actual].sum()
            )

            records.append({
                "actual_class":
                    self.class_names[actual],

                "predicted_class":
                    self.class_names[predicted],

                "count": count,

                "actual_class_error_pct":
                    count / support * 100,
            })

        columns = [
            "actual_class",
            "predicted_class",
            "count",
            "actual_class_error_pct",
        ]

        frame = pd.DataFrame(
            records,
            columns=columns,
        )

        if not frame.empty:

            frame = frame.sort_values(
                ["count", "actual_class_error_pct"],
                ascending=False,
            ).reset_index(drop=True)

        return frame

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

    def plot_confusion_matrix(
        self,
        normalized=False,
    ):

        matrix = (
            self.normalized_matrix * 100
            if normalized
            else self.matrix
        )

        fig, ax = plt.subplots(
            figsize=(20, 18)
        )

        image = ax.imshow(
            matrix,
            cmap="Blues",
            interpolation="nearest",
            aspect="equal",
            vmin=0,
            vmax=100 if normalized else None,
        )

        ax.set_xticks(
            np.arange(self.num_classes)
        )

        ax.set_yticks(
            np.arange(self.num_classes)
        )

        ax.set_xticklabels(
            self.class_names,
            rotation=90,
            fontsize=6,
        )

        ax.set_yticklabels(
            self.class_names,
            fontsize=6,
        )

        ax.set_xlabel("Predicted Class")
        ax.set_ylabel("Actual Class")

        title = (
            "Normalized Confusion Matrix (%)"
            if normalized
            else "Confusion Matrix (Sample Counts)"
        )

        ax.set_title(
            f"{self.model_name} - {title}\n"
            f"Epoch {self.selected_epoch}",
            fontsize=16,
            fontweight="bold",
        )

        fig.colorbar(
            image,
            ax=ax,
            fraction=0.035,
            pad=0.02,
        )

        fig.tight_layout()

        filename = (
            "02_normalized_confusion_matrix.png"
            if normalized
            else "01_confusion_matrix.png"
        )

        return self.save_figure(
            fig,
            filename,
        )

    def plot_class_metrics(self):

        frame = self.class_metrics

        fig, ax = plt.subplots(
            figsize=(22, 7)
        )

        x = np.arange(self.num_classes)

        for column, label, color in (
            ("precision", "Precision", "#2563EB"),
            ("recall", "Recall", "#F97316"),
            ("f1_score", "F1-Score", "#16A34A"),
        ):

            ax.plot(
                x,
                frame[column],
                linewidth=1.5,
                marker=".",
                label=label,
                color=color,
            )

        ax.set_xticks(x)

        ax.set_xticklabels(
            self.class_names,
            rotation=90,
            fontsize=7,
        )

        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Metric Score")
        ax.set_xlabel("Class")

        ax.set_title(
            "Class-wise Precision, Recall and F1",
            fontsize=15,
            fontweight="bold",
        )

        ax.grid(
            axis="y",
            linestyle="--",
            alpha=0.25,
        )

        ax.legend()

        fig.tight_layout()

        return self.save_figure(
            fig,
            "03_classwise_metrics.png",
        )

    def draw_rankings(
        self,
        ax,
        strongest=True,
        count=15,
    ):

        supported = self.class_metrics.loc[
            self.class_metrics["support"] > 0
        ]

        frame = supported.sort_values(
            "f1_score",
            ascending=not strongest,
        ).head(count)

        frame = frame.iloc[::-1]

        ax.barh(
            frame["class_name"],
            frame["f1_score"],
            color=(
                "#16A34A"
                if strongest
                else "#DC2626"
            ),
        )

        ax.set_xlim(0, 1.05)
        ax.set_xlabel("F1-Score")

        ax.set_title(
            "Strongest Classes"
            if strongest
            else "Weakest Classes",
            fontweight="bold",
        )

        ax.grid(
            axis="x",
            linestyle="--",
            alpha=0.25,
        )

    def plot_rankings(self):

        fig, axes = plt.subplots(
            1,
            2,
            figsize=(16, 8),
        )

        self.draw_rankings(
            axes[0],
            strongest=True,
        )

        self.draw_rankings(
            axes[1],
            strongest=False,
        )

        fig.suptitle(
            "TITAN Class Performance Ranking",
            fontsize=16,
            fontweight="bold",
        )

        fig.tight_layout()

        return self.save_figure(
            fig,
            "04_class_rankings.png",
        )

    def draw_misclassifications(
        self,
        ax,
        errors,
        count=15,
    ):

        if errors.empty:

            ax.text(
                0.5,
                0.5,
                "No misclassifications recorded",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )

            ax.set_axis_off()

            return

        frame = errors.head(count).iloc[::-1]

        labels = [
            f"{actual} -> {predicted}"
            for actual, predicted in zip(
                frame["actual_class"],
                frame["predicted_class"],
            )
        ]

        ax.barh(
            labels,
            frame["count"],
            color="#9333EA",
        )

        ax.set_xlabel("Incorrect Predictions")

        ax.set_title(
            "Most Frequent Misclassifications",
            fontweight="bold",
        )

        ax.grid(
            axis="x",
            linestyle="--",
            alpha=0.25,
        )

    def plot_misclassifications(self, errors):

        fig, ax = plt.subplots(
            figsize=(12, 8)
        )

        self.draw_misclassifications(
            ax,
            errors,
        )

        fig.tight_layout()

        return self.save_figure(
            fig,
            "05_top_misclassifications.png",
        )

    def generate_dashboard(
        self,
        overall,
        errors,
    ):

        fig, axes = plt.subplots(
            2,
            2,
            figsize=(18, 15),
        )

        image = axes[0, 0].imshow(
            self.normalized_matrix * 100,
            cmap="Blues",
            vmin=0,
            vmax=100,
            interpolation="nearest",
        )

        axes[0, 0].set_title(
            "Normalized Confusion Matrix"
        )

        axes[0, 0].set_xlabel(
            "Predicted Class Index"
        )

        axes[0, 0].set_ylabel(
            "Actual Class Index"
        )

        fig.colorbar(
            image,
            ax=axes[0, 0],
            fraction=0.046,
        )

        self.draw_rankings(
            axes[0, 1],
            strongest=True,
            count=10,
        )

        self.draw_rankings(
            axes[1, 0],
            strongest=False,
            count=10,
        )

        self.draw_misclassifications(
            axes[1, 1],
            errors,
            count=10,
        )

        fig.suptitle(
            "TITAN - Classification Dashboard\n"
            f"{self.model_name} | "
            f"Epoch {self.selected_epoch} | "
            f"Accuracy: "
            f"{overall['accuracy_pct']:.2f}% | "
            f"Macro F1: "
            f"{overall['macro_f1_score']:.4f}",
            fontsize=18,
            fontweight="bold",
        )

        fig.tight_layout(
            rect=(0, 0, 1, 0.94)
        )

        return self.save_figure(
            fig,
            "classification_dashboard.png",
        )

    def export_csv_reports(self, errors):

        reports = {
            "classwise_metrics.csv":
                self.class_metrics,

            "class_rankings.csv":
                self.class_metrics.sort_values(
                    "f1_score",
                    ascending=False,
                ),

            "misclassification_pairs.csv":
                errors,
        }

        for filename, frame in reports.items():

            path = self.output_dir / filename

            frame.to_csv(
                path,
                index=False,
            )

            self.generated_files.append(
                str(path)
            )

            print(f"[SAVED] {filename}")

    def generate_summary(
        self,
        overall,
        errors,
    ):

        supported = self.class_metrics.loc[
            self.class_metrics["support"] > 0
        ]

        ranked = supported.sort_values(
            "f1_score",
            ascending=False,
        )

        summary = {
            "experiment_id":
                self.experiment_id,

            "model_name":
                self.model_name,

            "experiment_status":
                self.metadata.get(
                    "status",
                    "unknown",
                ),

            "selected_epoch":
                self.selected_epoch,

            "best_recorded_epoch":
                self.best_epoch,

            "num_classes":
                self.num_classes,

            "confusion_matrix_source":
                str(self.source_file),

            "evaluation_split":
                "validation",

            "overall_metrics":
                overall,

            "classes_without_support":
                int(
                    (
                        self.class_metrics["support"]
                        == 0
                    ).sum()
                ),

            "classes_never_predicted":
                int(
                    (
                        self.class_metrics[
                            "predicted_count"
                        ] == 0
                    ).sum()
                ),

            "strongest_classes":
                ranked.head(10).to_dict(
                    orient="records"
                ),

            "weakest_classes":
                ranked.tail(10).iloc[::-1].to_dict(
                    orient="records"
                ),

            "top_misclassifications":
                errors.head(20).to_dict(
                    orient="records"
                ),

            "generated_files":
                self.generated_files,

            "notes": [
                "Rows represent actual classes.",
                "Columns represent predicted classes.",
                "Precision, recall and F1 range "
                "from zero to one.",
                "Undefined class metrics are "
                "represented as zero.",
                "Macro metrics average all configured "
                "classes, including unsupported classes.",
                "Class rankings exclude classes "
                "without validation support.",
                "The best recorded validation epoch "
                "is selected by default.",
                "Validation performance is not "
                "independent held-out test performance.",
                "Incomplete experiments do not "
                "establish final model quality.",
            ],
        }

        path = (
            self.output_dir
            / "classification_summary.json"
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
        print("TITAN - CLASSIFICATION ANALYTICS")
        print("=" * 65)

        print(
            f"Experiment : {self.experiment_id}"
        )

        print(
            f"Model      : {self.model_name}"
        )

        print(
            f"Epoch      : {self.selected_epoch}"
        )

        print(
            f"Classes    : {self.num_classes}"
        )

        print(
            f"Matrix     : {self.matrix.shape}"
        )

        overall = self.calculate_overall_metrics()

        errors = (
            self.calculate_misclassifications()
        )

        self.plot_confusion_matrix(
            normalized=False
        )

        self.plot_confusion_matrix(
            normalized=True
        )

        self.plot_class_metrics()
        self.plot_rankings()

        self.plot_misclassifications(errors)

        self.generate_dashboard(
            overall,
            errors,
        )

        self.export_csv_reports(errors)

        summary = self.generate_summary(
            overall,
            errors,
        )

        print("\n" + "=" * 65)
        print("CLASSIFICATION SUMMARY")
        print("=" * 65)

        print(
            f"Total samples : "
            f"{overall['total_samples']}"
        )

        print(
            f"Correct       : "
            f"{overall['correct_predictions']}"
        )

        print(
            f"Incorrect     : "
            f"{overall['incorrect_predictions']}"
        )

        print(
            f"Accuracy      : "
            f"{overall['accuracy_pct']:.4f}%"
        )

        print(
            f"Macro F1      : "
            f"{overall['macro_f1_score']:.4f}"
        )

        print("\n" + "=" * 65)
        print("CLASSIFICATION ANALYSIS COMPLETED")
        print("=" * 65)

        print(
            f"Output directory:\n"
            f"{self.output_dir}"
        )

        return summary


def main():

    parser = argparse.ArgumentParser(
        description=(
            "TITAN Classification Analytics"
        )
    )

    parser.add_argument(
        "--experiment",
        type=str,
        default=None,
    )

    parser.add_argument(
        "--epoch",
        type=int,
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
                "No recorded experiments found."
            )

            return

        experiment_dir = experiments[0]

    analyzer = ClassificationAnalyzer(
        experiment_dir=experiment_dir,
        output_root=args.output,
        dpi=args.dpi,
        epoch=args.epoch,
    )

    analyzer.run()


if __name__ == "__main__":
    main()
