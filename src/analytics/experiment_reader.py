
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

EXPERIMENT_ROOT = (
    PROJECT_ROOT
    / "outputs"
    / "training"
    / "experiments"
)

REQUIRED_METRIC_COLUMNS = (
    "epoch",
    "train_loss",
    "val_loss",
    "train_top1_accuracy",
    "val_top1_accuracy",
    "train_top5_accuracy",
    "val_top5_accuracy",
)


class ExperimentReader:

    def __init__(self, experiment_dir):

        self.experiment_dir = Path(experiment_dir)

        if not self.experiment_dir.is_dir():
            raise FileNotFoundError(
                f"Experiment directory not found: "
                f"{self.experiment_dir}"
            )

        self.experiment_id = self.experiment_dir.name

    def read_json(self, filename, required=True):

        path = self.experiment_dir / filename

        if not path.exists():

            if required:
                raise FileNotFoundError(path)

            return {}

        with path.open("r", encoding="utf-8-sig") as file:
            return json.load(file)

    def load_config(self):

        return self.read_json("config.json")

    def load_metadata(self):

        return self.read_json(
            "metadata.json",
            required=False,
        )

    def load_summary(self):

        return self.read_json(
            "summary.json",
            required=False,
        )

    def load_history(self):

        return self.read_json(
            "history.json",
            required=False,
        )

    def load_metrics(self):

        path = self.experiment_dir / "metrics.csv"

        if not path.exists():
            raise FileNotFoundError(path)

        metrics = pd.read_csv(path)

        if metrics.empty:
            raise ValueError(
                "No completed epoch metrics available."
            )

        missing_columns = [
            column
            for column in REQUIRED_METRIC_COLUMNS
            if column not in metrics.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Missing metric columns: {missing_columns}"
            )

        for column in REQUIRED_METRIC_COLUMNS:

            metrics[column] = pd.to_numeric(
                metrics[column],
                errors="raise",
            )

        metrics = metrics.sort_values(
            "epoch"
        ).reset_index(drop=True)

        self.validate_metrics(metrics)

        return metrics

    @staticmethod
    def validate_metrics(metrics):

        epochs = metrics["epoch"].to_numpy()

        if not np.isfinite(epochs).all():
            raise ValueError("Invalid epoch values.")

        if not np.equal(epochs, np.floor(epochs)).all():
            raise ValueError("Epochs must be integers.")

        if metrics["epoch"].duplicated().any():
            raise ValueError("Duplicate epochs detected.")

        expected_epochs = np.arange(
            1,
            len(metrics) + 1,
        )

        if not np.array_equal(epochs, expected_epochs):
            raise ValueError(
                "Missing or invalid epoch sequence."
            )

        values = metrics[
            list(REQUIRED_METRIC_COLUMNS)
        ].to_numpy(dtype=float)

        if not np.isfinite(values).all():
            raise ValueError(
                "NaN or Infinity detected in metrics."
            )

        accuracy_columns = [
            "train_top1_accuracy",
            "val_top1_accuracy",
            "train_top5_accuracy",
            "val_top5_accuracy",
        ]

        for column in accuracy_columns:

            if not metrics[column].between(0, 100).all():
                raise ValueError(
                    f"Invalid accuracy values: {column}"
                )

        for column in ("train_loss", "val_loss"):

            if (metrics[column] < 0).any():
                raise ValueError(
                    f"Negative loss detected: {column}"
                )

    def discover_telemetry_files(self):

        files = []

        for path in self.experiment_dir.rglob("*.csv"):

            filename = path.name.lower()

            if (
                "gpu" in filename
                or "telemetry" in filename
            ):
                files.append(path)

        return sorted(set(files))

    def load_gpu_telemetry(self):

        frames = []

        for path in self.discover_telemetry_files():

            try:
                frame = pd.read_csv(path)

            except pd.errors.EmptyDataError:
                continue

            if frame.empty:
                continue

            required = {
                "temperature_c",
                "free_vram_mib",
            }

            if not required.issubset(frame.columns):
                continue

            frame["source_file"] = str(
                path.relative_to(self.experiment_dir)
            )

            frames.append(frame)

        if not frames:
            return pd.DataFrame()

        return pd.concat(
            frames,
            ignore_index=True,
        )

    def build_overview(self):

        config = self.load_config()
        metadata = self.load_metadata()
        metrics = self.load_metrics()
        telemetry = self.load_gpu_telemetry()

        best_index = metrics[
            "val_top1_accuracy"
        ].idxmax()

        best_epoch = metrics.loc[best_index]

        latest_epoch = metrics.iloc[-1]

        completed_epochs = int(latest_epoch["epoch"])

        planned_epochs = int(
            config.get("epochs", completed_epochs)
        )

        overview = {
            "experiment_id": self.experiment_id,
            "model_name": config.get(
                "model_name", "unknown"
            ),
            "status": metadata.get(
                "status", "unknown"
            ),
            "planned_epochs": planned_epochs,
            "completed_epochs": completed_epochs,
            "completion_percentage": (
                completed_epochs
                / max(planned_epochs, 1)
                * 100
            ),
            "best_epoch": int(best_epoch["epoch"]),
            "best_validation_accuracy": float(
                best_epoch["val_top1_accuracy"]
            ),
            "latest_training_loss": float(
                latest_epoch["train_loss"]
            ),
            "latest_validation_loss": float(
                latest_epoch["val_loss"]
            ),
            "latest_training_accuracy": float(
                latest_epoch["train_top1_accuracy"]
            ),
            "latest_validation_accuracy": float(
                latest_epoch["val_top1_accuracy"]
            ),
            "generalization_gap": float(
                latest_epoch["train_top1_accuracy"]
                - latest_epoch["val_top1_accuracy"]
            ),
            "telemetry_samples": len(telemetry),
        }

        optional_metrics = {
            "train_images_per_second":
                "mean_training_throughput",
            "train_peak_vram_mib":
                "peak_training_vram_mib",
            "train_seconds":
                "total_training_seconds",
            "val_seconds":
                "total_validation_seconds",
        }

        for column, output_key in optional_metrics.items():

            if column not in metrics.columns:
                continue

            values = pd.to_numeric(
                metrics[column],
                errors="coerce",
            ).dropna()

            values = values[np.isfinite(values)]

            if values.empty:
                continue

            if column == "train_images_per_second":

                result = values.mean()

            elif column == "train_peak_vram_mib":

                result = values.max()

            else:

                result = values.sum()

            overview[output_key] = float(result)

        return overview

    def print_overview(self):

        overview = self.build_overview()

        print("\n" + "=" * 65)
        print("TITAN - EXPERIMENT ANALYTICS")
        print("=" * 65)

        for key, value in overview.items():

            label = key.replace("_", " ").title()

            if isinstance(value, float):
                value = f"{value:.4f}"

            print(f"{label:<35}: {value}")

        print("=" * 65)

        return overview


def discover_experiments(root=EXPERIMENT_ROOT):

    root = Path(root)

    if not root.exists():
        return []

    experiments = []

    for directory in root.iterdir():

        if not directory.is_dir():
            continue

        if not (directory / "config.json").exists():
            continue

        metrics_path = directory / "metrics.csv"

        if not metrics_path.exists():
            continue

        try:
            metrics = pd.read_csv(metrics_path)

        except pd.errors.EmptyDataError:
            continue

        if metrics.empty:
            continue

        experiments.append(directory)

    return sorted(
        experiments,
        key=lambda path: (
            path / "metrics.csv"
        ).stat().st_mtime,
        reverse=True,
    )


def main():

    parser = argparse.ArgumentParser(
        description="TITAN Experiment Data Reader"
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

    args = parser.parse_args()

    if args.experiment:

        experiment_dir = args.root / args.experiment

    else:

        experiments = discover_experiments(args.root)

        if not experiments:

            print(
                "No experiments with completed "
                "epoch metrics found."
            )

            return

        experiment_dir = experiments[0]

    reader = ExperimentReader(experiment_dir)

    reader.print_overview()

    print("\nExperiment directory:")
    print(experiment_dir)

    print("\nEXPERIMENT DATA READER COMPLETED")


if __name__ == "__main__":
    main()
