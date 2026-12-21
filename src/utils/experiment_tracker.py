import csv
import json
import logging
import math
import os
import platform
import re
import tempfile
import uuid

from pathlib import Path
from datetime import datetime, timezone

import torch


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def atomic_write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fd, name = tempfile.mkstemp(
        dir=path.parent, suffix=".tmp"
    )

    temporary = Path(name)

    try:
        with os.fdopen(fd, "w", encoding="utf-8") as file:
            json.dump(
                payload, file,
                indent=4, allow_nan=False
            )
            file.flush()
            os.fsync(file.fileno())

        os.replace(temporary, path)

    finally:
        temporary.unlink(missing_ok=True)


def atomic_write_csv(path, rows):
    path = Path(path)

    if not rows:
        return

    fd, name = tempfile.mkstemp(
        dir=path.parent, suffix=".tmp"
    )

    temporary = Path(name)

    try:
        with os.fdopen(
            fd, "w", encoding="utf-8", newline=""
        ) as file:

            writer = csv.DictWriter(
                file, fieldnames=list(rows[0].keys())
            )

            writer.writeheader()
            writer.writerows(rows)

            file.flush()
            os.fsync(file.fileno())

        os.replace(temporary, path)

    finally:
        temporary.unlink(missing_ok=True)


def generate_experiment_id(model_name):
    timestamp = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S"
    )

    suffix = uuid.uuid4().hex[:8]

    return f"{model_name}_{timestamp}_{suffix}"


def collect_environment():
    return {
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "pytorch_version": str(torch.__version__),
        "cuda_version": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "cudnn_version": torch.backends.cudnn.version(),
        "gpu": (
            torch.cuda.get_device_name(0)
            if torch.cuda.is_available()
            else None
        ),
    }


class ExperimentTracker:
    def __init__(
        self,
        config,
        output_dir=None,
        experiment_id=None,
        resume=False,
    ):
        self.config = config

        self.experiment_id = (
            experiment_id
            or generate_experiment_id(config.model_name)
        )

        if not re.fullmatch(
            r"[A-Za-z0-9_-]+", self.experiment_id
        ):
            raise ValueError("Invalid experiment ID.")

        if resume and experiment_id is None:
            raise ValueError(
                "Resume requires an experiment ID."
            )

        root = (
            Path(output_dir)
            if output_dir is not None
            else config.output_path / "experiments"
        )

        self.run_dir = root / self.experiment_id

        self.config_path = self.run_dir / "config.json"
        self.metadata_path = self.run_dir / "metadata.json"
        self.history_path = self.run_dir / "history.json"
        self.metrics_path = self.run_dir / "metrics.csv"
        self.log_path = self.run_dir / "training.log"

        if resume:
            self._restore()
        else:
            self.run_dir.mkdir(
                parents=True, exist_ok=False
            )

            self.history = []

            self.metadata = {
                "experiment_id": self.experiment_id,
                "experiment_name": config.experiment_name,
                "model_name": config.model_name,
                "created_at": utc_now(),
                "updated_at": utc_now(),
                "finished_at": None,
                "status": "initialized",
                "completed_epochs": 0,
                "best_epoch": None,
                "best_accuracy": None,
                "resume_count": 0,
                "environment": collect_environment(),
            }

            atomic_write_json(
                self.config_path, config.to_dict()
            )

            self._persist()

        self.logger = self._create_logger()

        self.logger.info(
            "Experiment %s: %s",
            "resumed" if resume else "created",
            self.experiment_id,
        )

    def _create_logger(self):
        logger = logging.getLogger(
            f"TITAN.{self.experiment_id}.{uuid.uuid4().hex}"
        )

        logger.setLevel(logging.INFO)
        logger.propagate = False

        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)s | %(message)s"
        )

        handler = logging.FileHandler(
            self.log_path, encoding="utf-8"
        )

        handler.setFormatter(formatter)
        logger.addHandler(handler)

        return logger

    def _restore(self):
        if not self.run_dir.is_dir():
            raise FileNotFoundError(self.run_dir)

        saved_config = json.loads(
            self.config_path.read_text(encoding="utf-8")
        )

        saved_config = {"optimizer_implementation": "standard", "memory_layout": "contiguous", **saved_config}
        if saved_config != self.config.to_dict():
            raise ValueError(
                "Experiment configuration mismatch."
            )

        self.metadata = json.loads(
            self.metadata_path.read_text(encoding="utf-8")
        )

        self.history = json.loads(
            self.history_path.read_text(encoding="utf-8")
        )

        if self.metadata["status"] in (
            "completed", "early_stopped"
        ):
            raise RuntimeError(
                "Finished experiment cannot be resumed."
            )

        self._validate_history(self.history)

        self.metadata["resume_count"] += 1
        self.metadata["status"] = "initialized"
        self.metadata["finished_at"] = None

        self._persist()

    def _validate_history(self, history):
        for index, row in enumerate(history, start=1):
            if row["epoch"] != index:
                raise ValueError(
                    "History must contain consecutive epochs."
                )

            if row["model_name"] != self.config.model_name:
                raise ValueError("History model mismatch.")

    def _refresh_metadata(self):
        self.metadata["completed_epochs"] = len(self.history)

        if self.history:
            best = max(
                self.history,
                key=lambda row: row["val_top1_accuracy"]
            )

            self.metadata["best_accuracy"] = (
                best["val_top1_accuracy"]
            )

            self.metadata["best_epoch"] = best["epoch"]

        else:
            self.metadata["best_accuracy"] = None
            self.metadata["best_epoch"] = None

        self.metadata["updated_at"] = utc_now()

    def _persist(self):
        self._refresh_metadata()

        # JSON history is the canonical metric record.
        atomic_write_json(
            self.history_path, self.history
        )

        if self.history:
            atomic_write_csv(
                self.metrics_path, self.history
            )
        else:
            self.metrics_path.unlink(missing_ok=True)

        atomic_write_json(
            self.metadata_path, self.metadata
        )

    def start(self):
        if self.metadata["status"] != "initialized":
            raise RuntimeError("Invalid experiment state.")

        self.metadata["status"] = "running"
        self._persist()

        self.logger.info("Training started")

    def build_epoch_record(
        self,
        train_result,
        validation_result,
    ):
        epoch = train_result["epoch"]

        if validation_result["epoch"] != epoch:
            raise ValueError("Epoch mismatch.")

        for result in (train_result, validation_result):
            if result["model_name"] != self.config.model_name:
                raise ValueError("Model mismatch.")

        train_memory = train_result.get("gpu_memory") or {}
        val_memory = validation_result.get("gpu_memory") or {}

        record = {
            "epoch": epoch,
            "model_name": self.config.model_name,

            "train_loss": train_result["mean_loss"],
            "val_loss": validation_result["mean_loss"],

            "train_top1_accuracy":
                train_result["top1_accuracy"],

            "val_top1_accuracy":
                validation_result["top1_accuracy"],

            "train_top5_accuracy":
                train_result["top5_accuracy"],

            "val_top5_accuracy":
                validation_result["top5_accuracy"],

            "train_macro_f1": train_result["macro_f1"],
            "val_macro_f1": validation_result["macro_f1"],

            "train_samples": train_result["total_samples"],
            "val_samples": validation_result["total_samples"],

            "learning_rate":
                train_result["next_learning_rate"],

            "global_step": train_result["global_step"],

            "successful_updates":
                train_result["successful_updates"],

            "skipped_updates":
                train_result["skipped_updates"],

            "mean_gradient_norm":
                train_result.get("mean_gradient_norm"),

            "train_images_per_second":
                train_result["images_per_second"],

            "val_images_per_second":
                validation_result["images_per_second"],

            "train_seconds":
                train_result["elapsed_seconds"],

            "val_seconds":
                validation_result["elapsed_seconds"],

            "train_peak_vram_mib":
                train_memory.get("peak_allocated_mib"),

            "val_peak_vram_mib":
                val_memory.get("peak_allocated_mib"),

            "recorded_at": utc_now(),
        }

        for key, value in record.items():
            if isinstance(value, float):
                if not math.isfinite(value):
                    raise ValueError(
                        f"Non-finite metric: {key}"
                    )

        for key in (
            "train_top1_accuracy",
            "val_top1_accuracy",
            "train_top5_accuracy",
            "val_top5_accuracy",
        ):
            if not 0 <= record[key] <= 100:
                raise ValueError(f"Invalid accuracy: {key}")

        return record

    def log_epoch(
        self,
        train_result,
        validation_result,
    ):
        if self.metadata["status"] != "running":
            raise RuntimeError("Experiment is not running.")

        record = self.build_epoch_record(
            train_result, validation_result
        )

        if record["epoch"] != len(self.history) + 1:
            raise ValueError(
                "Duplicate or out-of-order epoch."
            )

        self.history.append(record)
        self._persist()

        self.logger.info(
            "Epoch %d | Train loss %.6f | "
            "Val loss %.6f | Val accuracy %.2f%% | "
            "Global step %d",
            record["epoch"],
            record["train_loss"],
            record["val_loss"],
            record["val_top1_accuracy"],
            record["global_step"],
        )

        return record

    def reconcile_history(self, checkpoint_history):
        # A committed checkpoint is the recovery authority.
        self._validate_history(checkpoint_history)

        self.history = [
            dict(row) for row in checkpoint_history
        ]

        self._persist()

        self.logger.info(
            "History reconciled to epoch %d",
            len(self.history),
        )

    def log_event(self, message, level="info"):
        if level not in ("info", "warning", "error"):
            raise ValueError("Unsupported logging level.")

        getattr(self.logger, level)(message)

    def finish(self, status="completed"):
        allowed = (
            "completed",
            "early_stopped",
            "interrupted",
            "failed",
        )

        if status not in allowed:
            raise ValueError("Invalid final status.")

        if self.metadata["status"] != "running":
            raise RuntimeError("Experiment is not running.")

        self.metadata["status"] = status
        self.metadata["finished_at"] = utc_now()

        self._persist()

        self.logger.info(
            "Experiment finished: %s", status
        )

    def summary(self):
        return {
            **self.metadata,
            "total_training_seconds": sum(
                row["train_seconds"]
                for row in self.history
            ),
            "total_validation_seconds": sum(
                row["val_seconds"]
                for row in self.history
            ),
            "run_directory": str(self.run_dir),
        }

    def close(self):
        for handler in list(self.logger.handlers):
            handler.flush()
            handler.close()
            self.logger.removeHandler(handler)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        try:
            if self.metadata["status"] == "running":
                if exc_type is None:
                    status = "interrupted"
                elif issubclass(exc_type, KeyboardInterrupt):
                    status = "interrupted"
                else:
                    status = "failed"

                self.finish(status)

        finally:
            self.close()

        return False
