import gc
import json
import random
import sys

from pathlib import Path
from contextlib import nullcontext

import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]

for directory in (
    PROJECT_ROOT / "configs",
    PROJECT_ROOT / "src" / "datasets",
    PROJECT_ROOT / "src" / "models",
    PROJECT_ROOT / "src" / "losses",
    PROJECT_ROOT / "src" / "metrics",
    PROJECT_ROOT / "src" / "optimizers",
    PROJECT_ROOT / "src" / "engine",
    PROJECT_ROOT / "src" / "utils",
    PROJECT_ROOT / "src" / "profiling",
):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from model_registry import (
    build_model_from_config,
    get_model_summary,
)

from classification_loss import build_loss
from optimizer import build_optimizer
from scheduler import build_scheduler

from trainer import TrainingEngine, print_epoch_summary

from validator import (
    ValidationEngine,
    print_validation_summary,
    export_validation_report,
)

from checkpoint_manager import CheckpointManager
from experiment_tracker import ExperimentTracker, atomic_write_json
from early_stopping import build_early_stopping

from gpu_monitor import (
    build_gpu_monitor,
    GPUSafetyError,
    print_gpu_summary,
)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False


def validate_device(config):
    device = torch.device(config.device)

    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable.")

        torch.cuda.set_device(device)

    return device


class TrainingPipeline:
    def __init__(
        self,
        config,
        train_loader,
        validation_loader,
        class_names=None,
        experiment_id=None,
        resume=False,
        output_dir=None,
        checkpoint_dir=None,
        dataset_identity="cifar100",
        progress_interval=20,
    ):
        if len(train_loader) == 0:
            raise ValueError("Empty training DataLoader.")

        if len(validation_loader) == 0:
            raise ValueError("Empty validation DataLoader.")

        if config.validation_interval != 1:
            raise ValueError(
                "Current pipeline requires validation every epoch."
            )

        if resume and experiment_id is None:
            raise ValueError(
                "Resume requires an experiment ID."
            )

        self.config = config
        self.train_loader = train_loader
        self.validation_loader = validation_loader
        self.class_names = class_names
        self.experiment_id = experiment_id
        self.resume = resume
        self.output_dir = output_dir
        self.checkpoint_dir = checkpoint_dir
        self.dataset_identity = dataset_identity
        self.progress_interval = progress_interval

        self.device = validate_device(config)

        self.model = None
        self.optimizer = None
        self.scheduler = None
        self.trainer = None
        self.validator = None
        self.checkpoint_manager = None
        self.early_stopping = None

    def build_components(self):
        self.model = build_model_from_config(
            self.config
        )

        self.model.to(memory_format=(
            torch.channels_last if self.config.memory_layout == "channels_last"
            else torch.contiguous_format
        ))

        self.optimizer, optimizer_summary = build_optimizer(
            self.model,
            self.config,
        )

        self.scheduler, scheduler_summary = build_scheduler(
            self.optimizer,
            self.config,
            batches_per_epoch=len(self.train_loader),
        )

        self.trainer = TrainingEngine(
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            criterion=build_loss(
                self.config, training=True
            ),
            config=self.config,
            progress_interval=self.progress_interval,
        )

        self.validator = ValidationEngine(
            model=self.model,
            config=self.config,
            precision="fp32",
            progress_interval=self.progress_interval,
        )

        self.early_stopping = build_early_stopping(
            self.config
        )

        return {
            "model": get_model_summary(
                self.config.model_name,
                self.model,
            ),
            "optimizer": optimizer_summary,
            "scheduler": scheduler_summary,
        }

    def build_data_manifest(self):
        return {
            "dataset_identity": self.dataset_identity,
            "train_samples": len(self.train_loader.dataset),
            "validation_samples":
                len(self.validation_loader.dataset),
            "train_batches": len(self.train_loader),
            "validation_batches": len(self.validation_loader),
            "batch_size": self.config.batch_size,
            "image_size": self.config.image_size,
            "num_classes": self.config.num_classes,
            "num_workers": self.config.num_workers,
            "class_names": self.class_names,
        }

    def prepare_experiment(self, tracker):
        manifest_path = tracker.run_dir / "data_manifest.json"

        manifest = self.build_data_manifest()

        if self.resume:
            if not manifest_path.is_file():
                raise FileNotFoundError(manifest_path)

            previous_manifest = json.loads(
                manifest_path.read_text(encoding="utf-8")
            )

            if previous_manifest != manifest:
                raise ValueError(
                    "Dataset or DataLoader configuration changed."
                )

        else:
            atomic_write_json(
                manifest_path, manifest
            )

        checkpoint_root = (
            Path(self.checkpoint_dir)
            if self.checkpoint_dir is not None
            else self.config.checkpoint_path
        )

        checkpoint_path = (
            checkpoint_root / tracker.experiment_id
        )

        if not self.resume and checkpoint_path.exists():
            raise FileExistsError(
                f"Checkpoint directory already exists: "
                f"{checkpoint_path}"
            )

        self.checkpoint_manager = CheckpointManager(
            config=self.config,
            output_dir=checkpoint_path,
            keep_last=3,
        )

        atomic_write_json(
            tracker.run_dir / "checkpoint_location.json",
            {
                "directory": str(
                    checkpoint_path.resolve()
                )
            },
        )

    def restore_training(self, tracker):
        recovery = self.checkpoint_manager.restore(
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            engine=self.trainer,
            checkpoint="latest",
            train_loader=self.train_loader,
        )

        tracker.reconcile_history(
            recovery["history"]
        )

        self.early_stopping.restore_from_history(
            tracker.history
        )

        if len(tracker.history) != recovery["restored_epoch"]:
            raise RuntimeError(
                "Checkpoint and history epoch mismatch."
            )

        tracker.log_event(
            f"Recovered epoch {recovery['restored_epoch']}"
        )

        return recovery["next_epoch"]

    def print_configuration(self, tracker):
        print("\n" + "=" * 70)
        print("TITAN - END-TO-END TRAINING PIPELINE")
        print("=" * 70)

        print("Experiment ID:", tracker.experiment_id)
        print("Architecture:", self.config.model_name)
        print("Device:", self.config.device)
        print("Precision:", self.config.precision)
        print("Epochs:", self.config.epochs)
        print("Batch Size:", self.config.batch_size)

        print(
            "Effective Batch Size:",
            self.config.effective_batch_size,
        )

        print("Learning Rate:", self.config.learning_rate)
        print("Weight Decay:", self.config.weight_decay)

        print(
            "Training Samples:",
            len(self.train_loader.dataset),
        )

        print(
            "Validation Samples:",
            len(self.validation_loader.dataset),
        )

        print("Training Batches:", len(self.train_loader))
        print("Validation Batches:", len(self.validation_loader))

        print("Experiment Directory:", tracker.run_dir)

    def execute_epochs(
        self,
        tracker,
        monitor,
        start_epoch,
        stop_after_epoch=None,
        stop_file=None,
    ):
        callback = (
            monitor.batch_callback
            if monitor is not None
            else None
        )

        if self.early_stopping.should_stop:
            return "early_stopped"

        if start_epoch > self.config.epochs:
            return "completed"

        for epoch in range(
            start_epoch,
            self.config.epochs + 1,
        ):
            if monitor is not None:
                monitor.check_safety()

            tracker.log_event(
                f"Starting epoch {epoch}"
            )

            train_result = self.trainer.train_epoch(
                self.train_loader,
                epoch=epoch,
                batch_callback=callback,
            )

            if train_result["successful_updates"] == 0:
                raise RuntimeError(
                    "No successful optimizer updates."
                )

            if monitor is not None:
                monitor.check_safety()

            validation_result = self.validator.validate_epoch(
                self.validation_loader,
                epoch=epoch,
                batch_callback=callback,
                include_confusion_matrix=True,
            )

            if monitor is not None:
                monitor.check_safety()

            print_epoch_summary(train_result)
            print_validation_summary(validation_result)

            stopping = self.early_stopping.step(
                validation_result["top1_accuracy"],
                epoch,
            )

            # Prepare history before committing the checkpoint.
            record = tracker.build_epoch_record(
                train_result,
                validation_result,
            )

            committed_history = [
                *tracker.history,
                record,
            ]

            checkpoint = self.checkpoint_manager.save(
                epoch=epoch,
                model=self.model,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
                engine=self.trainer,
                train_result=train_result,
                validation_result=validation_result,
                history=committed_history,
                train_loader=self.train_loader,
            )

            # Checkpoint is the recovery authority.
            tracker.reconcile_history(
                committed_history
            )

            tracker.log_event(
                f"Epoch {epoch} committed | "
                f"Validation accuracy "
                f"{validation_result['top1_accuracy']:.2f}%"
            )

            export_validation_report(
                validation_result,
                output_dir=tracker.run_dir / "validation",
                class_names=self.class_names,
            )

            if checkpoint["is_best"]:
                tracker.log_event(
                    f"New best model at epoch {epoch}"
                )

            print(
                f"\nEarly Stopping: "
                f"{stopping['bad_epochs']}/"
                f"{self.config.early_stopping_patience}"
            )

            print(
                f"Best Validation Accuracy: "
                f"{checkpoint['best_accuracy']:.2f}%"
            )

            if monitor is not None:
                monitor.check_safety()

            if stopping["should_stop"]:
                return "early_stopped"

            if epoch == self.config.epochs:
                return "completed"

            if (
                stop_after_epoch is not None
                and epoch >= stop_after_epoch
            ):
                return "interrupted"

            if stop_file is not None and Path(stop_file).exists():
                tracker.log_event(
                    "Dynamic graceful stop requested via stop file.",
                    level="warning",
                )
                return "interrupted"

        return "completed"

    def run(self, stop_after_epoch=None, stop_file=None):
        if stop_after_epoch is not None:
            if (
                type(stop_after_epoch) is not int
                or not 1 <= stop_after_epoch <= self.config.epochs
            ):
                raise ValueError("Invalid stop epoch.")

        seed_everything(self.config.seed)

        with ExperimentTracker(
            config=self.config,
            output_dir=self.output_dir,
            experiment_id=self.experiment_id,
            resume=self.resume,
        ) as tracker:

            self.experiment_id = tracker.experiment_id

            tracker.start()

            monitor = None
            status = "failed"

            try:
                self.prepare_experiment(tracker)

                monitor = (
                    build_gpu_monitor(
                        self.config,
                        output_dir=tracker.run_dir / "telemetry",
                    )
                    if self.device.type == "cuda"
                    else None
                )

                context = (
                    monitor
                    if monitor is not None
                    else nullcontext()
                )

                with context:
                    components = self.build_components()

                    atomic_write_json(
                        tracker.run_dir / "components.json",
                        components,
                    )

                    start_epoch = (
                        self.restore_training(tracker)
                        if self.resume
                        else 1
                    )

                    self.print_configuration(tracker)

                    status = self.execute_epochs(
                        tracker,
                        monitor,
                        start_epoch,
                        stop_after_epoch=stop_after_epoch,
                        stop_file=stop_file,
                    )

            except KeyboardInterrupt:
                status = "interrupted"

                tracker.log_event(
                    "Training interrupted by user.",
                    level="warning",
                )

                print("\nTraining interrupted by user.")

            except GPUSafetyError as error:
                status = "interrupted"

                tracker.log_event(
                    f"GPU safety interruption: {error}",
                    level="warning",
                )

                print(f"\nGPU SAFETY INTERRUPTION: {error}")

            except torch.cuda.OutOfMemoryError as error:
                status = "failed"

                tracker.log_event(
                    f"CUDA out of memory: {error}",
                    level="error",
                )

                raise

            except Exception as error:
                status = "failed"

                tracker.log_event(
                    f"Training failed: {error}",
                    level="error",
                )

                raise

            finally:
                tracker.finish(status)

                summary = tracker.summary()

                summary["dataset_identity"] = (
                    self.dataset_identity
                )

                if self.checkpoint_manager is not None:
                    summary["checkpoint_storage"] = (
                        self.checkpoint_manager.storage_summary()
                    )

                if monitor is not None:
                    summary["gpu_telemetry"] = monitor.summary()

                atomic_write_json(
                    tracker.run_dir / "summary.json",
                    summary,
                )

            if monitor is not None:
                print_gpu_summary(monitor.summary())

            print("\n" + "=" * 70)
            print("TITAN - TRAINING SESSION SUMMARY")
            print("=" * 70)

            print("Experiment ID:", tracker.experiment_id)
            print("Status:", status)
            print("Completed Epochs:", len(tracker.history))
            print("Best Epoch:", tracker.metadata["best_epoch"])
            print(
                "Best Accuracy:",
                tracker.metadata["best_accuracy"],
            )

            print("Reports:", tracker.run_dir)

            return summary

    def release(self):
        self.trainer = None
        self.validator = None
        self.optimizer = None
        self.scheduler = None
        self.model = None

        gc.collect()

        if self.device.type == "cuda":
            torch.cuda.empty_cache()
