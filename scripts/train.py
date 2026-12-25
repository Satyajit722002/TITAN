import argparse
import hashlib
import json
import sys

from pathlib import Path
from multiprocessing import freeze_support

import torch
from torch.utils.data import DataLoader, Subset


PROJECT_ROOT = Path(__file__).resolve().parents[1]

for directory in (
    PROJECT_ROOT / "configs",
    PROJECT_ROOT / "src" / "datasets",
    PROJECT_ROOT / "src" / "models",
    PROJECT_ROOT / "src" / "engine",
):
    sys.path.insert(0, str(directory))

from training_config import (
    TrainingConfig,
    get_training_config,
)

from model_registry import list_models

from cifar100_dataset import build_datasets
from cifar100_inspector import load_pickle_file

from training_pipeline import (
    TrainingPipeline,
    seed_everything,
)


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="TITAN Deep Learning Training CLI"
    )

    parser.add_argument(
        "--model",
        choices=list_models(),
        default=None,
    )

    parser.add_argument("--profile", choices=("legacy", "optimized"), default=None)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--weight-decay", type=float)
    parser.add_argument("--warmup-epochs", type=int)
    parser.add_argument("--accumulation-steps", type=int)
    parser.add_argument("--patience", type=int)
    parser.add_argument("--seed", type=int)

    parser.add_argument(
        "--precision",
        choices=("fp32", "amp"),
    )

    parser.add_argument(
        "--device",
        choices=("cpu", "cuda:0"),
    )

    parser.add_argument(
        "--config",
        type=Path,
    )

    parser.add_argument(
        "--resume",
        type=str,
        help="Resume using an existing experiment ID.",
    )

    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run a small real-data integration test.",
    )

    parser.add_argument(
        "--stop-after-epoch",
        type=int,
        help="Pause after committing the specified epoch.",
    )

    parser.add_argument(
        "--stop-file",
        type=Path,
        default=None,
        help="Optional cooperative stop-sentinel file checked after each committed epoch.",
    )

    parser.add_argument(
        "--progress-interval",
        type=int,
        default=20,
    )

    return parser.parse_args()


def resolve_config(args):
    fields = {
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "num_workers": args.workers,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "warmup_epochs": args.warmup_epochs,
        "accumulation_steps": args.accumulation_steps,
        "early_stopping_patience": args.patience,
        "seed": args.seed,
        "precision": args.precision,
        "device": args.device,
    }

    overrides = {
        key: value
        for key, value in fields.items()
        if value is not None
    }

    if args.resume:
        if (
            args.config is not None
            or args.model is not None
            or args.profile is not None
            or overrides
        ):
            raise ValueError(
                "Resume automatically loads the original config. "
                "Do not supply hyperparameter overrides."
            )

        import re

        if not re.fullmatch(
            r"[A-Za-z0-9_-]+", args.resume
        ):
            raise ValueError("Invalid experiment ID.")

        root = (
            PROJECT_ROOT / "outputs" / "training"
            / (
                "smoke_experiments"
                if args.smoke_test
                else "experiments"
            )
        )

        return TrainingConfig.load(
            root / args.resume / "config.json"
        )

    if args.config is not None:
        if (
            args.model is not None
            or args.profile is not None
            or overrides
            or args.smoke_test
        ):
            raise ValueError(
                "Use either a configuration file "
                "or CLI overrides."
            )

        return TrainingConfig.load(args.config)

    model_name = args.model or "convnext_tiny"

    device = overrides.get(
        "device",
        "cuda:0" if torch.cuda.is_available() else "cpu",
    )

    overrides["device"] = device
    if args.profile != "optimized":
        overrides["pin_memory"] = device.startswith("cuda")

    if args.smoke_test:
        defaults = {
            "epochs": 2,
            "batch_size": 2,
            "num_workers": 0,
            "warmup_epochs": 0,
            "accumulation_steps": 2,
            "early_stopping_patience": 5,
        }

        if args.profile == "optimized":
            for key in ("batch_size", "num_workers", "accumulation_steps"):
                defaults.pop(key)
        overrides = {
            **defaults,
            **overrides,
        }

    if "num_workers" in overrides:
        overrides["persistent_workers"] = (
            overrides["num_workers"] > 0
        )

    if "epochs" in overrides:
        overrides.setdefault(
            "warmup_epochs",
            min(5, overrides["epochs"] - 1),
        )

    return get_training_config(
        model_name,
        profile=args.profile or "legacy",
        **overrides,
    )


def select_subset(dataset, count, seed):
    generator = torch.Generator().manual_seed(seed)

    indices = torch.randperm(
        len(dataset),
        generator=generator,
    )[:count].tolist()

    return Subset(dataset, indices)


def build_training_loaders(config, smoke_test=False):
    train_dataset, validation_dataset, test_dataset = (
        build_datasets(
            image_size=config.image_size
        )
    )

    # The test dataset is not evaluated or used for training.
    del test_dataset

    if smoke_test:
        train_dataset = select_subset(
            train_dataset, 32, config.seed
        )

        validation_dataset = select_subset(
            validation_dataset, 16, config.seed + 1
        )

    common = {
        "batch_size": config.batch_size,
        "num_workers": config.num_workers,
        "pin_memory": config.pin_memory,
        "persistent_workers": config.persistent_workers,
        "drop_last": False,
    }

    if config.num_workers > 0:
        common["prefetch_factor"] = 2

    train_loader = DataLoader(
        train_dataset,
        shuffle=True,
        generator=torch.Generator().manual_seed(
            config.seed
        ),
        **common,
    )

    validation_loader = DataLoader(
        validation_dataset,
        shuffle=False,
        generator=torch.Generator().manual_seed(
            config.seed + 1
        ),
        **common,
    )

    return train_loader, validation_loader


def load_class_names():
    metadata = load_pickle_file("meta")

    return [
        name.decode("utf-8")
        if isinstance(name, bytes)
        else str(name)
        for name in metadata["fine_label_names"]
    ]


def build_dataset_identity(smoke_test):
    dataset_root = (
        PROJECT_ROOT / "data" / "raw" / "cifar100"
        / "cifar-100-python"
    )

    files = [
        dataset_root / "train",
        dataset_root / "meta",
        PROJECT_ROOT / "outputs" / "datasets"
        / "dataset_splits.npz",
        PROJECT_ROOT / "outputs" / "datasets"
        / "dataset_statistics.json",
    ]

    digest = hashlib.sha256()

    for path in files:
        digest.update(path.name.encode("utf-8"))

        with path.open("rb") as file:
            while chunk := file.read(1024 * 1024):
                digest.update(chunk)

    mode = "smoke" if smoke_test else "full"

    return f"cifar100_{mode}_{digest.hexdigest()}"


def main():
    args = parse_arguments()

    config = resolve_config(args)

    seed_everything(config.seed)

    config.create_directories()

    train_loader, validation_loader = (
        build_training_loaders(
            config,
            smoke_test=args.smoke_test,
        )
    )

    class_names = load_class_names()

    output_dir = (
        config.output_path / "smoke_experiments"
        if args.smoke_test
        else config.output_path / "experiments"
    )

    checkpoint_dir = (
        config.checkpoint_path / "smoke"
        if args.smoke_test
        else config.checkpoint_path
    )

    pipeline = TrainingPipeline(
        config=config,
        train_loader=train_loader,
        validation_loader=validation_loader,
        class_names=class_names,
        experiment_id=args.resume,
        resume=args.resume is not None,
        output_dir=output_dir,
        checkpoint_dir=checkpoint_dir,
        dataset_identity=build_dataset_identity(
            args.smoke_test
        ),
        progress_interval=args.progress_interval,
    )

    import os
    from contextlib import nullcontext

    os_lock_held_probe = None
    os_lock_ctx = nullcontext()
    if config.device != "cpu":
        if str(PROJECT_ROOT) not in sys.path:
            sys.path.insert(0, str(PROJECT_ROOT))
        from src.orchestration.os_gpu_lock import OSGPULock

        if os.environ.get("TITAN_SUPERVISOR_LOCK") == "1":
            # Cryptographically verify caller actually belongs to the lock-holding supervisor.
            sup_token = os.environ.get("TITAN_SUPERVISOR_TOKEN")
            probe = OSGPULock()
            if probe.try_acquire(owner_kind="cli_verify", owner_id=config.model_name, worker_id="cli"):
                probe.release()
                raise RuntimeError(
                    "TITAN_SUPERVISOR_LOCK=1 set but no supervisor holds OSGPULock (rejected)."
                )
            if not probe.verify_supervisor_token(sup_token):
                raise RuntimeError(
                    "Invalid or missing TITAN_SUPERVISOR_TOKEN for occupied OSGPULock (rejected)."
                )
        else:
            os_lock_ctx = OSGPULock().acquire_or_raise(
                owner_kind="cli_training",
                owner_id=args.resume or config.model_name,
                worker_id="cli",
            )

    try:
        with os_lock_ctx:
            result = pipeline.run(
                stop_after_epoch=args.stop_after_epoch,
                stop_file=args.stop_file,
            )

        if result["status"] == "interrupted":
            command = (
                f"python .\\scripts\\train.py "
                f"--resume {pipeline.experiment_id}"
            )

            if args.smoke_test:
                command += " --smoke-test"

            print("\nResume Command:")
            print(command)

        if result["status"] in (
            "completed", "early_stopped"
        ):
            print(
                "\nTITAN - TRAINING PIPELINE COMPLETED"
            )

    finally:
        pipeline.release()
        if os_lock_held_probe is not None:
            os_lock_held_probe.release()


if __name__ == "__main__":
    freeze_support()
    main()
