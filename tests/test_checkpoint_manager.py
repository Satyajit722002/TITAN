
import argparse
import gc
import json
import random
import sys
import tempfile

from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]

for directory in (
    PROJECT_ROOT / "configs",
    PROJECT_ROOT / "src" / "models",
    PROJECT_ROOT / "src" / "losses",
    PROJECT_ROOT / "src" / "metrics",
    PROJECT_ROOT / "src" / "optimizers",
    PROJECT_ROOT / "src" / "engine",
):
    sys.path.insert(0, str(directory))

from training_config import get_training_config
from model_registry import list_models, build_model_from_config
from classification_loss import build_loss
from optimizer import build_optimizer
from scheduler import build_scheduler
from trainer import TrainingEngine
from validator import ValidationEngine

from checkpoint_manager import (
    CheckpointManager,
    capture_rng_state,
    restore_rng_state,
    atomic_torch_save,
)


class SyntheticDataset(Dataset):
    def __init__(self, samples=5, seed=42):
        generator = torch.Generator().manual_seed(seed)

        self.images = torch.randn(
            samples, 3, 32, 32,
            generator=generator,
        )

        self.labels = torch.randint(
            0, 100, (samples,),
            generator=generator,
        )

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return {
            "image": self.images[index],
            "label": self.labels[index],
            "index": index,
        }


def header(title):
    print("\n" + "=" * 70)
    print(f"TITAN - {title}")
    print("=" * 70)


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def create_loader(
    config,
    seed=42,
    shuffle=True,
):
    return DataLoader(
        SyntheticDataset(seed=seed),
        batch_size=config.batch_size,
        shuffle=shuffle,
        generator=torch.Generator().manual_seed(seed),
        num_workers=0,
        pin_memory=config.pin_memory,
        drop_last=False,
    )


def build_components(config, loader, toy_model=False):
    if toy_model:
        model = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.2),
            nn.Linear(3072, 100),
        ).to(config.device)
    else:
        model = build_model_from_config(config)

    optimizer, _ = build_optimizer(
        model,
        config,
    )

    scheduler, _ = build_scheduler(
        optimizer,
        config,
        batches_per_epoch=len(loader),
    )

    engine = TrainingEngine(
        model,
        optimizer,
        scheduler,
        build_loss(config, training=True),
        config,
        progress_interval=0,
    )

    return model, optimizer, scheduler, engine


def run_epoch(components, train_loader, val_loader, epoch):
    model, optimizer, scheduler, engine = components

    train_result = engine.train_epoch(
        train_loader,
        epoch=epoch,
    )

    validator = ValidationEngine(
        model,
        engine.config,
        progress_interval=0,
    )

    validation_result = validator.validate_epoch(
        val_loader,
        epoch=epoch,
        include_confusion_matrix=False,
    )

    return train_result, validation_result


def clone_model_state(model):
    return {
        name: tensor.detach().cpu().clone()
        for name, tensor in model.state_dict().items()
    }


def assert_model_state(model, expected, exact=True):
    actual = model.state_dict()

    assert actual.keys() == expected.keys()

    for name, tensor in actual.items():
        torch.testing.assert_close(
            tensor.detach().cpu(),
            expected[name],
            rtol=0 if exact else 1e-5,
            atol=0 if exact else 1e-6,
        )


def assert_nested_equal(actual, expected):
    if isinstance(expected, torch.Tensor):
        torch.testing.assert_close(
            actual.detach().cpu(),
            expected.detach().cpu(),
            rtol=0,
            atol=0,
        )

    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys()

        for key in expected:
            assert_nested_equal(
                actual[key],
                expected[key],
            )

    elif isinstance(expected, (tuple, list)):
        assert len(actual) == len(expected)

        for a, b in zip(actual, expected):
            assert_nested_equal(a, b)

    else:
        assert actual == expected


def test_rng_restoration():
    header("RANDOM STATE RESTORATION")

    seed_everything(42)

    state = capture_rng_state()

    expected_python = random.random()
    expected_numpy = np.random.rand(5)
    expected_torch = torch.rand(5)

    expected_cuda = (
        torch.rand(5, device="cuda:0")
        if torch.cuda.is_available()
        else None
    )

    restore_rng_state(state)

    assert random.random() == expected_python

    np.testing.assert_array_equal(
        np.random.rand(5),
        expected_numpy,
    )

    assert torch.equal(
        torch.rand(5),
        expected_torch,
    )

    if expected_cuda is not None:
        assert torch.equal(
            torch.rand(5, device="cuda:0"),
            expected_cuda,
        )

    print("Python RNG: PASSED")
    print("NumPy RNG: PASSED")
    print("PyTorch RNG: PASSED")

    if expected_cuda is not None:
        print("CUDA RNG: PASSED")


def test_atomic_save(directory):
    header("ATOMIC CHECKPOINT WRITING")

    path = Path(directory) / "atomic_test.pt"

    atomic_torch_save(
        {"value": torch.tensor([1, 2, 3])},
        path,
    )

    atomic_torch_save(
        {"value": torch.tensor([4, 5, 6])},
        path,
    )

    payload = torch.load(
        path,
        map_location="cpu",
        weights_only=True,
    )

    assert payload["value"].tolist() == [4, 5, 6]

    assert not list(
        Path(directory).glob("*.tmp")
    )

    print("Checkpoint Replacement: PASSED")
    print("Temporary File Cleanup: PASSED")


def test_exact_training_recovery(directory):
    header("EXACT TRAINING RECOVERY - CPU")

    seed_everything(42)

    config = get_training_config(
        "convnext_tiny",
        device="cpu",
        precision="fp32",
        batch_size=2,
        accumulation_steps=2,
        epochs=4,
        warmup_epochs=0,
        num_workers=0,
        persistent_workers=False,
        pin_memory=False,
        checkpoint_interval=1,
    )

    loader = create_loader(config)

    val_loader = create_loader(
        config,
        seed=123,
        shuffle=False,
    )

    components = build_components(
        config,
        loader,
        toy_model=True,
    )

    model, optimizer, scheduler, engine = components

    manager = CheckpointManager(
        config,
        output_dir=directory,
        keep_last=2,
    )

    train_result, val_result = run_epoch(
        components,
        loader,
        val_loader,
        epoch=1,
    )

    history = [{
        "epoch": 1,
        "train_loss": train_result["mean_loss"],
        "validation_loss": val_result["mean_loss"],
    }]

    manager.save(
        1,
        model,
        optimizer,
        scheduler,
        engine,
        train_result,
        val_result,
        history=history,
        train_loader=loader,
    )

    saved_model_state = clone_model_state(model)

    # Continue uninterrupted for the reference result.
    reference_train, _ = run_epoch(
        components,
        loader,
        val_loader,
        epoch=2,
    )

    reference_state = clone_model_state(model)

    reference_step = engine.global_step

    reference_lr = scheduler.get_last_lr()

    # Construct a completely new training session.
    restored_loader = create_loader(config)

    restored_components = build_components(
        config,
        restored_loader,
        toy_model=True,
    )

    (
        restored_model,
        restored_optimizer,
        restored_scheduler,
        restored_engine,
    ) = restored_components

    restored_manager = CheckpointManager(
        config,
        output_dir=directory,
        keep_last=2,
    )

    recovery = restored_manager.restore(
        restored_model,
        restored_optimizer,
        restored_scheduler,
        restored_engine,
        train_loader=restored_loader,
    )

    assert recovery["restored_epoch"] == 1
    assert recovery["next_epoch"] == 2
    assert recovery["history"] == history

    assert_model_state(
        restored_model,
        saved_model_state,
    )

    recovered_train, _ = run_epoch(
        restored_components,
        restored_loader,
        val_loader,
        epoch=recovery["next_epoch"],
    )

    assert_model_state(
        restored_model,
        reference_state,
    )

    assert (
        recovered_train["mean_loss"]
        == reference_train["mean_loss"]
    )

    assert restored_engine.global_step == reference_step

    assert (
        restored_scheduler.get_last_lr()
        == reference_lr
    )

    assert_nested_equal(
        restored_optimizer.state_dict(),
        optimizer.state_dict(),
    )

    print("Model Restoration: PASSED")
    print("Optimizer Restoration: PASSED")
    print("Scheduler Restoration: PASSED")
    print("DataLoader Generator Restoration: PASSED")
    print("Training History Restoration: PASSED")
    print("Exact Continued Training Equivalence: PASSED")

    return {
        "exact_model_equivalence": True,
        "exact_optimizer_equivalence": True,
        "global_step": reference_step,
        "status": "PASSED",
    }


def test_retention_and_best_model(directory):
    header("BEST MODEL AND CHECKPOINT RETENTION")

    seed_everything(42)

    config = get_training_config(
        "convnext_tiny",
        device="cpu",
        batch_size=2,
        accumulation_steps=2,
        epochs=4,
        warmup_epochs=0,
        num_workers=0,
        persistent_workers=False,
        pin_memory=False,
        checkpoint_interval=1,
    )

    loader = create_loader(config)

    components = build_components(
        config,
        loader,
        toy_model=True,
    )

    model, optimizer, scheduler, engine = components

    manager = CheckpointManager(
        config,
        output_dir=directory,
        keep_last=2,
    )

    best_state = None

    # Inject synthetic validation scores to test
    # checkpoint selection independently of learning.
    scores = [20.0, 45.0, 35.0, 40.0]

    for epoch, accuracy in enumerate(scores, start=1):
        train_result = engine.train_epoch(
            loader,
            epoch=epoch,
        )

        validation_result = {
            "epoch": epoch,
            "top1_accuracy": accuracy,
        }

        manager.save(
            epoch,
            model,
            optimizer,
            scheduler,
            engine,
            train_result,
            validation_result,
            train_loader=loader,
        )

        if epoch == 2:
            best_state = clone_model_state(model)

    assert manager.best_accuracy == 45.0
    assert manager.best_epoch == 2

    latest = manager.read_checkpoint("latest")
    best = manager.read_checkpoint("best")

    assert latest["epoch"] == 4
    assert best["epoch"] == 2

    periodic_files = sorted(
        Path(directory).glob("epoch_*.pt")
    )

    assert [
        path.name for path in periodic_files
    ] == [
        "epoch_0003.pt",
        "epoch_0004.pt",
    ]

    manager.load_model_weights(
        model,
        checkpoint="best",
    )

    assert_model_state(model, best_state)
    assert not model.training

    print("Latest Checkpoint: PASSED")
    print("Best Checkpoint Selection: PASSED")
    print("Best Model Weight Restoration: PASSED")
    print("Old Checkpoint Pruning: PASSED")

    return manager.storage_summary()


def test_real_model_recovery(
    directory,
    model_name,
    device,
    precision,
):
    header(
        f"CHECKPOINT RECOVERY - "
        f"{model_name.upper()} - {precision.upper()}"
    )

    seed_everything(42)

    config = get_training_config(
        model_name,
        device=str(device),
        precision=precision,
        batch_size=2,
        accumulation_steps=2,
        epochs=2,
        warmup_epochs=0,
        num_workers=0,
        persistent_workers=False,
        pin_memory=device.type == "cuda",
    )

    loader = create_loader(config)

    val_loader = create_loader(
        config,
        seed=123,
        shuffle=False,
    )

    components = build_components(config, loader)

    model, optimizer, scheduler, engine = components

    train_result, val_result = run_epoch(
        components,
        loader,
        val_loader,
        epoch=1,
    )

    assert train_result["successful_updates"] > 0

    manager = CheckpointManager(
        config,
        output_dir=directory,
        keep_last=0,
    )

    save_result = manager.save(
        1,
        model,
        optimizer,
        scheduler,
        engine,
        train_result,
        val_result,
        train_loader=loader,
    )

    expected_state = clone_model_state(model)

    expected_step = engine.global_step
    expected_lr = scheduler.get_last_lr()
    expected_engine_state = engine.state_dict()

    # Release the original model before constructing
    # another model to minimize GPU memory pressure.
    del components, model, optimizer, scheduler, engine

    gc.collect()

    if device.type == "cuda":
        torch.cuda.empty_cache()

    restored_loader = create_loader(config)

    restored_components = build_components(
        config,
        restored_loader,
    )

    model, optimizer, scheduler, engine = (
        restored_components
    )

    recovery = manager.restore(
        model,
        optimizer,
        scheduler,
        engine,
        train_loader=restored_loader,
    )

    assert_model_state(model, expected_state)

    assert engine.global_step == expected_step
    assert scheduler.get_last_lr() == expected_lr

    assert_nested_equal(
        engine.state_dict(),
        expected_engine_state,
    )

    payload = manager.read_checkpoint("latest")

    assert_nested_equal(
        optimizer.state_dict(),
        payload["optimizer_state_dict"],
    )

    del payload

    resumed_train, _ = run_epoch(
        restored_components,
        restored_loader,
        val_loader,
        epoch=recovery["next_epoch"],
    )

    assert engine.completed_epochs == 2
    assert engine.global_step > expected_step

    assert (
        resumed_train["successful_updates"] > 0
    )

    print("Disk Checkpoint Recovery: PASSED")
    print("Model Parameter Integrity: PASSED")
    print("Optimizer State Integrity: PASSED")
    print("Scheduler State Integrity: PASSED")
    print("AMP Scaler State Integrity: PASSED")
    print("Resumed Training: PASSED")

    result = {
        "model": model_name,
        "precision": precision,
        "checkpoint_size_mib":
            save_result["checkpoint_size_mib"],
        "restored_global_step": expected_step,
        "final_global_step": engine.global_step,
        "status": "PASSED",
    }

    del restored_components
    del model, optimizer, scheduler, engine
    del expected_state

    gc.collect()

    if device.type == "cuda":
        torch.cuda.empty_cache()

    return result


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        choices=("all", *list_models()),
        default="convnext_tiny",
    )

    parser.add_argument(
        "--amp",
        action="store_true",
    )

    args = parser.parse_args()

    device = torch.device(
        "cuda:0" if torch.cuda.is_available() else "cpu"
    )

    if args.amp and device.type != "cuda":
        raise RuntimeError("AMP requires CUDA.")

    header("CHECKPOINT MANAGEMENT VALIDATION")

    print("Device:", device)
    print("PyTorch:", torch.__version__)

    test_rng_restoration()

    results = []

    with tempfile.TemporaryDirectory(
        prefix="titan_checkpoint_test_"
    ) as temporary_directory:

        root = Path(temporary_directory)

        test_atomic_save(root)

        exact_recovery = test_exact_training_recovery(
            root / "exact_recovery"
        )

        retention = test_retention_and_best_model(
            root / "retention"
        )

        selected_models = (
            list_models()
            if args.model == "all"
            else (args.model,)
        )

        for model_name in selected_models:
            precisions = (
                ("fp32", "amp")
                if args.amp
                else ("fp32",)
            )

            for precision in precisions:
                with tempfile.TemporaryDirectory(
                    dir=root
                ) as model_directory:

                    results.append(
                        test_real_model_recovery(
                            model_directory,
                            model_name,
                            device,
                            precision,
                        )
                    )

    output_dir = PROJECT_ROOT / "outputs" / "training"
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S_%fZ"
    )

    report_path = output_dir / (
        f"checkpoint_validation_{timestamp}.json"
    )

    report = {
        "phase": "9.6",
        "device": str(device),
        "pytorch_version": str(torch.__version__),
        "exact_recovery": exact_recovery,
        "retention_test": retention,
        "model_recovery_tests": results,
        "temporary_checkpoints_removed": True,
        "validation_status": "PASSED",
    }

    with report_path.open("w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=4,
            allow_nan=False,
        )

    header("FINAL SUMMARY")

    print("Random State Restoration: PASSED")
    print("Atomic Checkpoint Writing: PASSED")
    print("Model State Restoration: PASSED")
    print("Optimizer State Restoration: PASSED")
    print("Scheduler State Restoration: PASSED")
    print("DataLoader State Restoration: PASSED")
    print("Exact CPU Training Recovery: PASSED")
    print("Best Model Preservation: PASSED")
    print("Checkpoint Retention: PASSED")
    print("Resumed Model Training: PASSED")
    print("Temporary Checkpoint Cleanup: PASSED")

    print("Configurations Validated:", len(results))
    print("Report:", report_path)

    print(
        "\nTITAN - CHECKPOINT MANAGEMENT COMPLETED"
    )


if __name__ == "__main__":
    main()
