
import argparse
import gc
import json
import math
import sys

from pathlib import Path
from datetime import datetime, timezone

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
from trainer import TrainingEngine, print_epoch_summary


class SyntheticImageDataset(Dataset):
    def __init__(self, num_samples=9, seed=42):
        generator = torch.Generator().manual_seed(seed)

        self.images = torch.randn(
            num_samples, 3, 32, 32,
            generator=generator,
        )

        self.labels = torch.randint(
            0, 100, (num_samples,),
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


def create_loader(
    num_samples,
    batch_size,
    pin_memory=False,
):
    return DataLoader(
        SyntheticImageDataset(num_samples),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=pin_memory,
        drop_last=False,
    )


def header(title):
    print("\n" + "=" * 70)
    print(f"TITAN - {title}")
    print("=" * 70)


def test_gradient_accumulation():
    header("GRADIENT ACCUMULATION EQUIVALENCE")

    torch.manual_seed(42)

    model_a = nn.Sequential(
        nn.Flatten(),
        nn.Linear(3072, 100),
    )

    model_b = nn.Sequential(
        nn.Flatten(),
        nn.Linear(3072, 100),
    )

    model_b.load_state_dict(model_a.state_dict())

    common = {
        "device": "cpu",
        "epochs": 2,
        "warmup_epochs": 0,
        "num_workers": 0,
        "persistent_workers": False,
        "pin_memory": False,
        "precision": "fp32",
        "drop_path_rate": 0.0,
    }

    config_a = get_training_config(
        "convnext_tiny",
        batch_size=7,
        accumulation_steps=1,
        **common,
    )

    config_b = get_training_config(
        "convnext_tiny",
        batch_size=3,
        accumulation_steps=3,
        **common,
    )

    loader_a = create_loader(7, 7)
    loader_b = create_loader(7, 3)

    optimizer_a, _ = build_optimizer(model_a, config_a)
    optimizer_b, _ = build_optimizer(model_b, config_b)

    scheduler_a, _ = build_scheduler(
        optimizer_a, config_a, len(loader_a)
    )

    scheduler_b, _ = build_scheduler(
        optimizer_b, config_b, len(loader_b)
    )

    engine_a = TrainingEngine(
        model_a,
        optimizer_a,
        scheduler_a,
        build_loss(config_a),
        config_a,
        progress_interval=0,
    )

    engine_b = TrainingEngine(
        model_b,
        optimizer_b,
        scheduler_b,
        build_loss(config_b),
        config_b,
        progress_interval=0,
    )

    result_a = engine_a.train_epoch(loader_a, epoch=1)
    result_b = engine_b.train_epoch(loader_b, epoch=1)

    assert result_a["successful_updates"] == 1
    assert result_b["successful_updates"] == 1

    assert result_a["update_sample_counts"] == [7]
    assert result_b["update_sample_counts"] == [7]

    assert math.isclose(
        result_a["mean_loss"],
        result_b["mean_loss"],
        rel_tol=1e-5,
        abs_tol=1e-6,
    )

    max_difference = 0.0

    for parameter_a, parameter_b in zip(
        model_a.parameters(),
        model_b.parameters(),
    ):
        torch.testing.assert_close(
            parameter_a,
            parameter_b,
            rtol=1e-4,
            atol=2e-6,
        )

        difference = (
            parameter_a - parameter_b
        ).abs().max().item()

        max_difference = max(
            max_difference,
            difference,
        )

    print("Full Batch: 7 samples")
    print("Accumulated Batches: 3 + 3 + 1")
    print("Maximum Parameter Difference:", max_difference)
    print("Sample-Weighted Accumulation: PASSED")
    print("Unequal Batch Equivalence: PASSED")

    return {
        "max_parameter_difference": max_difference,
        "status": "PASSED",
    }


def test_model_training(model_name, device, precision):
    header(f"TRAINING {model_name.upper()} - {precision.upper()}")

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

    torch.manual_seed(config.seed)

    model = build_model_from_config(config)

    loader = create_loader(
        num_samples=9,
        batch_size=config.batch_size,
        pin_memory=config.pin_memory,
    )

    optimizer, _ = build_optimizer(model, config)

    scheduler, steps = build_scheduler(
        optimizer,
        config,
        batches_per_epoch=len(loader),
    )

    criterion = build_loss(config, training=True)

    engine = TrainingEngine(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        criterion=criterion,
        config=config,
        progress_interval=2,
    )

    tracked = next(
        p for p in model.parameters()
        if p.requires_grad and p.ndim > 1
    )

    before = tracked.detach().clone()

    result = engine.train_epoch(
        loader,
        epoch=1,
    )

    difference = (
        tracked.detach() - before
    ).abs().max().item()

    assert result["total_samples"] == 9
    assert result["total_batches"] == 5
    assert result["expected_updates"] == 3

    assert result["update_sample_counts"] == [4, 4, 1]

    assert (
        result["successful_updates"]
        + result["skipped_updates"]
        == 3
    )

    if precision == "fp32":
        assert result["successful_updates"] == 3
        assert result["skipped_updates"] == 0
    else:
        assert result["successful_updates"] > 0

    assert result["global_step"] == scheduler.completed_updates
    assert math.isfinite(result["mean_loss"])
    assert result["images_per_second"] > 0
    assert difference > 0

    assert all(
        p.grad is None
        for p in model.parameters()
    )

    assert torch.isfinite(tracked).all().item()

    saved_engine_state = engine.state_dict()
    engine.load_state_dict(saved_engine_state)

    assert engine.completed_epochs == 1
    assert engine.global_step == result["global_step"]

    print_epoch_summary(result)

    print("\nParameter Difference:", difference)
    print("Partial Accumulation Group: PASSED")
    print("Gradient Cleanup: PASSED")
    print("Engine State Restoration: PASSED")
    print("Model Training: PASSED")

    result["parameter_difference"] = difference
    result["status"] = "PASSED"

    del tracked, before
    del engine, scheduler, optimizer, model, criterion, loader

    gc.collect()

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()

    return result


def export_report(accumulation, results, device):
    output_dir = PROJECT_ROOT / "outputs" / "training"
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S_%fZ"
    )

    path = output_dir / (
        f"training_engine_validation_{timestamp}.json"
    )

    report = {
        "phase": "9.4",
        "device": str(device),
        "pytorch_version": str(torch.__version__),
        "validation_type": "synthetic_training_test",
        "gradient_accumulation": accumulation,
        "training_results": results,
        "validation_status": "PASSED",
    }

    with path.open("w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=4,
            allow_nan=False,
        )

    print("\nReport:", path)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        choices=("all", *list_models()),
        default="all",
    )

    parser.add_argument(
        "--amp",
        action="store_true",
        help="Additionally test AMP on selected models.",
    )

    args = parser.parse_args()

    torch.manual_seed(42)

    device = torch.device(
        "cuda:0" if torch.cuda.is_available() else "cpu"
    )

    header("CORE TRAINING ENGINE VALIDATION")

    print("Device:", device)
    print("PyTorch:", torch.__version__)

    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    if args.amp and device.type != "cuda":
        raise RuntimeError("AMP test requires CUDA.")

    accumulation = test_gradient_accumulation()

    selected_models = (
        list_models()
        if args.model == "all"
        else (args.model,)
    )

    results = []

    for model_name in selected_models:
        results.append(
            test_model_training(
                model_name,
                device,
                precision="fp32",
            )
        )

        if args.amp:
            results.append(
                test_model_training(
                    model_name,
                    device,
                    precision="amp",
                )
            )

    export_report(
        accumulation,
        results,
        device,
    )

    header("FINAL SUMMARY")

    print("Gradient Accumulation: PASSED")
    print("Unequal Batch Handling: PASSED")
    print("Forward Propagation: PASSED")
    print("Backward Propagation: PASSED")
    print("Optimizer Integration: PASSED")
    print("Scheduler Integration: PASSED")
    print("Metric Aggregation: PASSED")
    print("Engine State Restoration: PASSED")
    print("Training Configurations Validated:", len(results))
    print("Report Export: PASSED")

    print("\nTITAN - CORE TRAINING ENGINE COMPLETED")


if __name__ == "__main__":
    main()
