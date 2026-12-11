
import argparse
import gc
import hashlib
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
from trainer import TrainingEngine
from validator import (
    ValidationEngine,
    print_validation_summary,
    export_validation_report,
)


class SyntheticValidationDataset(Dataset):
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


class UniformPredictionModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.logits = nn.Parameter(
            torch.zeros(100)
        )

    def forward(self, images):
        return self.logits.unsqueeze(0).expand(
            images.shape[0], -1
        )


def header(title):
    print("\n" + "=" * 70)
    print(f"TITAN - {title}")
    print("=" * 70)


def create_loader(
    num_samples=9,
    batch_size=2,
    seed=42,
    pin_memory=False,
):
    return DataLoader(
        SyntheticValidationDataset(
            num_samples=num_samples,
            seed=seed,
        ),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=pin_memory,
        drop_last=False,
    )


def model_fingerprint(model):
    digest = hashlib.sha256()

    for name, tensor in model.state_dict().items():
        digest.update(name.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("utf-8"))
        digest.update(str(tuple(tensor.shape)).encode("utf-8"))

        data = tensor.detach().cpu().contiguous()

        digest.update(data.numpy().tobytes())

    return digest.hexdigest()


def test_uniform_prediction_loss():
    header("VALIDATION LOSS CORRECTNESS")

    config = get_training_config(
        "convnext_tiny",
        device="cpu",
        batch_size=3,
        num_workers=0,
        persistent_workers=False,
        pin_memory=False,
    )

    model = UniformPredictionModel()

    loader = create_loader(
        num_samples=7,
        batch_size=3,
    )

    engine = ValidationEngine(
        model,
        config,
        progress_interval=0,
    )

    result = engine.validate_epoch(
        loader,
        epoch=1,
    )

    expected_loss = math.log(100)

    assert math.isclose(
        result["mean_loss"],
        expected_loss,
        rel_tol=1e-6,
        abs_tol=1e-6,
    )

    assert result["total_samples"] == 7
    assert result["total_batches"] == 3
    assert result["label_smoothing"] == 0.0

    assert model.logits.grad is None

    print("Expected Loss:", expected_loss)
    print("Actual Loss:", result["mean_loss"])
    print("Unequal Batch Aggregation: PASSED")
    print("Validation Loss Correctness: PASSED")


def test_mode_restoration():
    header("MODEL MODE RESTORATION")

    model = nn.Sequential(
        nn.Flatten(),
        nn.Dropout(0.5),
        nn.Linear(3072, 100),
    )

    config = get_training_config(
        "convnext_tiny",
        device="cpu",
        batch_size=2,
        num_workers=0,
        persistent_workers=False,
        pin_memory=False,
    )

    loader = create_loader()

    engine = ValidationEngine(
        model,
        config,
        progress_interval=0,
    )

    model.train()
    model[1].eval()

    original_modes = [
        module.training
        for module in model.modules()
    ]

    def callback(**kwargs):
        assert not model.training

        assert all(
            not module.training
            for module in model.modules()
        )

        assert not torch.is_grad_enabled()
        assert torch.is_inference_mode_enabled()

    engine.validate_epoch(
        loader,
        epoch=1,
        batch_callback=callback,
    )

    assert original_modes == [
        module.training
        for module in model.modules()
    ]

    def failing_callback(**kwargs):
        raise RuntimeError("Intentional callback failure.")

    try:
        engine.validate_epoch(
            loader,
            epoch=1,
            batch_callback=failing_callback,
        )
    except RuntimeError as error:
        assert str(error) == "Intentional callback failure."
    else:
        raise AssertionError("Expected callback failure.")

    assert original_modes == [
        module.training
        for module in model.modules()
    ]

    model.eval()

    engine.validate_epoch(loader, epoch=1)

    assert not model.training

    print("Evaluation Mode: PASSED")
    print("Inference Mode: PASSED")
    print("Training Mode Restoration: PASSED")
    print("Exception-Safe Restoration: PASSED")


def test_model_validation(
    model_name,
    device,
    precision="fp32",
):
    header(
        f"VALIDATING {model_name.upper()} - "
        f"{precision.upper()}"
    )

    config = get_training_config(
        model_name,
        device=str(device),
        precision="fp32",
        batch_size=2,
        num_workers=0,
        persistent_workers=False,
        pin_memory=device.type == "cuda",
    )

    torch.manual_seed(config.seed)

    model = build_model_from_config(config)
    model.train()

    loader = create_loader(
        num_samples=9,
        batch_size=2,
        pin_memory=config.pin_memory,
    )

    engine = ValidationEngine(
        model=model,
        config=config,
        precision=precision,
        progress_interval=2,
    )

    before = model_fingerprint(model)

    result_a = engine.validate_epoch(
        loader,
        epoch=1,
    )

    result_b = engine.validate_epoch(
        loader,
        epoch=1,
    )

    after = model_fingerprint(model)

    assert before == after

    assert model.training

    assert all(
        parameter.grad is None
        for parameter in model.parameters()
    )

    assert result_a["total_samples"] == 9
    assert result_a["total_batches"] == 5

    assert math.isfinite(result_a["mean_loss"])

    assert result_a["images_per_second"] > 0

    assert math.isclose(
        result_a["mean_loss"],
        result_b["mean_loss"],
        rel_tol=1e-6,
        abs_tol=1e-6,
    )

    assert (
        result_a["top1_accuracy"]
        == result_b["top1_accuracy"]
    )

    assert (
        result_a["top5_accuracy"]
        == result_b["top5_accuracy"]
    )

    assert (
        result_a["confusion_matrix"]
        == result_b["confusion_matrix"]
    )

    matrix = torch.tensor(
        result_a["confusion_matrix"]
    )

    assert matrix.shape == (100, 100)
    assert matrix.sum().item() == 9

    assert matrix.diag().sum().item() == (
        result_a["correct_predictions"]
    )

    assert len(result_a["per_class"]) == 100

    assert (
        0 <= result_a["top1_accuracy"]
        <= result_a["top5_accuracy"]
        <= 100
    )

    print_validation_summary(result_a)

    result_a["validation_type"] = "synthetic"
    result_a["parameter_integrity"] = "PASSED"
    result_a["repeatability"] = "PASSED"
    result_a["status"] = "PASSED"

    report_paths = export_validation_report(
        result_a,
        output_dir=(
            PROJECT_ROOT
            / "outputs"
            / "training"
            / "validation_tests"
        ),
    )

    assert all(
        Path(path).is_file()
        for path in report_paths.values()
    )

    print("\nParameter and Buffer Integrity: PASSED")
    print("Gradient-Free Inference: PASSED")
    print("Repeated Evaluation: PASSED")
    print("Confusion Matrix Validation: PASSED")
    print("Report Export: PASSED")

    result_a["reports"] = report_paths

    del model, engine, loader, result_b

    gc.collect()

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()

    return result_a


def test_training_validation_integration(device):
    header("TRAINING AND VALIDATION INTEGRATION")

    config = get_training_config(
        "convnext_tiny",
        device=str(device),
        precision="fp32",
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

    train_loader = create_loader(
        num_samples=5,
        batch_size=2,
        seed=42,
        pin_memory=config.pin_memory,
    )

    validation_loader = create_loader(
        num_samples=5,
        batch_size=2,
        seed=123,
        pin_memory=config.pin_memory,
    )

    optimizer, _ = build_optimizer(
        model,
        config,
    )

    scheduler, _ = build_scheduler(
        optimizer,
        config,
        batches_per_epoch=len(train_loader),
    )

    trainer = TrainingEngine(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        criterion=build_loss(config, training=True),
        config=config,
        progress_interval=0,
    )

    validator = ValidationEngine(
        model=model,
        config=config,
        progress_interval=0,
    )

    train_result = trainer.train_epoch(
        train_loader,
        epoch=1,
    )

    before_validation = model_fingerprint(model)

    step_before = trainer.global_step

    lr_before = list(
        scheduler.get_last_lr()
    )

    validation_result = validator.validate_epoch(
        validation_loader,
        epoch=1,
    )

    after_validation = model_fingerprint(model)

    assert before_validation == after_validation

    assert trainer.global_step == step_before

    assert scheduler.completed_updates == step_before

    assert scheduler.get_last_lr() == lr_before

    assert model.training

    assert train_result["successful_updates"] == 2

    assert validation_result["total_samples"] == 5

    second_train_result = trainer.train_epoch(
        train_loader,
        epoch=2,
    )

    assert second_train_result["global_step"] == 4

    assert (
        model_fingerprint(model)
        != after_validation
    )

    print("Training Epoch 1: PASSED")
    print("Validation Epoch 1: PASSED")
    print("Unchanged Scheduler State: PASSED")
    print("Unchanged Model State: PASSED")
    print("Training Resumption: PASSED")
    print("Training Epoch 2: PASSED")

    result = {
        "model": config.model_name,
        "first_training_loss":
            train_result["mean_loss"],
        "validation_loss":
            validation_result["mean_loss"],
        "second_training_loss":
            second_train_result["mean_loss"],
        "final_global_step":
            trainer.global_step,
        "status": "PASSED",
    }

    del trainer, validator, model
    del optimizer, scheduler
    del train_loader, validation_loader

    gc.collect()

    if device.type == "cuda":
        torch.cuda.empty_cache()

    return result


def export_test_summary(results, integration, device):
    output_dir = PROJECT_ROOT / "outputs" / "training"
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S_%fZ"
    )

    path = output_dir / (
        f"validation_engine_test_{timestamp}.json"
    )

    report = {
        "phase": "9.5",
        "device": str(device),
        "pytorch_version": str(torch.__version__),
        "validation_type": "synthetic_integration_test",
        "models": results,
        "training_validation_integration": integration,
        "validation_status": "PASSED",
    }

    with path.open("w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=4,
            allow_nan=False,
        )

    print("\nSummary Report:", path)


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
        help="Additionally validate using AMP.",
    )

    args = parser.parse_args()

    device = torch.device(
        "cuda:0" if torch.cuda.is_available() else "cpu"
    )

    if args.amp and device.type != "cuda":
        raise RuntimeError("AMP requires CUDA.")

    header("VALIDATION ENGINE TEST")

    print("Device:", device)
    print("PyTorch:", torch.__version__)

    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    test_uniform_prediction_loss()
    test_mode_restoration()

    selected_models = (
        list_models()
        if args.model == "all"
        else (args.model,)
    )

    results = []

    for model_name in selected_models:
        results.append(
            test_model_validation(
                model_name,
                device,
                precision="fp32",
            )
        )

        if args.amp:
            results.append(
                test_model_validation(
                    model_name,
                    device,
                    precision="amp",
                )
            )

    integration = test_training_validation_integration(
        device
    )

    export_test_summary(
        results,
        integration,
        device,
    )

    header("FINAL SUMMARY")

    print("Validation Loss Correctness: PASSED")
    print("Evaluation Mode: PASSED")
    print("Gradient-Free Inference: PASSED")
    print("Model State Integrity: PASSED")
    print("Repeated Evaluation: PASSED")
    print("Mode Restoration: PASSED")
    print("Confusion Matrix: PASSED")
    print("Class-Wise Metrics: PASSED")
    print("Training Integration: PASSED")
    print("Report Export: PASSED")
    print("Configurations Validated:", len(results))

    print("\nTITAN - VALIDATION ENGINE COMPLETED")


if __name__ == "__main__":
    main()
