
import copy
import gc
import json
import math
import sys

from pathlib import Path
from datetime import datetime, timezone

import torch
import torch.nn as nn


PROJECT_ROOT = Path(__file__).resolve().parents[1]

for directory in (
    PROJECT_ROOT / "configs",
    PROJECT_ROOT / "src" / "models",
    PROJECT_ROOT / "src" / "losses",
    PROJECT_ROOT / "src" / "optimizers",
):
    sys.path.insert(0, str(directory))


from training_config import get_training_config
from model_registry import list_models, build_model_from_config
from classification_loss import build_loss

from optimizer import (
    build_optimizer,
    build_parameter_groups,
    clip_gradients,
    get_optimizer_memory,
    print_optimizer_summary,
)

from scheduler import (
    WarmupCosineScheduler,
    calculate_training_steps,
    build_scheduler,
)


def header(title):
    print("\n" + "=" * 70)
    print(f"TITAN - {title}")
    print("=" * 70)


def test_parameter_groups():
    header("PARAMETER GROUPING")

    model = nn.Sequential(
        nn.Linear(10, 20),
        nn.LayerNorm(20),
        nn.Linear(20, 5),
    )

    groups, summary = build_parameter_groups(model)

    assert len(groups) == 2

    assert summary["decay_parameters"] == 300
    assert summary["no_decay_parameters"] == 65
    assert summary["total_parameters"] == 365

    assert groups[0]["weight_decay"] == 0.05
    assert groups[1]["weight_decay"] == 0.0

    print("Selective Weight Decay: PASSED")
    print("Parameter Coverage: PASSED")
    print("Duplicate Parameter Prevention: PASSED")


def test_training_steps():
    header("TRAINING STEP CALCULATION")

    steps = calculate_training_steps(
        batches_per_epoch=1407,
        epochs=100,
        accumulation_steps=1,
        warmup_epochs=5,
    )

    assert steps["updates_per_epoch"] == 1407
    assert steps["total_updates"] == 140700
    assert steps["warmup_updates"] == 7035

    accumulated = calculate_training_steps(
        batches_per_epoch=1407,
        epochs=100,
        accumulation_steps=4,
        warmup_epochs=5,
    )

    assert accumulated["updates_per_epoch"] == 352
    assert accumulated["total_updates"] == 35200
    assert accumulated["warmup_updates"] == 1760

    print("Standard Update Calculation: PASSED")
    print("Gradient Accumulation Calculation: PASSED")
    print("Partial Accumulation Group: PASSED")


def test_scheduler():
    header("LEARNING RATE SCHEDULER")

    model = nn.Linear(10, 5)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-4,
    )

    scheduler = WarmupCosineScheduler(
        optimizer,
        total_updates=100,
        warmup_updates=10,
        min_lr=1e-6,
    )

    learning_rates = []

    for _ in range(100):
        learning_rates.append(
            scheduler.get_last_lr()[0]
        )

        optimizer.step()
        scheduler.step()

    assert scheduler.completed_updates == 100

    assert math.isclose(
        learning_rates[9],
        1e-4,
        rel_tol=1e-9,
    )

    assert math.isclose(
        learning_rates[-1],
        1e-6,
        rel_tol=1e-9,
    )

    assert all(
        a <= b
        for a, b in zip(
            learning_rates[:9],
            learning_rates[1:10],
        )
    )

    assert all(
        a >= b
        for a, b in zip(
            learning_rates[10:-1],
            learning_rates[11:],
        )
    )

    assert all(
        math.isfinite(lr) and lr > 0
        for lr in learning_rates
    )

    print("Initial LR:", learning_rates[0])
    print("Peak LR:", max(learning_rates))
    print("Final LR:", learning_rates[-1])

    print("Linear Warmup: PASSED")
    print("Cosine Decay: PASSED")
    print("Update Budget: PASSED")

    return learning_rates


def test_gradient_clipping():
    header("GRADIENT CLIPPING")

    model = nn.Linear(2, 1, bias=False)

    model.weight.grad = torch.tensor([
        [3.0, 4.0]
    ])

    original_norm = clip_gradients(
        model,
        max_norm=1.0,
    )

    final_norm = model.weight.grad.norm().item()

    assert math.isclose(
        original_norm.item(),
        5.0,
        rel_tol=1e-6,
    )

    assert math.isclose(
        final_norm,
        1.0,
        rel_tol=1e-5,
    )

    print("Original Gradient Norm:", original_norm.item())
    print("Clipped Gradient Norm:", final_norm)

    model.weight.grad.fill_(float("inf"))

    try:
        clip_gradients(model, max_norm=1.0)
    except RuntimeError:
        print("Non-finite Gradient Rejection: PASSED")
    else:
        raise AssertionError("Infinite gradient accepted.")

    print("Gradient Clipping: PASSED")


def test_state_restoration():
    header("OPTIMIZER AND SCHEDULER RESTORATION")

    torch.manual_seed(42)

    model = nn.Linear(4, 3)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-4,
        foreach=False,
    )

    scheduler = WarmupCosineScheduler(
        optimizer,
        total_updates=20,
        warmup_updates=4,
    )

    inputs = torch.randn(8, 4)
    targets = torch.randn(8, 3)

    def update(model, optimizer, scheduler):
        optimizer.zero_grad(set_to_none=True)

        loss = nn.functional.mse_loss(
            model(inputs),
            targets,
        )

        loss.backward()
        optimizer.step()
        scheduler.step()

        return loss.detach()

    for _ in range(5):
        update(model, optimizer, scheduler)

    saved = copy.deepcopy({
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
    })

    restored_model = nn.Linear(4, 3)

    restored_optimizer = torch.optim.AdamW(
        restored_model.parameters(),
        lr=1e-4,
        foreach=False,
    )

    restored_scheduler = WarmupCosineScheduler(
        restored_optimizer,
        total_updates=20,
        warmup_updates=4,
    )

    restored_model.load_state_dict(saved["model"])
    restored_optimizer.load_state_dict(saved["optimizer"])
    restored_scheduler.load_state_dict(saved["scheduler"])

    assert (
        restored_scheduler.completed_updates
        == scheduler.completed_updates
    )

    assert (
        restored_scheduler.get_last_lr()
        == scheduler.get_last_lr()
    )

    reference_loss = update(
        model, optimizer, scheduler
    )

    restored_loss = update(
        restored_model,
        restored_optimizer,
        restored_scheduler,
    )

    torch.testing.assert_close(
        reference_loss,
        restored_loss,
        rtol=0,
        atol=0,
    )

    for original, restored in zip(
        model.parameters(),
        restored_model.parameters(),
    ):
        torch.testing.assert_close(
            original,
            restored,
            rtol=0,
            atol=0,
        )

    print("Optimizer State Restoration: PASSED")
    print("Scheduler State Restoration: PASSED")
    print("Continued Training Equivalence: PASSED")


def test_model_integration(device):
    header("TITAN MODEL OPTIMIZATION")

    results = []

    for model_name in list_models():
        print(f"\nValidating: {model_name}")

        config = get_training_config(
            model_name,
            device=str(device),
        )

        model = build_model_from_config(config)

        optimizer, summary = build_optimizer(
            model,
            config,
        )

        scheduler, steps = build_scheduler(
            optimizer,
            config,
            batches_per_epoch=10,
        )

        criterion = build_loss(
            config,
            training=True,
        )

        print_optimizer_summary(optimizer, summary)

        model.train()

        images = torch.randn(
            2, 3, 32, 32,
            device=device,
        )

        targets = torch.randint(
            0, 100, (2,),
            device=device,
        )

        tracked_parameter = next(
            p for p in model.parameters()
            if p.requires_grad and p.ndim > 1
        )

        before = tracked_parameter.detach().clone()

        optimizer.zero_grad(set_to_none=True)

        logits = model(images)
        loss = criterion(logits, targets)

        assert torch.isfinite(loss).item()

        loss.backward()

        assert all(
            p.grad is not None
            for p in model.parameters()
            if p.requires_grad
        )

        gradient_norm = clip_gradients(
            model,
            config.gradient_clip_norm,
        )

        assert gradient_norm.item() > 0

        lr_before = scheduler.get_last_lr()[0]

        optimizer.step()
        scheduler.step()

        lr_after = scheduler.get_last_lr()[0]

        weight_difference = (
            tracked_parameter.detach() - before
        ).abs().max().item()

        assert weight_difference > 0
        assert scheduler.completed_updates == 1
        assert lr_after >= lr_before

        memory = get_optimizer_memory(optimizer)

        assert memory["state_memory_bytes"] > 0

        results.append({
            "model": model_name,
            "parameters": summary["total_parameters"],
            "decay_parameters": summary["decay_parameters"],
            "no_decay_parameters": summary["no_decay_parameters"],
            "synthetic_loss": loss.item(),
            "gradient_norm_before_clipping":
                gradient_norm.item(),
            "learning_rate_before": lr_before,
            "learning_rate_after": lr_after,
            "weight_difference": weight_difference,
            "optimizer_memory": memory,
            "status": "PASSED",
        })

        print(f"Loss: {loss.item():.6f}")
        print(f"Gradient Norm: {gradient_norm.item():.6f}")
        print(f"LR Before: {lr_before:.10f}")
        print(f"LR After: {lr_after:.10f}")
        print(f"Weight Difference: {weight_difference:.10f}")

        print(
            f"Optimizer State Memory: "
            f"{memory['state_memory_mib']:.2f} MiB"
        )

        print("Model Optimization: PASSED")

        optimizer.zero_grad(set_to_none=True)

        del scheduler, optimizer, model, criterion
        del tracked_parameter, before, gradient_norm
        del images, targets, logits, loss

        gc.collect()

        if device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

    return results


def export_report(results, learning_rates, device):
    output_dir = PROJECT_ROOT / "outputs" / "training"
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S_%fZ"
    )

    path = output_dir / (
        f"optimization_validation_{timestamp}.json"
    )

    report = {
        "phase": "9.3",
        "device": str(device),
        "pytorch_version": str(torch.__version__),
        "validation_type": "synthetic_optimization_test",
        "scheduler_test_learning_rates": learning_rates,
        "models": results,
        "validation_status": "PASSED",
    }

    with path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\nReport:", path)


def main():
    torch.manual_seed(42)

    device = torch.device(
        "cuda:0" if torch.cuda.is_available() else "cpu"
    )

    header("OPTIMIZER AND SCHEDULER VALIDATION")

    print("Device:", device)
    print("PyTorch:", torch.__version__)

    test_parameter_groups()
    test_training_steps()

    learning_rates = test_scheduler()

    test_gradient_clipping()
    test_state_restoration()

    results = test_model_integration(device)

    export_report(results, learning_rates, device)

    header("FINAL SUMMARY")

    print("Parameter Grouping: PASSED")
    print("Selective Weight Decay: PASSED")
    print("Training Step Calculation: PASSED")
    print("Linear Warmup: PASSED")
    print("Cosine Decay: PASSED")
    print("Gradient Clipping: PASSED")
    print("State Restoration: PASSED")
    print("Model Integration: PASSED")
    print("Validated Models:", len(results))
    print("Report Export: PASSED")

    print(
        "\nTITAN - OPTIMIZER AND SCHEDULER COMPLETED"
    )


if __name__ == "__main__":
    main()
