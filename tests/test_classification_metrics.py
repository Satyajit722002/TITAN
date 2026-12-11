
import gc
import json
import math
import sys

from pathlib import Path
from datetime import datetime, timezone

import torch
import torch.nn.functional as F


PROJECT_ROOT = Path(__file__).resolve().parents[1]

for directory in (
    PROJECT_ROOT / "configs",
    PROJECT_ROOT / "src" / "models",
    PROJECT_ROOT / "src" / "losses",
    PROJECT_ROOT / "src" / "metrics",
):
    sys.path.insert(0, str(directory))


from training_config import get_training_config

from model_registry import (
    list_models,
    build_model_from_config,
)

from classification_loss import (
    ClassificationLoss,
    build_loss,
    manual_cross_entropy,
)

from classification_metrics import (
    ClassificationMetrics,
    topk_accuracy,
    calculate_confusion_matrix,
    metrics_from_confusion_matrix,
    format_metrics,
)


OUTPUT_DIR = PROJECT_ROOT / "outputs" / "training"


def print_header(title):
    print("\n" + "=" * 70)
    print(f"TITAN - {title}")
    print("=" * 70)


def test_cross_entropy(device):
    print_header("CROSS-ENTROPY VALIDATION")

    logits = torch.randn(
        8, 100,
        device=device,
        requires_grad=True,
    )

    targets = torch.randint(
        0, 100, (8,),
        device=device,
    )

    for smoothing in (0.0, 0.1, 0.2):
        criterion = ClassificationLoss(
            label_smoothing=smoothing
        )

        actual = criterion(logits, targets)

        expected = manual_cross_entropy(
            logits,
            targets,
            label_smoothing=smoothing,
        )

        torch.testing.assert_close(
            actual,
            expected,
            rtol=1e-5,
            atol=1e-6,
        )

        print(
            f"Smoothing {smoothing}: "
            f"Loss={actual.item():.6f} | PASSED"
        )

    uniform = torch.zeros(8, 100, device=device)

    loss = ClassificationLoss()(uniform, targets)

    assert math.isclose(
        loss.item(),
        math.log(100),
        rel_tol=1e-6,
    )

    criterion = ClassificationLoss()

    loss = criterion(logits, targets)
    loss.backward()

    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all().item()
    assert logits.grad.norm().item() > 0

    print("Uniform Prediction Reference: PASSED")
    print("Loss Gradient Validation: PASSED")


def test_numerical_stability(device):
    print_header("NUMERICAL STABILITY")

    logits = torch.tensor(
        [
            [10000.0, -10000.0, 0.0],
            [-10000.0, 10000.0, 0.0],
        ],
        device=device,
        requires_grad=True,
    )

    targets = torch.tensor(
        [0, 1],
        device=device,
    )

    criterion = ClassificationLoss(
        num_classes=3,
        label_smoothing=0.1,
    )

    loss = criterion(logits, targets)

    assert torch.isfinite(loss).item()

    loss.backward()

    assert torch.isfinite(logits.grad).all().item()

    print("Extreme Logits: PASSED")
    print("Finite Loss and Gradients: PASSED")


def test_topk_accuracy(device):
    print_header("TOP-K ACCURACY")

    logits = torch.tensor(
        [
            [9, 8, 7, 6, 5, 4],
            [9, 8, 7, 6, 5, 4],
            [9, 8, 7, 6, 5, 4],
            [9, 8, 7, 6, 5, 4],
        ],
        dtype=torch.float32,
        device=device,
    )

    targets = torch.tensor(
        [0, 2, 5, 0],
        device=device,
    )

    result = topk_accuracy(
        logits,
        targets,
        topk=(1, 3, 5),
    )

    assert result["top1_accuracy"] == 50.0
    assert result["top3_accuracy"] == 75.0
    assert result["top5_accuracy"] == 75.0

    print(result)
    print("Top-K Accuracy Validation: PASSED")


def test_confusion_matrix(device):
    print_header("CONFUSION MATRIX")

    targets = torch.tensor(
        [0, 0, 0, 1, 1, 1, 2, 2, 2],
        device=device,
    )

    predictions = torch.tensor(
        [0, 0, 1, 1, 1, 2, 2, 2, 0],
        device=device,
    )

    actual = calculate_confusion_matrix(
        predictions,
        targets,
        num_classes=3,
    )

    expected = torch.tensor(
        [
            [2, 1, 0],
            [0, 2, 1],
            [1, 0, 2],
        ],
        device=device,
    )

    assert torch.equal(actual, expected)

    result = metrics_from_confusion_matrix(actual)

    assert result["total_samples"] == 9
    assert result["correct_predictions"] == 6

    assert math.isclose(
        result["accuracy"],
        100 * 6 / 9,
    )

    for name in (
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "weighted_f1",
        "micro_f1",
    ):
        assert math.isclose(
            result[name],
            2 / 3,
            rel_tol=1e-9,
        )

    print(actual.cpu())
    print("Confusion Matrix Validation: PASSED")
    print("Precision, Recall and F1: PASSED")


def test_zero_division():
    print_header("ZERO-DIVISION HANDLING")

    matrix = torch.tensor([
        [5, 0, 0],
        [3, 0, 0],
        [0, 0, 0],
    ])

    result = metrics_from_confusion_matrix(matrix)

    assert result["per_class"][1]["precision"] == 0
    assert result["per_class"][2]["recall"] == 0
    assert result["per_class"][2]["f1_score"] == 0

    assert math.isfinite(result["macro_f1"])

    print("Missing Classes: PASSED")
    print("Zero Predicted Samples: PASSED")


def test_epoch_aggregation(device):
    print_header("EPOCH METRIC AGGREGATION")

    logits = torch.randn(19, 100, device=device)

    targets = torch.randint(
        0, 100, (19,),
        device=device,
    )

    tracker = ClassificationMetrics(device=device)

    # Unequal batch sizes: 8, 8, 3.
    for start, end in ((0, 8), (8, 16), (16, 19)):
        batch_logits = logits[start:end]
        batch_targets = targets[start:end]

        loss = F.cross_entropy(
            batch_logits,
            batch_targets,
        )

        tracker.update(
            batch_logits,
            batch_targets,
            loss,
        )

    result = tracker.compute()

    reference_loss = F.cross_entropy(
        logits,
        targets,
    ).item()

    reference_accuracy = topk_accuracy(
        logits,
        targets,
    )

    assert result["total_samples"] == 19
    assert result["total_batches"] == 3

    assert math.isclose(
        result["mean_loss"],
        reference_loss,
        rel_tol=1e-6,
        abs_tol=1e-6,
    )

    assert math.isclose(
        result["top1_accuracy"],
        reference_accuracy["top1_accuracy"],
    )

    assert math.isclose(
        result["top5_accuracy"],
        reference_accuracy["top5_accuracy"],
    )

    assert tracker.confusion_matrix.sum().item() == 19

    print(format_metrics(result))
    print("Unequal Batch Aggregation: PASSED")

    tracker.reset()

    assert tracker.total_samples == 0
    assert tracker.total_batches == 0
    assert tracker.confusion_matrix.sum().item() == 0

    try:
        tracker.compute()
    except RuntimeError:
        print("Empty Tracker Rejection: PASSED")
    else:
        raise AssertionError("Empty tracker accepted.")

    print("Metric Reset: PASSED")


def test_invalid_inputs(device):
    print_header("INVALID INPUT VALIDATION")

    criterion = ClassificationLoss()

    cases = [
        lambda: ClassificationLoss(label_smoothing=-0.1),
        lambda: ClassificationLoss(num_classes=1),
        lambda: criterion(
            torch.randn(2, 10, device=device),
            torch.zeros(2, dtype=torch.long, device=device),
        ),
        lambda: criterion(
            torch.randn(2, 100, device=device),
            torch.zeros(3, dtype=torch.long, device=device),
        ),
        lambda: criterion(
            torch.randn(2, 100, device=device),
            torch.zeros(2, device=device),
        ),
        lambda: ClassificationMetrics(
            num_classes=3,
            topk=(1, 5),
        ),
        lambda: calculate_confusion_matrix(
            torch.tensor([100]),
            torch.tensor([0]),
            num_classes=100,
        ),
    ]

    for index, operation in enumerate(cases):
        try:
            operation()
        except ValueError:
            print(f"Invalid Case {index + 1}: REJECTED")
        else:
            raise AssertionError(
                f"Invalid case {index + 1} accepted."
            )

    print("Invalid Input Validation: PASSED")


def test_model_integration(device):
    print_header("ALL MODEL INTEGRATION")

    results = []

    for model_name in list_models():
        config = get_training_config(
            model_name,
            device=str(device),
        )

        model = build_model_from_config(config)

        model.eval()

        training_loss = build_loss(
            config,
            training=True,
        )

        evaluation_loss = build_loss(
            config,
            training=False,
        )

        tracker = ClassificationMetrics(
            num_classes=config.num_classes,
            device=device,
        )

        images = torch.randn(
            2, 3, 32, 32,
            device=device,
        )

        targets = torch.randint(
            0, 100, (2,),
            device=device,
        )

        with torch.inference_mode():
            logits = model(images)

            train_loss = training_loss(
                logits, targets
            )

            eval_loss = evaluation_loss(
                logits, targets
            )

            tracker.update(
                logits,
                targets,
                eval_loss,
            )

        result = tracker.compute(
            include_confusion_matrix=False
        )

        assert logits.shape == (2, 100)
        assert result["total_samples"] == 2
        assert torch.isfinite(train_loss).item()
        assert torch.isfinite(eval_loss).item()

        results.append({
            "model": model_name,
            "training_loss": train_loss.item(),
            "evaluation_loss": eval_loss.item(),
            "top1_accuracy": result["top1_accuracy"],
            "top5_accuracy": result["top5_accuracy"],
            "macro_f1": result["macro_f1"],
            "status": "PASSED",
        })

        print(f"\nModel: {model_name}")
        print(format_metrics(result))
        print("Integration: PASSED")

        del model, tracker, logits, images
        del targets, train_loss, eval_loss

        gc.collect()

        if device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

    return results


def export_report(results, device):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S_%fZ"
    )

    path = OUTPUT_DIR / (
        f"classification_metrics_{timestamp}.json"
    )

    report = {
        "phase": "9.2",
        "device": str(device),
        "validation_type": "synthetic_integration_test",
        "pytorch_version": str(torch.__version__),
        "models": results,
        "validation_status": "PASSED",
    }

    with path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("Report:", path)


def main():
    torch.manual_seed(42)

    device = torch.device(
        "cuda:0" if torch.cuda.is_available() else "cpu"
    )

    print_header("LOSS AND CLASSIFICATION METRICS")

    print("Device:", device)
    print("PyTorch:", torch.__version__)

    test_cross_entropy(device)
    test_numerical_stability(device)
    test_topk_accuracy(device)
    test_confusion_matrix(device)
    test_zero_division()
    test_epoch_aggregation(device)
    test_invalid_inputs(device)

    results = test_model_integration(device)

    export_report(results, device)

    print_header("FINAL SUMMARY")

    print("Cross-Entropy Validation: PASSED")
    print("Label Smoothing Validation: PASSED")
    print("Numerical Stability: PASSED")
    print("Top-K Accuracy Validation: PASSED")
    print("Confusion Matrix Validation: PASSED")
    print("Precision, Recall and F1: PASSED")
    print("Zero-Division Handling: PASSED")
    print("Epoch Aggregation: PASSED")
    print("Invalid Input Validation: PASSED")
    print("Model Integration: PASSED")
    print("Validated Models:", len(results))
    print("Report Export: PASSED")

    print(
        "\nTITAN - LOSS AND CLASSIFICATION METRICS COMPLETED"
    )


if __name__ == "__main__":
    main()
