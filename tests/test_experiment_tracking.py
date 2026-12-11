
import csv
import json
import sys
import tempfile

from pathlib import Path
from datetime import datetime, timezone


PROJECT_ROOT = Path(__file__).resolve().parents[1]

for directory in (
    PROJECT_ROOT / "configs",
    PROJECT_ROOT / "src" / "utils",
    PROJECT_ROOT / "src" / "engine",
    PROJECT_ROOT / "scripts",
):
    sys.path.insert(0, str(directory))

from training_config import get_training_config

from experiment_tracker import (
    ExperimentTracker,
    generate_experiment_id,
)

from early_stopping import EarlyStopping

from compare_experiments import (
    collect_experiments,
    export_comparison,
)


def synthetic_results(config, epoch, accuracy):
    common = {
        "epoch": epoch,
        "model_name": config.model_name,
        "mean_loss": 5.0 / epoch,
        "top1_accuracy": accuracy,
        "top5_accuracy": min(100, accuracy + 20),
        "macro_f1": accuracy / 100,
        "total_samples": 100,
        "images_per_second": 80.0,
        "elapsed_seconds": 1.25,
        "gpu_memory": {
            "peak_allocated_mib": 1200.0
        },
    }

    train = {
        **common,
        "next_learning_rate": 1e-4 / epoch,
        "global_step": epoch * 10,
        "successful_updates": 10,
        "skipped_updates": 0,
        "mean_gradient_norm": 0.8,
    }

    validation = {
        **common,
        "total_samples": 20,
        "elapsed_seconds": 0.25,
    }

    return train, validation


def test_unique_ids():
    identifiers = {
        generate_experiment_id("convnext_tiny")
        for _ in range(100)
    }

    assert len(identifiers) == 100

    print("Unique Experiment IDs: PASSED")


def test_early_stopping():
    stopper = EarlyStopping(
        patience=3, mode="max"
    )

    scores = [10, 20, 30, 29, 28, 27]

    for epoch, score in enumerate(scores, start=1):
        result = stopper.step(score, epoch)

    assert result["should_stop"]
    assert result["best_score"] == 30
    assert result["best_epoch"] == 3
    assert result["bad_epochs"] == 3

    restored = EarlyStopping(
        patience=3, mode="max"
    )

    restored.load_state_dict(stopper.state_dict())

    assert restored.state_dict() == stopper.state_dict()

    minimum = EarlyStopping(
        patience=2, mode="min"
    )

    for epoch, loss in enumerate(
        [4.0, 3.0, 2.0, 2.1, 2.2],
        start=1,
    ):
        minimum.step(loss, epoch)

    assert minimum.should_stop
    assert minimum.best_score == 2.0

    delta = EarlyStopping(
        patience=2, min_delta=0.5
    )

    delta.step(20.0, 1)
    delta.step(20.2, 2)
    delta.step(20.4, 3)

    assert delta.should_stop

    print("Early Stopping: PASSED")
    print("Minimum and Maximum Modes: PASSED")
    print("Minimum Improvement Threshold: PASSED")
    print("Early Stopping State Restoration: PASSED")


def test_tracking_and_recovery(root):
    config = get_training_config(
        "convnext_tiny",
        device="cpu",
        pin_memory=False,
        num_workers=0,
        persistent_workers=False,
    )

    with ExperimentTracker(
        config, output_dir=root
    ) as tracker:

        tracker.start()

        for epoch, accuracy in enumerate(
            [20.0, 35.0, 30.0],
            start=1,
        ):
            train, validation = synthetic_results(
                config, epoch, accuracy
            )

            tracker.log_epoch(train, validation)

        assert tracker.metadata["best_epoch"] == 2
        assert tracker.metadata["best_accuracy"] == 35.0

        committed_history = [
            dict(row) for row in tracker.history
        ]

        # Simulate metrics written ahead of a checkpoint.
        train, validation = synthetic_results(
            config, 4, 99.0
        )

        tracker.log_epoch(train, validation)

        experiment_id = tracker.experiment_id
        run_dir = tracker.run_dir

        tracker.finish("interrupted")

    with ExperimentTracker(
        config,
        output_dir=root,
        experiment_id=experiment_id,
        resume=True,
    ) as restored:

        assert restored.metadata["resume_count"] == 1

        restored.reconcile_history(
            committed_history
        )

        assert len(restored.history) == 3
        assert restored.metadata["best_accuracy"] == 35.0

        restored.start()

        train, validation = synthetic_results(
            config, 4, 45.0
        )

        restored.log_epoch(train, validation)

        try:
            restored.log_epoch(train, validation)
        except ValueError:
            pass
        else:
            raise AssertionError("Duplicate epoch accepted.")

        stopper = EarlyStopping(patience=3)

        stopper.restore_from_history(
            restored.history
        )

        assert stopper.best_score == 45.0
        assert stopper.best_epoch == 4

        restored.finish("completed")

        summary = restored.summary()

    history = json.loads(
        (run_dir / "history.json").read_text(
            encoding="utf-8"
        )
    )

    with (run_dir / "metrics.csv").open(
        encoding="utf-8", newline=""
    ) as file:
        rows = list(csv.DictReader(file))

    assert len(history) == len(rows) == 4
    assert float(rows[-1]["val_top1_accuracy"]) == 45.0

    assert summary["status"] == "completed"
    assert summary["best_accuracy"] == 45.0

    assert (run_dir / "training.log").is_file()

    assert not list(run_dir.glob("*.tmp"))

    print("Hyperparameter Tracking: PASSED")
    print("Structured Logging: PASSED")
    print("JSON History: PASSED")
    print("CSV Metrics: PASSED")
    print("Duplicate Epoch Rejection: PASSED")
    print("Experiment Recovery: PASSED")
    print("Checkpoint History Reconciliation: PASSED")

    return summary


def test_failure_status(root):
    config = get_training_config(
        "convnext_tiny", device="cpu"
    )

    run_dir = None

    try:
        with ExperimentTracker(
            config, output_dir=root
        ) as tracker:

            run_dir = tracker.run_dir
            tracker.start()

            raise RuntimeError(
                "Intentional test failure."
            )

    except RuntimeError as error:
        assert str(error) == "Intentional test failure."

    metadata = json.loads(
        (run_dir / "metadata.json").read_text(
            encoding="utf-8"
        )
    )

    assert metadata["status"] == "failed"

    print("Automatic Failure Status: PASSED")


def test_comparison(root):
    config = get_training_config(
        "swin_tiny", device="cpu"
    )

    with ExperimentTracker(
        config, output_dir=root
    ) as tracker:

        tracker.start()

        train, validation = synthetic_results(
            config, 1, 55.0
        )

        tracker.log_epoch(train, validation)
        tracker.finish("completed")

    results = collect_experiments(root)

    assert len(results) == 2
    assert results[0]["model"] == "swin_tiny"
    assert results[0]["best_top1_accuracy"] == 55.0
    assert results[1]["best_top1_accuracy"] == 45.0

    path = export_comparison(
        results,
        Path(root) / "comparison.csv",
    )

    assert path.is_file()

    print("Experiment Comparison: PASSED")
    print("Comparison Report Export: PASSED")

    return results


def main():
    print("=" * 70)
    print("TITAN - EXPERIMENT TRACKING VALIDATION")
    print("=" * 70)

    test_unique_ids()
    test_early_stopping()

    with tempfile.TemporaryDirectory(
        prefix="titan_experiment_test_"
    ) as root:

        summary = test_tracking_and_recovery(root)
        test_failure_status(root)
        comparison = test_comparison(root)

    output = PROJECT_ROOT / "outputs" / "training"
    output.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S_%fZ"
    )

    path = output / (
        f"experiment_tracking_validation_{timestamp}.json"
    )

    report = {
        "phase": "9.7",
        "validation_type": "synthetic_tracking_test",
        "experiment_summary": summary,
        "comparison": comparison,
        "validation_status": "PASSED",
    }

    with path.open("w", encoding="utf-8") as file:
        json.dump(
            report, file,
            indent=4, allow_nan=False
        )

    print("\nReport:", path)

    print(
        "\nTITAN - EXPERIMENT TRACKING COMPLETED"
    )


if __name__ == "__main__":
    main()
