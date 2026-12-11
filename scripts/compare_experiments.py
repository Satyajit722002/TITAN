
import argparse
import csv
import json

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_ROOT = (
    PROJECT_ROOT / "outputs" / "training" / "experiments"
)


def collect_experiments(root):
    root = Path(root)

    if not root.is_dir():
        return []

    results = []

    for directory in sorted(root.iterdir()):
        if not directory.is_dir():
            continue

        required = [
            directory / "metadata.json",
            directory / "config.json",
            directory / "history.json",
        ]

        if not all(path.is_file() for path in required):
            continue

        try:
            metadata, config, history = [
                json.loads(
                    path.read_text(encoding="utf-8")
                )
                for path in required
            ]

            if not history:
                continue

            best = max(
                history,
                key=lambda row: row["val_top1_accuracy"]
            )

            total_images = sum(
                row["train_samples"] for row in history
            )

            total_seconds = sum(
                row["train_seconds"] for row in history
            )

            peak_values = [
                row["train_peak_vram_mib"]
                for row in history
                if row["train_peak_vram_mib"] is not None
            ]

            results.append({
                "experiment_id": metadata["experiment_id"],
                "model": config["model_name"],
                "status": metadata["status"],
                "precision": config["precision"],
                "batch_size": config["batch_size"],
                "accumulation_steps":
                    config["accumulation_steps"],
                "learning_rate": config["learning_rate"],
                "epochs": len(history),
                "best_epoch": best["epoch"],
                "best_top1_accuracy":
                    best["val_top1_accuracy"],
                "top5_at_best_epoch":
                    best["val_top5_accuracy"],
                "macro_f1_at_best_epoch":
                    best["val_macro_f1"],
                "loss_at_best_epoch": best["val_loss"],
                "mean_training_throughput": (
                    total_images / total_seconds
                    if total_seconds > 0 else 0.0
                ),
                "peak_vram_mib": (
                    max(peak_values)
                    if peak_values else None
                ),
                "training_hours": total_seconds / 3600,
            })

        except (ValueError, KeyError, TypeError) as error:
            print(
                f"Skipping invalid experiment "
                f"{directory.name}: {error}"
            )

    return sorted(
        results,
        key=lambda row: row["best_top1_accuracy"],
        reverse=True,
    )


def print_comparison(results):
    if not results:
        print("No recorded experiments found.")
        return

    print("\n" + "=" * 110)
    print("TITAN - EXPERIMENT COMPARISON")
    print("=" * 110)

    print(
        f"{'Model':<20}"
        f"{'Precision':<12}"
        f"{'Epochs':>8}"
        f"{'Top-1 %':>12}"
        f"{'Top-5 %':>12}"
        f"{'Img/s':>12}"
        f"{'VRAM MiB':>12}"
        f"{'Hours':>10}"
    )

    print("-" * 110)

    for row in results:
        memory = row["peak_vram_mib"]

        memory_text = (
            f"{memory:.2f}"
            if memory is not None else "N/A"
        )

        print(
            f"{row['model']:<20}"
            f"{row['precision']:<12}"
            f"{row['epochs']:>8}"
            f"{row['best_top1_accuracy']:>12.2f}"
            f"{row['top5_at_best_epoch']:>12.2f}"
            f"{row['mean_training_throughput']:>12.2f}"
            f"{memory_text:>12}"
            f"{row['training_hours']:>10.3f}"
        )

    print("\nHighest recorded validation accuracy:")
    print(results[0]["experiment_id"])

    print(
        "\nOnly compare runs with equivalent datasets "
        "and evaluation protocols."
    )


def export_comparison(results, destination):
    if not results:
        return None

    destination = Path(destination)
    destination.parent.mkdir(
        parents=True, exist_ok=True
    )

    with destination.open(
        "w", newline="", encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file, fieldnames=list(results[0].keys())
        )

        writer.writeheader()
        writer.writerows(results)

    return destination


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--root", type=Path, default=DEFAULT_ROOT
    )

    parser.add_argument(
        "--include-incomplete",
        action="store_true",
    )

    args = parser.parse_args()

    results = collect_experiments(args.root)

    if not args.include_incomplete:
        results = [
            row for row in results
            if row["status"] in (
                "completed", "early_stopped"
            )
        ]

    print_comparison(results)

    destination = export_comparison(
        results,
        args.root / "experiment_comparison.csv",
    )

    if destination:
        print("Report:", destination)


if __name__ == "__main__":
    main()
