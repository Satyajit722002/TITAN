
import argparse
import csv
import gc
import json
import sys
import tempfile

from pathlib import Path
from datetime import datetime, timezone

import torch
from torch.utils.data import Dataset, DataLoader


PROJECT_ROOT = Path(__file__).resolve().parents[1]

for directory in (
    PROJECT_ROOT / "configs",
    PROJECT_ROOT / "src" / "models",
    PROJECT_ROOT / "src" / "engine",
):
    sys.path.insert(0, str(directory))

from training_config import get_training_config
from model_registry import list_models
from training_pipeline import TrainingPipeline


class SyntheticDataset(Dataset):
    def __init__(self, samples, seed):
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


def create_loaders(config):
    train_loader = DataLoader(
        SyntheticDataset(8, 42),
        batch_size=config.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(42),
        num_workers=0,
        pin_memory=config.pin_memory,
    )

    validation_loader = DataLoader(
        SyntheticDataset(4, 123),
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=config.pin_memory,
    )

    return train_loader, validation_loader


def test_pipeline_recovery(root, model_name, device):
    print("\n" + "=" * 70)
    print("TESTING:", model_name.upper())
    print("=" * 70)

    config = get_training_config(
        model_name,
        device=device,
        precision="fp32",
        epochs=2,
        warmup_epochs=0,
        batch_size=2,
        accumulation_steps=2,
        num_workers=0,
        persistent_workers=False,
        pin_memory=device.startswith("cuda"),
        early_stopping_patience=5,
    )

    output_dir = root / "experiments"
    checkpoint_dir = root / "checkpoints"

    train_loader, validation_loader = (
        create_loaders(config)
    )

    pipeline = TrainingPipeline(
        config=config,
        train_loader=train_loader,
        validation_loader=validation_loader,
        output_dir=output_dir,
        checkpoint_dir=checkpoint_dir,
        dataset_identity="synthetic_pipeline_test",
        progress_interval=0,
    )

    try:
        first_result = pipeline.run(
            stop_after_epoch=1
        )

        experiment_id = pipeline.experiment_id

        assert first_result["status"] == "interrupted"
        assert first_result["completed_epochs"] == 1

        checkpoint_path = (
            checkpoint_dir
            / experiment_id
            / "latest.pt"
        )

        assert checkpoint_path.is_file()

    finally:
        pipeline.release()

    del pipeline, train_loader, validation_loader

    gc.collect()

    print("First Epoch Execution: PASSED")
    print("Controlled Interruption: PASSED")
    print("Checkpoint Persistence: PASSED")

    train_loader, validation_loader = (
        create_loaders(config)
    )

    restored = TrainingPipeline(
        config=config,
        train_loader=train_loader,
        validation_loader=validation_loader,
        experiment_id=experiment_id,
        resume=True,
        output_dir=output_dir,
        checkpoint_dir=checkpoint_dir,
        dataset_identity="synthetic_pipeline_test",
        progress_interval=0,
    )

    try:
        final_result = restored.run()

        assert final_result["status"] == "completed"
        assert final_result["completed_epochs"] == 2
        assert final_result["resume_count"] == 1

        assert restored.trainer.global_step == 4

        assert restored.scheduler.completed_updates == 4

        run_dir = output_dir / experiment_id

        required_files = [
            "config.json",
            "metadata.json",
            "history.json",
            "metrics.csv",
            "training.log",
            "components.json",
            "data_manifest.json",
            "checkpoint_location.json",
            "summary.json",
        ]

        for filename in required_files:
            assert (run_dir / filename).is_file()

        history = json.loads(
            (run_dir / "history.json").read_text(
                encoding="utf-8"
            )
        )

        assert [
            row["epoch"] for row in history
        ] == [1, 2]

        assert history[-1]["global_step"] == 4

        with (run_dir / "metrics.csv").open(
            encoding="utf-8", newline=""
        ) as file:
            rows = list(csv.DictReader(file))

        assert len(rows) == 2

        assert (
            checkpoint_dir / experiment_id / "best.pt"
        ).is_file()

        assert len(
            list(
                (run_dir / "validation").glob(
                    "*_confusion_matrix.csv"
                )
            )
        ) == 2

        if device.startswith("cuda"):
            assert len(
                list(
                    (run_dir / "telemetry").glob("*.csv")
                )
            ) == 2

        print("Checkpoint Recovery: PASSED")
        print("Experiment Recovery: PASSED")
        print("Scheduler Continuation: PASSED")
        print("Training History Integrity: PASSED")
        print("Validation Reports: PASSED")
        print("Best Model Preservation: PASSED")
        print("Complete Pipeline Integration: PASSED")

        return {
            "model": model_name,
            "device": device,
            "completed_epochs": 2,
            "global_step": 4,
            "resume_count": 1,
            "status": "PASSED",
        }

    finally:
        restored.release()


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        choices=("all", *list_models()),
        default="convnext_tiny",
    )

    parser.add_argument(
        "--device",
        choices=("cpu", "cuda:0"),
        default=(
            "cuda:0"
            if torch.cuda.is_available()
            else "cpu"
        ),
    )

    args = parser.parse_args()

    selected = (
        list_models()
        if args.model == "all"
        else (args.model,)
    )

    results = []

    with tempfile.TemporaryDirectory(
        prefix="titan_pipeline_test_"
    ) as directory:

        root = Path(directory)

        for model_name in selected:
            results.append(
                test_pipeline_recovery(
                    root / model_name,
                    model_name,
                    args.device,
                )
            )

    output_dir = (
        PROJECT_ROOT / "outputs" / "training"
    )

    output_dir.mkdir(
        parents=True, exist_ok=True
    )

    timestamp = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S_%fZ"
    )

    report_path = output_dir / (
        f"pipeline_validation_{timestamp}.json"
    )

    with report_path.open(
        "w", encoding="utf-8"
    ) as file:

        json.dump(
            {
                "phase": "9.9",
                "validation_type":
                    "synthetic_pipeline_integration",
                "results": results,
                "status": "PASSED",
            },
            file,
            indent=4,
        )

    print("\nReport:", report_path)

    print(
        "\nTITAN - END-TO-END PIPELINE VALIDATED"
    )


if __name__ == "__main__":
    main()
