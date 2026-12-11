
import gc
import json
import sys
import tempfile

from pathlib import Path
from datetime import datetime, timezone
from dataclasses import replace

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(PROJECT_ROOT / "configs"))
sys.path.insert(0, str(PROJECT_ROOT / "src" / "models"))

from training_config import (
    TrainingConfig,
    SUPPORTED_MODELS,
    get_training_config,
)

from model_registry import (
    list_models,
    build_model_from_config,
    get_model_summary,
    validate_model_output,
)


OUTPUT_DIR = PROJECT_ROOT / "outputs" / "training"


def print_header(title):
    print("\n" + "=" * 70)
    print(f"TITAN - {title}")
    print("=" * 70)


def test_configuration():

    print_header("CONFIGURATION VALIDATION")

    config = get_training_config("convnext_tiny")

    assert config.batch_size == 32
    assert config.effective_batch_size == 32

    modified = replace(
        config,
        batch_size=8,
        accumulation_steps=4,
    )

    assert modified.effective_batch_size == 32

    assert config.batch_size == 32

    print("Default Configuration: PASSED")
    print("Configuration Overrides: PASSED")
    print("Effective Batch Calculation: PASSED")


def test_serialization():

    print_header("CONFIGURATION SERIALIZATION")

    config = get_training_config("swin_tiny")

    with tempfile.TemporaryDirectory() as directory:

        path = Path(directory) / "training_config.json"

        config.save(path)
        restored = TrainingConfig.load(path)

        assert config == restored
        assert config.to_dict() == restored.to_dict()

    print("JSON Serialization: PASSED")
    print("JSON Restoration: PASSED")


def test_invalid_configurations():

    print_header("INVALID CONFIGURATION VALIDATION")

    invalid_cases = [
        {"model_name": "unknown_model"},
        {"batch_size": 0},
        {"epochs": -1},
        {"learning_rate": 0},
        {"learning_rate": float("nan")},
        {"precision": "unknown"},
        {"num_classes": 10},
        {"image_size": 64},
        {"accumulation_steps": 0},
        {"drop_path_rate": 1.5},
        {"num_workers": -1},
        {"num_workers": 0, "persistent_workers": True},
        {"device": "cpu", "precision": "amp"},
        {"warmup_epochs": 100},
        {"thermal_limit_c": 100},
    ]

    for overrides in invalid_cases:

        try:
            TrainingConfig(**overrides)

        except ValueError:
            print(f"Rejected: {overrides}")

        else:
            raise AssertionError(
                f"Invalid configuration accepted: {overrides}"
            )

    print("Invalid Configuration Validation: PASSED")


def test_registry(device):

    print_header("MODEL REGISTRY INTEGRATION")

    assert set(list_models()) == set(SUPPORTED_MODELS)

    results = []

    for model_name in list_models():

        print(f"\nValidating: {model_name}")

        config = get_training_config(
            model_name,
            device=str(device),
        )

        torch.manual_seed(config.seed)

        model = build_model_from_config(config)

        summary = get_model_summary(
            model_name,
            model,
        )

        output = validate_model_output(
            model,
            batch_size=2,
        )

        assert summary["frozen_parameters"] == 0
        assert output["output_shape"] == (2, 100)

        results.append({
            "configuration": config.to_dict(),
            "model_summary": summary,
            "forward_validation": output,
            "status": "PASSED",
        })

        print(
            f"Parameters: "
            f"{summary['total_parameters']:,}"
        )

        print(
            f"Parameter Memory: "
            f"{summary['parameter_memory_mib']:.4f} MiB"
        )

        print("Output Shape:", output["output_shape"])
        print("Device:", output["device"])
        print("Validation: PASSED")

        del model
        gc.collect()

        if device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

    return results


def export_report(results):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    timestamp = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S_%fZ"
    )

    path = OUTPUT_DIR / (
        f"training_setup_{timestamp}.json"
    )

    report = {
        "phase": "9.1",
        "pytorch_version": str(torch.__version__),
        "registered_models": len(results),
        "models": results,
        "validation_status": "PASSED",
    }

    with path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\nReport:", path)


def main():

    print_header("UNIFIED TRAINING SETUP")

    if torch.cuda.is_available():
        device = torch.device("cuda:0")
        print("GPU:", torch.cuda.get_device_name(0))
    else:
        device = torch.device("cpu")

    print("PyTorch:", torch.__version__)
    print("Device:", device)

    test_configuration()
    test_serialization()
    test_invalid_configurations()

    results = test_registry(device)

    export_report(results)

    print_header("FINAL SUMMARY")

    print("Configuration Validation: PASSED")
    print("Configuration Serialization: PASSED")
    print("Invalid Configuration Validation: PASSED")
    print("Model Registry Validation: PASSED")
    print("Model Forward Validation: PASSED")
    print("Registered Models:", len(results))
    print("Report Export: PASSED")

    print(
        "\nTITAN - UNIFIED TRAINING SETUP COMPLETED"
    )


if __name__ == "__main__":
    main()
