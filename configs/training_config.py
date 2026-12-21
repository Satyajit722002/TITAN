from dataclasses import dataclass, asdict, fields
from pathlib import Path
import json
import math


PROJECT_ROOT = Path(__file__).resolve().parents[1]

SUPPORTED_MODELS = (
    "convnext_tiny",
    "convnext_small",
    "swin_tiny",
    "swin_small",
)


@dataclass(frozen=True)
class TrainingConfig:

    # Experiment
    experiment_name: str = "titan_cifar100"
    seed: int = 42

    # Model
    model_name: str = "convnext_tiny"
    num_classes: int = 100
    image_size: int = 32
    drop_path_rate: float = 0.1

    # Dataset and DataLoader
    batch_size: int = 16
    num_workers: int = 4
    pin_memory: bool = True
    persistent_workers: bool = True

    # Training
    epochs: int = 100
    precision: str = "fp32"
    accumulation_steps: int = 1
    gradient_clip_norm: float = 1.0
    label_smoothing: float = 0.1

    # Optimizer
    optimizer: str = "adamw"
    learning_rate: float = 1e-4
    weight_decay: float = 0.05
    beta1: float = 0.9
    beta2: float = 0.999

    optimizer_implementation: str = "standard"
    memory_layout: str = "contiguous"

    # Scheduler
    scheduler: str = "cosine"
    warmup_epochs: int = 5
    min_learning_rate: float = 1e-6

    # Validation and checkpointing
    validation_interval: int = 1
    checkpoint_interval: int = 1
    early_stopping_patience: int = 15

    # Hardware
    device: str = "cuda:0"
    thermal_limit_c: float = 80.0
    min_free_vram_mib: float = 512.0

    # Output directories
    checkpoint_dir: str = "checkpoints/training"
    log_dir: str = "logs/training"
    output_dir: str = "outputs/training"

    def __post_init__(self):
        self.validate()

    @property
    def effective_batch_size(self):
        return self.batch_size * self.accumulation_steps

    @property
    def checkpoint_path(self):
        return PROJECT_ROOT / self.checkpoint_dir

    @property
    def log_path(self):
        return PROJECT_ROOT / self.log_dir

    @property
    def output_path(self):
        return PROJECT_ROOT / self.output_dir

    def validate(self):

        if self.model_name not in SUPPORTED_MODELS:
            raise ValueError(
                f"Unsupported model: {self.model_name}"
            )

        if self.num_classes != 100:
            raise ValueError(
                "CIFAR-100 requires 100 output classes."
            )

        if self.image_size != 32:
            raise ValueError(
                "Current TITAN models use 32x32 images."
            )

        positive_integers = {
            "batch_size": self.batch_size,
            "epochs": self.epochs,
            "accumulation_steps": self.accumulation_steps,
            "validation_interval": self.validation_interval,
            "checkpoint_interval": self.checkpoint_interval,
            "early_stopping_patience":
                self.early_stopping_patience,
        }

        for name, value in positive_integers.items():
            if type(value) is not int or value <= 0:
                raise ValueError(
                    f"{name} must be a positive integer."
                )

        if type(self.num_workers) is not int:
            raise ValueError("num_workers must be an integer.")

        if self.num_workers < 0:
            raise ValueError("num_workers cannot be negative.")

        if self.persistent_workers and self.num_workers == 0:
            raise ValueError(
                "Persistent workers require num_workers > 0."
            )

        if self.precision not in ("fp32", "amp"):
            raise ValueError("Precision must be fp32 or amp.")

        if self.device not in ("cpu", "cuda:0"):
            raise ValueError("Unsupported device.")

        if self.device == "cpu" and self.precision == "amp":
            raise ValueError(
                "Current AMP configuration requires CUDA."
            )

        numeric_values = {
            "learning_rate": self.learning_rate,
            "min_learning_rate": self.min_learning_rate,
            "weight_decay": self.weight_decay,
            "drop_path_rate": self.drop_path_rate,
            "label_smoothing": self.label_smoothing,
            "gradient_clip_norm": self.gradient_clip_norm,
            "beta1": self.beta1,
            "beta2": self.beta2,
            "thermal_limit_c": self.thermal_limit_c,
            "min_free_vram_mib": self.min_free_vram_mib,
        }

        for name, value in numeric_values.items():
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite.")

        if not 0 <= self.drop_path_rate < 1:
            raise ValueError("Invalid DropPath rate.")

        if not 0 <= self.label_smoothing < 1:
            raise ValueError("Invalid label smoothing.")

        if self.learning_rate <= 0:
            raise ValueError("Learning rate must be positive.")

        if not 0 <= self.min_learning_rate <= self.learning_rate:
            raise ValueError("Invalid minimum learning rate.")

        if self.weight_decay < 0:
            raise ValueError("Weight decay cannot be negative.")

        if self.gradient_clip_norm <= 0:
            raise ValueError("Invalid gradient clipping norm.")

        if not 0 <= self.beta1 < 1:
            raise ValueError("Invalid AdamW beta1.")

        if not 0 <= self.beta2 < 1:
            raise ValueError("Invalid AdamW beta2.")

        if not 0 <= self.warmup_epochs < self.epochs:
            raise ValueError("Invalid warmup epoch count.")

        if self.optimizer != "adamw":
            raise ValueError("Unsupported optimizer.")

        if self.optimizer_implementation not in ("standard", "fused"):
            raise ValueError("Unsupported AdamW implementation.")
        if self.optimizer_implementation == "fused" and (self.device != "cuda:0" or self.precision != "fp32"):
            raise ValueError("TITAN fused profile requires CUDA FP32.")
        if self.memory_layout not in ("contiguous", "channels_last"):
            raise ValueError("Unsupported memory layout.")

        if self.scheduler != "cosine":
            raise ValueError("Unsupported scheduler.")

        if not 0 < self.thermal_limit_c <= 80:
            raise ValueError("Invalid experimental thermal limit.")

        if self.min_free_vram_mib < 512:
            raise ValueError("Minimum VRAM headroom is 512 MiB.")

    def create_directories(self):
        for path in (
            self.checkpoint_path,
            self.log_path,
            self.output_path,
        ):
            path.mkdir(parents=True, exist_ok=True)

    def to_dict(self):
        return asdict(self)

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        with path.open("w", encoding="utf-8") as file:
            json.dump(self.to_dict(), file, indent=4)

        return path

    @classmethod
    def load(cls, path):
        with Path(path).open("r", encoding="utf-8") as file:
            data = json.load(file)

        valid_fields = {field.name for field in fields(cls)}
        unknown = set(data) - valid_fields

        if unknown:
            raise ValueError(
                f"Unknown configuration fields: {unknown}"
            )

        return cls(**data)


# Conservative starting configurations.
MODEL_PRESETS = {
    "convnext_tiny": {
        "batch_size": 32,
    },
    "convnext_small": {
        "batch_size": 16,
    },
    "swin_tiny": {
        "batch_size": 8,
    },
    "swin_small": {
        "batch_size": 4,
    },
}


OPTIMIZED_MODEL_PRESETS = {
    "convnext_tiny": dict(batch_size=24, num_workers=0, pin_memory=True, persistent_workers=False, memory_layout="contiguous"),
    "convnext_small": dict(batch_size=12, num_workers=4, pin_memory=True, persistent_workers=True, memory_layout="contiguous"),
    "swin_tiny": dict(batch_size=16, num_workers=0, pin_memory=True, persistent_workers=False, memory_layout="channels_last"),
    "swin_small": dict(batch_size=16, num_workers=0, pin_memory=False, persistent_workers=False, memory_layout="contiguous"),
}


def normalize_legacy_config(data):
    # Only default newly introduced fields; never conceal other missing fields.
    return {"optimizer_implementation": "standard", "memory_layout": "contiguous", **data}


def get_training_config(model_name, *, profile="legacy", **overrides):

    if model_name not in MODEL_PRESETS:
        raise ValueError(f"Unknown model: {model_name}")

    if profile not in ("legacy", "optimized"):
        raise ValueError("Unknown training profile.")
    preset = MODEL_PRESETS[model_name] if profile == "legacy" else {
        **OPTIMIZED_MODEL_PRESETS[model_name], "optimizer_implementation": "fused", "precision": "fp32"
    }
    settings = {
        "model_name": model_name,
        "experiment_name": f"titan_{model_name}_cifar100",
        **preset,
        **overrides,
    }

    if "num_workers" in overrides and "persistent_workers" not in overrides:
        settings["persistent_workers"] = settings["num_workers"] > 0
    return TrainingConfig(**settings)


if __name__ == "__main__":

    print("=" * 70)
    print("TITAN - UNIFIED TRAINING CONFIGURATION")
    print("=" * 70)

    for model_name in SUPPORTED_MODELS:
        config = get_training_config(model_name)

        print(f"\nModel: {config.model_name}")
        print(f"Batch Size: {config.batch_size}")
        print(f"Effective Batch: {config.effective_batch_size}")
        print(f"Precision: {config.precision}")
        print(f"Epochs: {config.epochs}")
        print(f"Learning Rate: {config.learning_rate}")

    print("\nTITAN - CONFIGURATION VALIDATION COMPLETED")
