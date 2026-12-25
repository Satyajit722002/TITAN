"""Validated configuration for TITAN Explainable AI (XAI) workflows."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import re

from configs.inference_config import SUPPORTED_MODELS

SUPPORTED_METHODS = (
    "gradcam",
    "gradcam_plus_plus",
    "saliency",
    "integrated_gradients",
    "occlusion",
)

SUPPORTED_NORMALIZATIONS = ("minmax", "abs_max", "none")
SUPPORTED_BASELINES = ("zero", "mean")


@dataclass(frozen=True)
class ExplainabilityConfig:
    """Configuration with conservative defaults safe for 4 GB VRAM GPUs."""

    model_name: str
    experiment_id: str
    checkpoint: str = "best"
    device: str = "cpu"
    method: str = "gradcam"
    target_class: int | None = None
    target_layer: str | None = None
    num_classes: int = 100
    image_size: int = 32
    precision: str = "fp32"
    ig_steps: int = 32
    ig_baseline: str = "zero"
    internal_batch_size: int = 8
    saliency_signed: bool = False
    occlusion_patch: int = 8
    occlusion_stride: int = 4
    occlusion_baseline: str = "zero"
    normalization: str = "minmax"
    overlay_opacity: float = 0.45
    export_artifacts: bool = True
    persist_to_db: bool = False
    compute_quality: bool = False
    quality_steps: int = 8
    thermal_limit_c: float = 80.0
    min_free_vram_mib: float = 512.0
    allow_partial: bool = False

    def __post_init__(self) -> None:
        if self.model_name not in SUPPORTED_MODELS:
            raise ValueError(f"Unsupported model: {self.model_name}")
        if (
            not isinstance(self.experiment_id, str)
            or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", self.experiment_id)
            or not self.experiment_id.startswith(self.model_name + "_")
        ):
            raise ValueError("Invalid experiment ID")
        if self.checkpoint != "best" or self.device not in ("cpu", "cuda:0") or self.precision != "fp32":
            raise ValueError("Unsupported checkpoint, device, or precision")
        if self.method not in SUPPORTED_METHODS:
            raise ValueError(f"Unsupported attribution method: {self.method}")
        if self.normalization not in SUPPORTED_NORMALIZATIONS:
            raise ValueError(f"Unsupported normalization: {self.normalization}")
        if self.ig_baseline not in SUPPORTED_BASELINES or self.occlusion_baseline not in SUPPORTED_BASELINES:
            raise ValueError("Unsupported baseline strategy")
        if self.target_class is not None:
            if type(self.target_class) is not int or not (0 <= self.target_class < self.num_classes):
                raise ValueError("Invalid target_class")
        if self.target_layer is not None:
            if not isinstance(self.target_layer, str) or not self.target_layer.strip():
                raise ValueError("Invalid target_layer")
        if self.image_size != 32 or self.num_classes != 100:
            raise ValueError("Expected CIFAR-100 32x32 configuration")
        if type(self.ig_steps) is not int or not (1 <= self.ig_steps <= 256):
            raise ValueError("ig_steps must be an integer in 1..256")
        if type(self.internal_batch_size) is not int or not (1 <= self.internal_batch_size <= 32):
            raise ValueError("internal_batch_size must be an integer in 1..32")
        if type(self.occlusion_patch) is not int or not (1 <= self.occlusion_patch <= self.image_size):
            raise ValueError("occlusion_patch must be in 1..image_size")
        if type(self.occlusion_stride) is not int or not (1 <= self.occlusion_stride <= self.image_size):
            raise ValueError("occlusion_stride must be in 1..image_size")
        if type(self.quality_steps) is not int or not (2 <= self.quality_steps <= 32):
            raise ValueError("quality_steps must be in 2..32")
        if type(self.overlay_opacity) not in (int, float) or not math.isfinite(self.overlay_opacity) or not (0.0 <= self.overlay_opacity <= 1.0):
            raise ValueError("overlay_opacity must be in 0..1")
        if type(self.thermal_limit_c) not in (int, float) or not math.isfinite(self.thermal_limit_c) or not (1.0 <= self.thermal_limit_c <= 80.0):
            raise ValueError("Invalid thermal_limit_c")
        if type(self.min_free_vram_mib) not in (int, float) or not math.isfinite(self.min_free_vram_mib) or not (512.0 <= self.min_free_vram_mib <= 4096.0):
            raise ValueError("Invalid min_free_vram_mib")
        for flag in ("saliency_signed", "export_artifacts", "persist_to_db", "compute_quality", "allow_partial"):
            if type(getattr(self, flag)) is not bool:
                raise ValueError(f"{flag} must be boolean")

    def to_dict(self) -> dict:
        return asdict(self)
