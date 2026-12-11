
from dataclasses import dataclass
from typing import Callable

import torch
import torch.nn as nn

from convnext import convnext_tiny
from convnext_small import convnext_small
from swin import swin_tiny
from swin_small import swin_small


MIB = 1024 ** 2


@dataclass(frozen=True)
class ModelSpec:
    name: str
    family: str
    factory: Callable
    expected_parameters: int
    input_resolution: int = 32
    num_classes: int = 100


MODEL_REGISTRY = {
    "convnext_tiny": ModelSpec(
        name="ConvNeXt Tiny",
        family="CNN",
        factory=convnext_tiny,
        expected_parameters=27_895_012,
    ),

    "convnext_small": ModelSpec(
        name="ConvNeXt Small",
        family="CNN",
        factory=convnext_small,
        expected_parameters=49_529_572,
    ),

    "swin_tiny": ModelSpec(
        name="Swin Transformer Tiny",
        family="Vision Transformer",
        factory=swin_tiny,
        expected_parameters=27_574_318,
    ),

    "swin_small": ModelSpec(
        name="Swin Transformer Small",
        family="Vision Transformer",
        factory=swin_small,
        expected_parameters=48_874_942,
    ),
}


def list_models():
    return tuple(MODEL_REGISTRY.keys())


def get_model_spec(model_name):

    if model_name not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model: {model_name}. "
            f"Available models: {list_models()}"
        )

    return MODEL_REGISTRY[model_name]


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


def count_trainable_parameters(model):
    return sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )


def build_model(
    model_name,
    num_classes=100,
    image_size=32,
    drop_path_rate=0.1,
    device="cpu",
):

    spec = get_model_spec(model_name)

    if image_size != spec.input_resolution:
        raise ValueError(
            f"{model_name} expects "
            f"{spec.input_resolution}x"
            f"{spec.input_resolution} images."
        )

    if num_classes != spec.num_classes:
        raise ValueError(
            "Current registry requires 100 output classes."
        )

    if not 0 <= drop_path_rate < 1:
        raise ValueError("Invalid DropPath rate.")

    device = torch.device(device)

    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")

    kwargs = {
        "num_classes": num_classes,
        "drop_path_rate": drop_path_rate,
    }

    if spec.family == "CNN":
        kwargs["stem_type"] = "cifar"

    elif spec.family == "Vision Transformer":
        kwargs.update({
            "image_size": image_size,
            "patch_size": 2,
            "window_size": 4,
        })

    model = spec.factory(**kwargs)

    if not isinstance(model, nn.Module):
        raise TypeError("Model must be an nn.Module.")

    actual_parameters = count_parameters(model)

    if actual_parameters != spec.expected_parameters:
        raise RuntimeError(
            f"Parameter mismatch for {model_name}: "
            f"expected={spec.expected_parameters:,}, "
            f"actual={actual_parameters:,}"
        )

    return model.to(device)


def build_model_from_config(config):
    return build_model(
        model_name=config.model_name,
        num_classes=config.num_classes,
        image_size=config.image_size,
        drop_path_rate=config.drop_path_rate,
        device=config.device,
    )


def get_model_summary(model_name, model):

    spec = get_model_spec(model_name)

    parameters = count_parameters(model)
    trainable = count_trainable_parameters(model)

    parameter_bytes = sum(
        p.numel() * p.element_size()
        for p in model.parameters()
    )

    buffer_bytes = sum(
        b.numel() * b.element_size()
        for b in model.buffers()
    )

    return {
        "model_name": model_name,
        "display_name": spec.name,
        "family": spec.family,
        "total_parameters": parameters,
        "trainable_parameters": trainable,
        "frozen_parameters": parameters - trainable,
        "parameter_memory_mib": parameter_bytes / MIB,
        "buffer_memory_mib": buffer_bytes / MIB,
        "estimated_fp32_adamw_tensor_memory_mib":
            parameters * 4 / MIB + trainable * 12 / MIB,
        "device": str(next(model.parameters()).device),
    }


def validate_model_output(model, batch_size=2):

    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype

    images = torch.randn(
        batch_size, 3, 32, 32,
        device=device,
        dtype=dtype,
    )

    previous_mode = model.training
    model.eval()

    try:
        with torch.inference_mode():
            logits = model(images)

        expected_shape = (batch_size, 100)

        if logits.shape != expected_shape:
            raise RuntimeError(
                f"Expected {expected_shape}, "
                f"received {tuple(logits.shape)}"
            )

        if not torch.isfinite(logits).all().item():
            raise RuntimeError("Non-finite model output.")

        return {
            "input_shape": tuple(images.shape),
            "output_shape": tuple(logits.shape),
            "dtype": str(logits.dtype),
            "device": str(logits.device),
            "finite": True,
        }

    finally:
        model.train(previous_mode)


if __name__ == "__main__":

    print("=" * 70)
    print("TITAN - MODEL REGISTRY")
    print("=" * 70)

    for name, spec in MODEL_REGISTRY.items():
        print(
            f"{name:<20} | "
            f"{spec.family:<20} | "
            f"{spec.expected_parameters:,}"
        )

    print("\nRegistered Models:", len(MODEL_REGISTRY))
    print("TITAN - MODEL REGISTRY INITIALIZED")
