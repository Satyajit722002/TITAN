"""Architecture-aware target layer discovery and spatial reshaping for XAI."""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass(frozen=True)
class ResolvedTargetLayer:
    name: str
    module: nn.Module
    family: str  # "convnext" | "swin"
    expected_grid: tuple[int, int] | None


def get_model_family(model_name: str) -> str:
    if model_name.startswith("convnext"):
        return "convnext"
    if model_name.startswith("swin"):
        return "swin"
    raise ValueError(f"Unsupported architecture for XAI: {model_name}")


def default_target_layer(model: nn.Module, model_name: str) -> str:
    """Select the default spatial target layer for Grad-CAM / Grad-CAM++.

    - ConvNeXt: last block of stage 4 (4x4 spatial feature map for 32x32 input).
    - Swin: last block of stage 3 (4x4 spatial tokens; stage 4 is only 2x2).
    """
    family = get_model_family(model_name)
    if family == "convnext":
        stage_idx = 3
        blocks = model.backbone.stages[stage_idx].blocks
        return f"backbone.stages.{stage_idx}.blocks.{len(blocks) - 1}"
    # Swin stage 2 (0-indexed) has 4x4 grid (more spatial detail than stage 3's 2x2).
    stage_idx = 2
    blocks = model.backbone.stages[stage_idx].blocks
    return f"backbone.stages.{stage_idx}.blocks.{len(blocks) - 1}"


def list_candidate_layers(model: nn.Module, model_name: str) -> list[dict[str, object]]:
    """Return spatial layers suitable for activation/gradient attribution."""
    family = get_model_family(model_name)
    candidates: list[dict[str, object]] = []
    if family == "convnext":
        for si, stage in enumerate(model.backbone.stages):
            for bi in range(len(stage.blocks)):
                candidates.append(
                    {
                        "name": f"backbone.stages.{si}.blocks.{bi}",
                        "stage": si + 1,
                        "block": bi + 1,
                        "channels": int(stage.dim),
                        "layout": "NCHW",
                    }
                )
    else:
        for si, stage in enumerate(model.backbone.stages):
            grid = tuple(int(v) for v in stage.input_resolution)
            for bi in range(len(stage.blocks)):
                candidates.append(
                    {
                        "name": f"backbone.stages.{si}.blocks.{bi}",
                        "stage": si + 1,
                        "block": bi + 1,
                        "channels": int(stage.dim),
                        "grid": grid,
                        "layout": "BNC",
                    }
                )
    return candidates


def resolve_target_layer(
    model: nn.Module,
    model_name: str,
    layer_name: str | None = None,
) -> ResolvedTargetLayer:
    """Resolve and validate a target layer module by dotted path."""
    family = get_model_family(model_name)
    target = layer_name if layer_name is not None else default_target_layer(model, model_name)

    modules = dict(model.named_modules())
    if target not in modules:
        raise ValueError(f"Target layer not found in {model_name}: {target}")
    module = modules[target]

    expected_grid: tuple[int, int] | None = None
    if family == "swin":
        parts = target.split(".")
        if len(parts) >= 3 and parts[0] == "backbone" and parts[1] == "stages" and parts[2].isdigit():
            stage_idx = int(parts[2])
            if 0 <= stage_idx < len(model.backbone.stages):
                stage = model.backbone.stages[stage_idx]
                res = getattr(stage, "input_resolution", None)
                if res is not None and len(res) == 2:
                    expected_grid = (int(res[0]), int(res[1]))
    return ResolvedTargetLayer(
        name=target,
        module=module,
        family=family,
        expected_grid=expected_grid,
    )


def to_spatial_nchw(
    tensor: torch.Tensor,
    resolved: ResolvedTargetLayer,
) -> torch.Tensor:
    """Convert captured activation or gradient tensor into ``(B, C, H, W)``."""
    if isinstance(tensor, tuple):
        tensor = tensor[0]
    if not isinstance(tensor, torch.Tensor):
        raise TypeError("Target layer output/gradient must be a torch.Tensor.")

    if tensor.ndim == 4:
        return tensor
    if tensor.ndim == 3:
        batch, tokens, channels = tensor.shape
        if resolved.expected_grid is not None:
            h, w = resolved.expected_grid
            if h * w != tokens:
                raise ValueError(
                    f"Swin token count {tokens} does not match expected grid {h}x{w}."
                )
        else:
            side = int(math.isqrt(tokens))
            if side * side != tokens:
                raise ValueError(f"Cannot infer square spatial grid from {tokens} tokens.")
            h, w = side, side
        return tensor.reshape(batch, h, w, channels).permute(0, 3, 1, 2).contiguous()

    raise ValueError(f"Unsupported activation/gradient rank for spatial CAM: {tuple(tensor.shape)}")
