"""Quantitative explanation faithfulness and stability metrics."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


def _trapezoid_auc(ys: list[float]) -> float:
    if len(ys) < 2:
        return float(ys[0]) if ys else 0.0
    xs = np.linspace(0.0, 1.0, len(ys))
    return float(np.trapezoid(np.asarray(ys, dtype=np.float64), xs))


@torch.no_grad()
def deletion_insertion_auc(
    model: nn.Module,
    input_tensor: torch.Tensor,
    attribution_map: np.ndarray,
    target_class: int,
    *,
    steps: int = 8,
    baseline_mode: str = "zero",
    memory_layout: str = "contiguous",
) -> dict[str, object]:
    """Compute bounded Deletion AUC (lower = more faithful) and Insertion AUC (higher = better)."""
    if input_tensor.ndim != 3:
        raise ValueError("Expected single image tensor (C, H, W).")
    _, h, w = input_tensor.shape
    attr = np.asarray(attribution_map, dtype=np.float32)
    if attr.shape != (h, w):
        raise ValueError("Attribution map shape must match input HxW.")
    attr = np.nan_to_num(attr, nan=0.0, posinf=0.0, neginf=0.0)
    degenerate = float(attr.max() - attr.min()) <= 1e-12

    device = next(model.parameters()).device
    x = input_tensor.detach().float().to(device)
    if baseline_mode == "zero":
        baseline = torch.zeros_like(x)
    elif baseline_mode == "mean":
        baseline = x.mean(dim=(1, 2), keepdim=True).expand_as(x).clone()
    else:
        raise ValueError(f"Unsupported baseline_mode: {baseline_mode}")

    # Deterministic pixel ranking (stable tie-breaking).
    flat = attr.reshape(-1)
    order = np.argsort(-flat, kind="mergesort")
    total_pixels = h * w
    fractions = np.linspace(0.0, 1.0, steps + 1)

    del_batch = []
    ins_batch = []
    for frac in fractions:
        k = int(round(float(frac) * total_pixels))
        mask = np.zeros(total_pixels, dtype=np.float32)
        if k > 0:
            mask[order[:k]] = 1.0
        m = torch.from_numpy(mask.reshape(1, h, w)).to(device)
        del_batch.append(x * (1.0 - m) + baseline * m)
        ins_batch.append(baseline * (1.0 - m) + x * m)

    del_t = torch.stack(del_batch)
    ins_t = torch.stack(ins_batch)
    if memory_layout == "channels_last":
        del_t = del_t.contiguous(memory_format=torch.channels_last)
        ins_t = ins_t.contiguous(memory_format=torch.channels_last)

    was_training = model.training
    try:
        model.eval()
        del_probs = model(del_t).softmax(dim=1)[:, target_class].cpu().tolist()
        ins_probs = model(ins_t).softmax(dim=1)[:, target_class].cpu().tolist()
    finally:
        model.train(was_training)

    return {
        "deletion_auc": round(_trapezoid_auc(del_probs), 6),
        "insertion_auc": round(_trapezoid_auc(ins_probs), 6),
        "deletion_curve": [round(float(v), 6) for v in del_probs],
        "insertion_curve": [round(float(v), 6) for v in ins_probs],
        "baseline": baseline_mode,
        "steps": int(steps),
        "degenerate_map": degenerate,
    }


def attribution_cosine_similarity(map_a: np.ndarray, map_b: np.ndarray) -> float:
    """Measure stability/similarity between two 2D attribution maps."""
    a = np.nan_to_num(np.asarray(map_a, dtype=np.float64).reshape(-1), nan=0.0)
    b = np.nan_to_num(np.asarray(map_b, dtype=np.float64).reshape(-1), nan=0.0)
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))
