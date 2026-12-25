"""Batched Integrated Gradients (Sundararajan et al., 2017) with convergence delta."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from src.explainability.gradcam import _restore_requires_grad


def _build_baseline(input_tensor: torch.Tensor, mode: str) -> torch.Tensor:
    if mode == "zero":
        return torch.zeros_like(input_tensor)
    if mode == "mean":
        return input_tensor.mean(dim=(1, 2), keepdim=True).expand_as(input_tensor).clone()
    raise ValueError(f"Unsupported Integrated Gradients baseline: {mode}")


def compute_integrated_gradients(
    model: nn.Module,
    input_tensor: torch.Tensor,
    target_class: int | None = None,
    *,
    steps: int = 32,
    baseline_mode: str = "zero",
    internal_batch_size: int = 8,
    memory_layout: str = "contiguous",
) -> dict[str, object]:
    """Compute Integrated Gradients using the midpoint Riemann approximation.

    Completeness check:
        delta = | (F(x) - F(x_0)) - sum_i IG_i |
    Uses bounded internal batching so peak VRAM stays safe on 4 GB GPUs.
    """
    if input_tensor.ndim != 3:
        raise ValueError("Expected single image tensor (C, H, W).")
    if steps < 1 or internal_batch_size < 1:
        raise ValueError("steps and internal_batch_size must be >= 1.")

    was_training = model.training
    grad_flags = {name: p.requires_grad for name, p in model.named_parameters()}
    device = next(model.parameters()).device

    try:
        model.eval()
        for param in model.parameters():
            param.requires_grad_(False)

        x = input_tensor.detach().float().to(device)
        baseline = _build_baseline(x, baseline_mode)
        diff = x - baseline

        # Baseline & input scores for target class and completeness delta.
        with torch.no_grad():
            x_in = x.unsqueeze(0)
            b_in = baseline.unsqueeze(0)
            if memory_layout == "channels_last":
                x_in = x_in.contiguous(memory_format=torch.channels_last)
                b_in = b_in.contiguous(memory_format=torch.channels_last)
            logits_x = model(x_in)
            logits_b = model(b_in)
            probs = logits_x.softmax(dim=1)[0]
            pred_idx = int(probs.argmax().item())
            chosen_class = pred_idx if target_class is None else int(target_class)
            fx = float(logits_x[0, chosen_class].item())
            fb = float(logits_b[0, chosen_class].item())

        # Midpoint Riemann quadrature across (0, 1)
        alphas = (torch.arange(steps, device=device, dtype=torch.float32) + 0.5) / float(steps)
        total_grads = torch.zeros_like(x)

        for start in range(0, steps, internal_batch_size):
            alpha_chunk = alphas[start : start + internal_batch_size]
            scaled = baseline.unsqueeze(0) + alpha_chunk.view(-1, 1, 1, 1) * diff.unsqueeze(0)
            if memory_layout == "channels_last":
                scaled = scaled.contiguous(memory_format=torch.channels_last)
            scaled.requires_grad_(True)
            with torch.enable_grad():
                logits = model(scaled)
                score_sum = logits[:, chosen_class].sum()
                score_sum.backward()
            if scaled.grad is None:
                raise RuntimeError("Missing gradients during Integrated Gradients.")
            total_grads += scaled.grad.detach().float().sum(dim=0)
            del scaled, logits, score_sum

        avg_grads = total_grads / float(steps)
        ig_tensor = (diff * avg_grads).cpu()
        convergence_delta = float(abs((fx - fb) - float(ig_tensor.sum().item())))

        # Per-pixel magnitude map aggregated across channels
        attr_map = ig_tensor.abs().sum(dim=0).numpy().astype(np.float32)

        return {
            "method": "integrated_gradients",
            "target_layer": "input",
            "steps": int(steps),
            "baseline": baseline_mode,
            "integration_rule": "midpoint_riemann",
            "internal_batch_size": int(internal_batch_size),
            "predicted_class_index": pred_idx,
            "target_class": chosen_class,
            "confidence": float(probs[pred_idx].item()),
            "target_score": fx,
            "baseline_score": fb,
            "convergence_delta": convergence_delta,
            "probabilities": probs.cpu().tolist(),
            "raw_attribution": np.nan_to_num(attr_map, nan=0.0, posinf=0.0, neginf=0.0),
            "signed_attribution_chw": ig_tensor.numpy().astype(np.float32),
        }
    finally:
        model.zero_grad(set_to_none=True)
        _restore_requires_grad(model, grad_flags)
        model.train(was_training)
