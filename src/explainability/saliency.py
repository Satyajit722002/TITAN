"""Vanilla input-gradient saliency attribution."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from src.explainability.gradcam import _restore_requires_grad


def compute_saliency(
    model: nn.Module,
    input_tensor: torch.Tensor,
    target_class: int | None = None,
    *,
    signed: bool = False,
    memory_layout: str = "contiguous",
) -> dict[str, object]:
    """Compute d(logit_c) / d(input) saliency map aggregated across channels.

    When ``signed=False`` (default), returns ``max_c |d(y^c)/d(x_c)|`` per pixel.
    When ``signed=True``, returns ``mean_c d(y^c)/d(x_c)`` preserving sign.
    """
    if input_tensor.ndim != 3:
        raise ValueError("Expected single image tensor (C, H, W).")

    was_training = model.training
    grad_flags = {name: p.requires_grad for name, p in model.named_parameters()}
    device = next(model.parameters()).device

    try:
        model.eval()
        for param in model.parameters():
            param.requires_grad_(False)
        model.zero_grad(set_to_none=True)

        batch = input_tensor.unsqueeze(0).to(device).detach().clone()
        if memory_layout == "channels_last":
            batch = batch.contiguous(memory_format=torch.channels_last)
        batch.requires_grad_(True)

        with torch.enable_grad():
            logits = model(batch)
            if not torch.isfinite(logits).all().item():
                raise ValueError("Non-finite logits during saliency computation.")
            probs = logits.detach().softmax(dim=1)[0]
            pred_idx = int(probs.argmax().item())
            chosen_class = pred_idx if target_class is None else int(target_class)
            score = logits[0, chosen_class]
            score.backward()

        grad = batch.grad
        if grad is None:
            raise RuntimeError("Input gradient was not computed.")
        grad_cpu = grad[0].detach().float().cpu()
        if signed:
            sal = grad_cpu.mean(dim=0).numpy().astype(np.float32)
        else:
            sal = grad_cpu.abs().max(dim=0).values.numpy().astype(np.float32)

        return {
            "method": "saliency",
            "target_layer": "input",
            "signed": bool(signed),
            "predicted_class_index": pred_idx,
            "target_class": chosen_class,
            "confidence": float(probs[pred_idx].item()),
            "target_score": float(score.detach().item()),
            "probabilities": probs.cpu().tolist(),
            "gradient_norm": float(grad_cpu.norm().item()),
            "raw_attribution": np.nan_to_num(sal, nan=0.0, posinf=0.0, neginf=0.0),
        }
    finally:
        model.zero_grad(set_to_none=True)
        _restore_requires_grad(model, grad_flags)
        model.train(was_training)
