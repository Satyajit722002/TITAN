"""Architecture-aware Grad-CAM for ConvNeXt (NCHW) and Swin Transformer (BNC)."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.explainability.target_layers import resolve_target_layer, to_spatial_nchw


def safe_normalize_map(raw_map: np.ndarray, mode: str = "minmax") -> np.ndarray:
    """Safely normalize a 2D attribution map without NaN or infinity."""
    arr = np.asarray(raw_map, dtype=np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    if mode == "none":
        return arr
    if mode == "abs_max":
        denom = float(np.max(np.abs(arr)))
        return arr / denom if denom > 0.0 else np.zeros_like(arr)
    # minmax
    lo = float(arr.min())
    hi = float(arr.max())
    if hi - lo <= 1e-12:
        return np.zeros_like(arr)
    return (arr - lo) / (hi - lo)


def _restore_requires_grad(model: nn.Module, flags: dict[str, bool]) -> None:
    for name, param in model.named_parameters():
        if name in flags:
            param.requires_grad_(flags[name])


def compute_gradcam(
    model: nn.Module,
    model_name: str,
    input_tensor: torch.Tensor,
    target_class: int | None = None,
    *,
    target_layer: str | None = None,
    memory_layout: str = "contiguous",
) -> dict[str, object]:
    """Compute raw Grad-CAM heatmap and upscaled 32x32 map using raw target-class logits.

    Formula (Selvaraju et al., 2017):
        alpha_k = (1 / (H * W)) * sum_{i,j} d(y^c) / d(A^k_{i,j})
        L^c = ReLU(sum_k alpha_k * A^k)
    """
    if input_tensor.ndim != 3:
        raise ValueError("Expected single image tensor (C, H, W).")

    resolved = resolve_target_layer(model, model_name, target_layer)
    captured: dict[str, torch.Tensor] = {}

    def fwd_hook(_module: nn.Module, _inp: object, out: object) -> None:
        tensor = out[0] if isinstance(out, tuple) else out
        if isinstance(tensor, torch.Tensor):
            tensor.retain_grad()
            captured["activation"] = tensor

    was_training = model.training
    grad_flags = {name: p.requires_grad for name, p in model.named_parameters()}
    device = next(model.parameters()).device
    hook = resolved.module.register_forward_hook(fwd_hook)

    try:
        model.eval()
        for param in model.parameters():
            param.requires_grad_(True)
        model.zero_grad(set_to_none=True)

        batch = input_tensor.unsqueeze(0).to(device)
        if memory_layout == "channels_last":
            batch = batch.contiguous(memory_format=torch.channels_last)
        batch.requires_grad_(True)

        with torch.enable_grad():
            logits = model(batch)
            if not torch.isfinite(logits).all().item():
                raise ValueError("Non-finite logits during Grad-CAM.")
            probs = logits.detach().softmax(dim=1)[0]
            pred_idx = int(probs.argmax().item())
            chosen_class = pred_idx if target_class is None else int(target_class)
            score = logits[0, chosen_class]
            score.backward()

        act_raw = captured.get("activation")
        if act_raw is None or act_raw.grad is None:
            raise RuntimeError(f"Gradients did not reach target layer: {resolved.name}")

        act = to_spatial_nchw(act_raw.detach().float(), resolved)
        grad = to_spatial_nchw(act_raw.grad.detach().float(), resolved)

        weights = grad.mean(dim=(2, 3), keepdim=True)
        cam = (weights * act).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam_upsampled = F.interpolate(
            cam,
            size=(input_tensor.shape[1], input_tensor.shape[2]),
            mode="bilinear",
            align_corners=False,
        )

        raw_coarse = cam[0, 0].cpu().numpy().astype(np.float32)
        raw_map = cam_upsampled[0, 0].cpu().numpy().astype(np.float32)
        grad_norm = float(grad.norm().item())

        return {
            "method": "gradcam",
            "target_layer": resolved.name,
            "layer_grid": list(raw_coarse.shape),
            "predicted_class_index": pred_idx,
            "target_class": chosen_class,
            "confidence": float(probs[pred_idx].item()),
            "target_score": float(score.detach().item()),
            "probabilities": probs.cpu().tolist(),
            "gradient_norm": grad_norm,
            "raw_attribution": raw_map,
            "raw_coarse_attribution": raw_coarse,
        }
    finally:
        hook.remove()
        model.zero_grad(set_to_none=True)
        captured.clear()
        _restore_requires_grad(model, grad_flags)
        model.train(was_training)
