"""Grad-CAM++ (Chattopadhay et al., 2018) for ConvNeXt and Swin Transformer."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.explainability.gradcam import _restore_requires_grad
from src.explainability.target_layers import resolve_target_layer, to_spatial_nchw


def compute_gradcam_plus_plus(
    model: nn.Module,
    model_name: str,
    input_tensor: torch.Tensor,
    target_class: int | None = None,
    *,
    target_layer: str | None = None,
    memory_layout: str = "contiguous",
    eps: float = 1e-8,
) -> dict[str, object]:
    """Compute Grad-CAM++ using the closed-form second/third-derivative approximation.

    Reference (Chattopadhay et al., WACV 2018):
        For class score Y^c and activation A^k_{ij}:
        alpha^kc_{ij} = (grad^2) / (2 * grad^2 + sum_{a,b} A^k_{ab} * grad^3 + eps)
        w^c_k = sum_{i,j} alpha^kc_{ij} * ReLU(grad_{ij})
        L^c_{Grad-CAM++} = ReLU(sum_k w^c_k * A^k)

    Note: Higher-order derivatives are computed in float32 via ``create_graph=False``
    on exact analytical powers of the first-order logit gradient (as in the paper's
    exponential score derivation, where d^2(exp(S))/dA^2 = exp(S)*(dS/dA)^2 and
    d^3(exp(S))/dA^3 = exp(S)*(dS/dA)^3).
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
                raise ValueError("Non-finite logits during Grad-CAM++.")
            probs = logits.detach().softmax(dim=1)[0]
            pred_idx = int(probs.argmax().item())
            chosen_class = pred_idx if target_class is None else int(target_class)
            score = logits[0, chosen_class]
            score.backward()

        act_raw = captured.get("activation")
        if act_raw is None or act_raw.grad is None:
            raise RuntimeError(f"Gradients did not reach target layer: {resolved.name}")

        act = to_spatial_nchw(act_raw.detach().float(), resolved)
        grads = to_spatial_nchw(act_raw.grad.detach().float(), resolved)

        # Chattopadhay et al. (2018) Eq. 19 using raw logit gradient powers:
        # positive gradients weighted by alpha coefficients.
        grad_pos = F.relu(grads)
        grad_2 = grads.pow(2)
        grad_3 = grads.pow(3)
        global_sum = act.sum(dim=(2, 3), keepdim=True)
        denom = 2.0 * grad_2 + global_sum * grad_3
        # Avoid division by zero where gradients vanish.
        denom = torch.where(denom.abs() > eps, denom, torch.full_like(denom, eps))
        alphas = grad_2 / denom
        # Paper defines alpha_ij = 0 where gradient == 0.
        alphas = torch.where(grads > 0, alphas, torch.zeros_like(alphas))

        weights = (alphas * grad_pos).sum(dim=(2, 3), keepdim=True)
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
        raw_coarse = np.nan_to_num(raw_coarse, nan=0.0, posinf=0.0, neginf=0.0)
        raw_map = np.nan_to_num(raw_map, nan=0.0, posinf=0.0, neginf=0.0)

        return {
            "method": "gradcam_plus_plus",
            "target_layer": resolved.name,
            "layer_grid": list(raw_coarse.shape),
            "predicted_class_index": pred_idx,
            "target_class": chosen_class,
            "confidence": float(probs[pred_idx].item()),
            "target_score": float(score.detach().item()),
            "probabilities": probs.cpu().tolist(),
            "gradient_norm": float(grads.norm().item()),
            "raw_attribution": raw_map,
            "raw_coarse_attribution": raw_coarse,
        }
    finally:
        hook.remove()
        model.zero_grad(set_to_none=True)
        captured.clear()
        _restore_requires_grad(model, grad_flags)
        model.train(was_training)
