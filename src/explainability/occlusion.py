"""Bounded patch occlusion sensitivity with overlap-averaged aggregation."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


def compute_occlusion(
    model: nn.Module,
    input_tensor: torch.Tensor,
    target_class: int | None = None,
    *,
    patch_size: int = 8,
    stride: int = 4,
    baseline_mode: str = "zero",
    internal_batch_size: int = 16,
    memory_layout: str = "contiguous",
) -> dict[str, object]:
    """Measure target-class logit drop when sliding a square occlusion patch."""
    if input_tensor.ndim != 3:
        raise ValueError("Expected single image tensor (C, H, W).")
    _, height, width = input_tensor.shape
    if not (1 <= patch_size <= min(height, width)) or stride < 1:
        raise ValueError("Invalid patch_size or stride.")

    was_training = model.training
    device = next(model.parameters()).device

    try:
        model.eval()
        x = input_tensor.detach().float().to(device)
        if baseline_mode == "zero":
            fill_val = torch.zeros((3, 1, 1), device=device, dtype=torch.float32)
        elif baseline_mode == "mean":
            fill_val = x.mean(dim=(1, 2), keepdim=True)
        else:
            raise ValueError(f"Unsupported occlusion baseline: {baseline_mode}")

        with torch.no_grad():
            x_in = x.unsqueeze(0)
            if memory_layout == "channels_last":
                x_in = x_in.contiguous(memory_format=torch.channels_last)
            base_logits = model(x_in)
            probs = base_logits.softmax(dim=1)[0]
            pred_idx = int(probs.argmax().item())
            chosen_class = pred_idx if target_class is None else int(target_class)
            base_score = float(base_logits[0, chosen_class].item())

        y_starts = list(range(0, max(1, height - patch_size + 1), stride))
        x_starts = list(range(0, max(1, width - patch_size + 1), stride))
        if y_starts[-1] != height - patch_size:
            y_starts.append(height - patch_size)
        if x_starts[-1] != width - patch_size:
            x_starts.append(width - patch_size)

        coords = [(y0, x0) for y0 in y_starts for x0 in x_starts]
        score_drop_sum = np.zeros((height, width), dtype=np.float64)
        counts = np.zeros((height, width), dtype=np.float64)

        with torch.no_grad():
            for start in range(0, len(coords), internal_batch_size):
                chunk = coords[start : start + internal_batch_size]
                batch = x.unsqueeze(0).repeat(len(chunk), 1, 1, 1)
                for idx, (y0, x0) in enumerate(chunk):
                    batch[idx, :, y0 : y0 + patch_size, x0 : x0 + patch_size] = fill_val
                if memory_layout == "channels_last":
                    batch = batch.contiguous(memory_format=torch.channels_last)
                occ_logits = model(batch)
                drops = (base_score - occ_logits[:, chosen_class]).cpu().numpy()
                for drop, (y0, x0) in zip(drops, chunk):
                    score_drop_sum[y0 : y0 + patch_size, x0 : x0 + patch_size] += float(drop)
                    counts[y0 : y0 + patch_size, x0 : x0 + patch_size] += 1.0

        agg = np.divide(
            score_drop_sum,
            counts,
            out=np.zeros_like(score_drop_sum),
            where=counts > 0,
        ).astype(np.float32)

        return {
            "method": "occlusion",
            "target_layer": "input",
            "patch_size": int(patch_size),
            "stride": int(stride),
            "baseline": baseline_mode,
            "windows_evaluated": len(coords),
            "predicted_class_index": pred_idx,
            "target_class": chosen_class,
            "confidence": float(probs[pred_idx].item()),
            "target_score": base_score,
            "probabilities": probs.cpu().tolist(),
            "raw_attribution": np.nan_to_num(agg, nan=0.0, posinf=0.0, neginf=0.0),
        }
    finally:
        model.train(was_training)
