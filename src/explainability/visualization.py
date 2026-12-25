"""Visualization helpers rendering original, heatmap, overlay, and side-by-side PNGs."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def denormalize_image(
    normalized_chw: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
) -> np.ndarray:
    """Convert normalized (3, H, W) tensor back into displayable uint8 (H, W, 3)."""
    arr = np.asarray(normalized_chw, dtype=np.float32)
    m = np.asarray(mean, dtype=np.float32).reshape(3, 1, 1)
    s = np.asarray(std, dtype=np.float32).reshape(3, 1, 1)
    img = np.clip(arr * s + m, 0.0, 1.0)
    return (img.transpose(1, 2, 0) * 255.0).round().astype(np.uint8)


def colorize_heatmap(norm_map: np.ndarray, colormap: str = "inferno") -> np.ndarray:
    """Map a normalized [0, 1] 2D heatmap into uint8 RGB."""
    arr = np.clip(np.nan_to_num(np.asarray(norm_map, dtype=np.float32), nan=0.0), 0.0, 1.0)
    cmap = plt.get_cmap(colormap)
    rgba = cmap(arr)
    return (rgba[:, :, :3] * 255.0).round().astype(np.uint8)


def blend_overlay(
    image_rgb: np.ndarray,
    heatmap_rgb: np.ndarray,
    opacity: float = 0.45,
) -> np.ndarray:
    alpha = float(np.clip(opacity, 0.0, 1.0))
    base = np.asarray(image_rgb, dtype=np.float32)
    over = np.asarray(heatmap_rgb, dtype=np.float32)
    blended = np.clip((1.0 - alpha) * base + alpha * over, 0.0, 255.0)
    return blended.round().astype(np.uint8)


def save_explanation_visuals(
    output_dir: Path,
    image_rgb: np.ndarray,
    norm_heatmap: np.ndarray,
    *,
    title: str,
    opacity: float = 0.45,
    colormap: str = "inferno",
) -> dict[str, str]:
    """Save original, heatmap, overlay, and side-by-side comparison PNGs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    heat_rgb = colorize_heatmap(norm_heatmap, colormap=colormap)
    overlay_rgb = blend_overlay(image_rgb, heat_rgb, opacity=opacity)

    orig_path = output_dir / "original.png"
    heat_path = output_dir / "heatmap.png"
    overlay_path = output_dir / "overlay.png"
    panel_path = output_dir / "comparison.png"

    Image.fromarray(image_rgb).save(orig_path)
    Image.fromarray(heat_rgb).save(heat_path)
    Image.fromarray(overlay_rgb).save(overlay_path)

    fig, axes = plt.subplots(1, 3, figsize=(9, 3.2))
    axes[0].imshow(image_rgb)
    axes[0].set_title("Input (32x32)")
    axes[1].imshow(heat_rgb)
    axes[1].set_title("Attribution Heatmap")
    axes[2].imshow(overlay_rgb)
    axes[2].set_title(f"Overlay (alpha={opacity:.2f})")
    for ax in axes:
        ax.axis("off")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(panel_path, dpi=140)
    plt.close(fig)

    return {
        "original_png": str(orig_path),
        "heatmap_png": str(heat_path),
        "overlay_png": str(overlay_path),
        "comparison_png": str(panel_path),
    }
