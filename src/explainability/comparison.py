"""Cross-architecture explanation comparison (ConvNeXt Tiny vs Swin Tiny)."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from configs.explainability_config import ExplainabilityConfig
from configs.training_config import PROJECT_ROOT
from src.explainability.engine import ExplainabilityEngine
from src.explainability.quality_metrics import attribution_cosine_similarity


def compare_explanations(
    image_path: Path,
    convnext_experiment_id: str,
    swin_experiment_id: str,
    *,
    method: str = "gradcam",
    target_class: int | None = None,
    device: str = "cpu",
    compute_quality: bool = True,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Compare explanations across ConvNeXt Tiny and Swin Tiny on the same input.

    Notes whether both models were explained for a shared ``target_class`` or
    for each model's own predicted class.
    """
    out = (
        Path(output_dir)
        if output_dir is not None
        else PROJECT_ROOT / "outputs/explainability/comparisons" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    )
    out.mkdir(parents=True, exist_ok=True)

    engine = ExplainabilityEngine()
    try:
        conv_cfg = ExplainabilityConfig(
            model_name="convnext_tiny",
            experiment_id=convnext_experiment_id,
            method=method,
            target_class=target_class,
            device=device,
            compute_quality=compute_quality,
            export_artifacts=True,
        )
        swin_cfg = ExplainabilityConfig(
            model_name="swin_tiny",
            experiment_id=swin_experiment_id,
            method=method,
            target_class=target_class,
            device=device,
            compute_quality=compute_quality,
            export_artifacts=True,
        )

        # Sequential execution keeps VRAM safe on 4 GB GPUs.
        conv_res = engine.explain(conv_cfg, image_path, output_dir=out / "convnext_tiny")
        engine.cache.clear()
        swin_res = engine.explain(swin_cfg, image_path, output_dir=out / "swin_tiny")
        engine.cache.clear()

        conv_raw = np.load(conv_res["artifacts"]["raw_attribution_npy"])
        swin_raw = np.load(swin_res["artifacts"]["raw_attribution_npy"])
        cosine_sim = round(attribution_cosine_similarity(conv_raw, swin_raw), 6)

        shared_target = conv_res["target_class"] == swin_res["target_class"]
        summary = {
            "image": str(image_path),
            "method": method,
            "device": device,
            "comparison_mode": "shared_target_class" if shared_target else "per_model_predicted_class",
            "shared_target_class": shared_target,
            "attribution_cosine_similarity": cosine_sim,
            "convnext_tiny": conv_res,
            "swin_tiny": swin_res,
            "output_dir": str(out),
        }
        (out / "comparison_summary.json").write_text(
            json.dumps(summary, indent=2, allow_nan=False, default=str),
            encoding="utf-8",
        )
        return summary
    finally:
        engine.cache.clear()
