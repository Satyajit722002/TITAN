"""Filesystem artifact storage for raw attribution arrays, PNGs, and metadata JSON."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from configs.training_config import PROJECT_ROOT

DEFAULT_EXPLAINABILITY_ROOT = PROJECT_ROOT / "outputs/explainability/artifacts"


def save_explanation_artifacts(
    output_dir: Path,
    raw_attribution: np.ndarray,
    metadata: dict[str, Any],
    *,
    visual_paths: dict[str, str] | None = None,
) -> dict[str, str]:
    """Persist raw numerical attribution (.npy), metadata JSON, and visual paths."""
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_path = output_dir / "raw_attribution.npy"
    np.save(raw_path, np.asarray(raw_attribution, dtype=np.float32))

    artifacts: dict[str, str] = {"raw_attribution_npy": str(raw_path)}
    if visual_paths:
        artifacts.update(visual_paths)

    meta_payload = dict(metadata, artifacts=artifacts)
    meta_path = output_dir / "metadata.json"
    meta_path.write_text(
        json.dumps(meta_payload, indent=2, allow_nan=False, default=str),
        encoding="utf-8",
    )
    artifacts["metadata_json"] = str(meta_path)
    return artifacts
