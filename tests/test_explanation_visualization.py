"""Tests for XAI visualization PNGs and artifact persistence."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.explainability.artifacts import save_explanation_artifacts
from src.explainability.visualization import (
    blend_overlay,
    colorize_heatmap,
    denormalize_image,
    save_explanation_visuals,
)


class VisualizationTests(unittest.TestCase):
    def test_visuals_and_artifacts_roundtrip(self):
        mean = np.array([0.5, 0.5, 0.5], dtype=np.float32)
        std = np.array([0.2, 0.2, 0.2], dtype=np.float32)
        chw = np.zeros((3, 32, 32), dtype=np.float32)
        img = denormalize_image(chw, mean, std)
        self.assertEqual(img.shape, (32, 32, 3))
        self.assertEqual(img.dtype, np.uint8)

        heat = np.linspace(0.0, 1.0, 32 * 32, dtype=np.float32).reshape(32, 32)
        h_rgb = colorize_heatmap(heat)
        overlay = blend_overlay(img, h_rgb, opacity=0.5)
        self.assertEqual(h_rgb.shape, (32, 32, 3))
        self.assertEqual(overlay.shape, (32, 32, 3))

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "art"
            visuals = save_explanation_visuals(out, img, heat, title="test")
            for p in visuals.values():
                self.assertTrue(Path(p).is_file())
            artifacts = save_explanation_artifacts(
                out,
                heat,
                {"explanation_id": "test-id", "method": "gradcam"},
                visual_paths=visuals,
            )
            self.assertTrue(Path(artifacts["raw_attribution_npy"]).is_file())
            loaded = np.load(artifacts["raw_attribution_npy"])
            self.assertTrue(np.allclose(loaded, heat))
            meta = json.loads(Path(artifacts["metadata_json"]).read_text(encoding="utf-8"))
            self.assertEqual(meta["explanation_id"], "test-id")


if __name__ == "__main__":
    unittest.main()
