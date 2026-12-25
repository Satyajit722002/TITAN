"""CPU tests for Grad-CAM and Grad-CAM++ across ConvNeXt Tiny and Swin Tiny."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

from src.explainability.gradcam import compute_gradcam, safe_normalize_map
from src.explainability.gradcam_plus_plus import compute_gradcam_plus_plus

MODELS_DIR = str(Path(__file__).resolve().parents[1] / "src/models")
if MODELS_DIR not in sys.path:
    sys.path.insert(0, MODELS_DIR)
from model_registry import build_model


class GradCAMTests(unittest.TestCase):
    def test_safe_normalize_constant_and_nonfinite(self):
        const = np.full((8, 8), 5.0, dtype=np.float32)
        self.assertTrue(np.all(safe_normalize_map(const, "minmax") == 0.0))
        bad = np.array([[np.nan, np.inf], [-np.inf, 1.0]], dtype=np.float32)
        out = safe_normalize_map(bad, "minmax")
        self.assertTrue(np.isfinite(out).all())

    def test_convnext_gradcam_and_gradcam_pp_preserve_model_state(self):
        torch.manual_seed(0)
        model = build_model("convnext_tiny", device="cpu").eval().requires_grad_(False)
        x = torch.randn(3, 32, 32)
        before_w = model.head.classifier.weight.detach().clone()
        before_out = model(x.unsqueeze(0)).detach()

        gc = compute_gradcam(model, "convnext_tiny", x, target_class=7)
        gcpp = compute_gradcam_plus_plus(model, "convnext_tiny", x, target_class=7)

        for res in (gc, gcpp):
            self.assertEqual(res["raw_attribution"].shape, (32, 32))
            self.assertTrue(np.isfinite(res["raw_attribution"]).all())
            self.assertEqual(res["target_class"], 7)
            self.assertGreater(res["gradient_norm"], 0.0)
            self.assertTrue(np.all(res["raw_attribution"] >= 0.0))

        # No hooks left behind, no weight mutation, identical subsequent inference
        self.assertEqual(len(model.backbone.stages[3].blocks[2]._forward_hooks), 0)
        self.assertFalse(model.training)
        self.assertFalse(model.head.classifier.weight.requires_grad)
        self.assertTrue(torch.equal(model.head.classifier.weight, before_w))
        self.assertTrue(torch.allclose(model(x.unsqueeze(0)).detach(), before_out, atol=1e-6))

    def test_swin_gradcam_and_gradcam_pp(self):
        torch.manual_seed(0)
        model = build_model("swin_tiny", device="cpu").eval().requires_grad_(False)
        x = torch.randn(3, 32, 32)

        gc = compute_gradcam(model, "swin_tiny", x, target_class=3)
        gcpp = compute_gradcam_plus_plus(model, "swin_tiny", x, target_class=3)

        for res in (gc, gcpp):
            self.assertEqual(res["raw_attribution"].shape, (32, 32))
            self.assertEqual(res["layer_grid"], [4, 4])
            self.assertTrue(np.isfinite(res["raw_attribution"]).all())
            self.assertGreater(res["gradient_norm"], 0.0)
        self.assertEqual(len(model.backbone.stages[2].blocks[5]._forward_hooks), 0)


if __name__ == "__main__":
    unittest.main()
