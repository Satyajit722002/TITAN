"""Unit tests for configs.explainability_config."""
from __future__ import annotations

import unittest

from configs.explainability_config import ExplainabilityConfig, SUPPORTED_METHODS


class ExplainabilityConfigTests(unittest.TestCase):
    def test_valid_defaults(self):
        cfg = ExplainabilityConfig(
            model_name="convnext_tiny",
            experiment_id="convnext_tiny_test",
        )
        self.assertEqual(cfg.device, "cpu")
        self.assertEqual(cfg.method, "gradcam")
        self.assertEqual(cfg.ig_steps, 32)
        self.assertEqual(cfg.internal_batch_size, 8)
        self.assertEqual(cfg.to_dict()["model_name"], "convnext_tiny")

    def test_all_methods_accepted(self):
        for m in SUPPORTED_METHODS:
            cfg = ExplainabilityConfig(
                model_name="swin_tiny",
                experiment_id="swin_tiny_test",
                method=m,
            )
            self.assertEqual(cfg.method, m)

    def test_invalid_values_rejected(self):
        bad_cases = [
            dict(model_name="bad", experiment_id="bad_1"),
            dict(model_name="convnext_tiny", experiment_id="swin_tiny_1"),
            dict(model_name="convnext_tiny", experiment_id="convnext_tiny_1", method="magic"),
            dict(model_name="convnext_tiny", experiment_id="convnext_tiny_1", target_class=100),
            dict(model_name="convnext_tiny", experiment_id="convnext_tiny_1", target_class=-1),
            dict(model_name="convnext_tiny", experiment_id="convnext_tiny_1", ig_steps=0),
            dict(model_name="convnext_tiny", experiment_id="convnext_tiny_1", occlusion_patch=40),
            dict(model_name="convnext_tiny", experiment_id="convnext_tiny_1", overlay_opacity=1.5),
            dict(model_name="convnext_tiny", experiment_id="convnext_tiny_1", min_free_vram_mib=100.0),
        ]
        for kwargs in bad_cases:
            with self.assertRaises(ValueError):
                ExplainabilityConfig(**kwargs)


if __name__ == "__main__":
    unittest.main()
