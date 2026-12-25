"""CPU tests for Saliency, Integrated Gradients completeness, and Occlusion."""
from __future__ import annotations

import unittest

import numpy as np
import torch
import torch.nn as nn

from src.explainability.integrated_gradients import compute_integrated_gradients
from src.explainability.occlusion import compute_occlusion
from src.explainability.saliency import compute_saliency


class _LinearToyModel(nn.Module):
    """Exact linear model where IG completeness delta should be ~0."""

    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(3 * 32 * 32, 100)

    def forward(self, x):
        return self.fc(x.reshape(x.shape[0], -1))


class AttributionMethodTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.model = _LinearToyModel().eval()
        self.x = torch.randn(3, 32, 32)

    def test_saliency_abs_and_signed(self):
        abs_res = compute_saliency(self.model, self.x, target_class=2, signed=False)
        sgn_res = compute_saliency(self.model, self.x, target_class=2, signed=True)
        self.assertEqual(abs_res["raw_attribution"].shape, (32, 32))
        self.assertTrue(np.all(abs_res["raw_attribution"] >= 0.0))
        self.assertEqual(sgn_res["raw_attribution"].shape, (32, 32))
        self.assertTrue(np.isfinite(sgn_res["raw_attribution"]).all())

    def test_integrated_gradients_completeness_on_linear_model(self):
        res = compute_integrated_gradients(
            self.model,
            self.x,
            target_class=5,
            steps=16,
            baseline_mode="zero",
            internal_batch_size=4,
        )
        self.assertEqual(res["raw_attribution"].shape, (32, 32))
        self.assertTrue(np.isfinite(res["raw_attribution"]).all())
        self.assertLess(res["convergence_delta"], 1e-4)

    def test_occlusion_aggregation(self):
        res = compute_occlusion(
            self.model,
            self.x,
            target_class=1,
            patch_size=16,
            stride=8,
            baseline_mode="zero",
            internal_batch_size=8,
        )
        self.assertEqual(res["raw_attribution"].shape, (32, 32))
        self.assertTrue(np.isfinite(res["raw_attribution"]).all())
        self.assertGreater(res["windows_evaluated"], 1)


if __name__ == "__main__":
    unittest.main()
