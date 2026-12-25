"""Tests for explanation quality metrics (Deletion/Insertion AUC, similarity)."""
from __future__ import annotations

import unittest

import numpy as np
import torch
import torch.nn as nn

from src.explainability.quality_metrics import (
    attribution_cosine_similarity,
    deletion_insertion_auc,
)


class _ToyClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(3 * 32 * 32, 10)

    def forward(self, x):
        return self.fc(x.reshape(x.shape[0], -1))


class QualityMetricsTests(unittest.TestCase):
    def test_deletion_insertion_auc_bounds_and_degenerate_flag(self):
        torch.manual_seed(0)
        model = _ToyClassifier().eval()
        x = torch.randn(3, 32, 32)
        const_map = np.zeros((32, 32), dtype=np.float32)
        res = deletion_insertion_auc(model, x, const_map, target_class=0, steps=4)
        self.assertTrue(res["degenerate_map"])
        self.assertGreaterEqual(res["deletion_auc"], 0.0)
        self.assertLessEqual(res["deletion_auc"], 1.0)
        self.assertGreaterEqual(res["insertion_auc"], 0.0)
        self.assertLessEqual(res["insertion_auc"], 1.0)
        self.assertEqual(len(res["deletion_curve"]), 5)

    def test_cosine_similarity(self):
        a = np.ones((4, 4), dtype=np.float32)
        self.assertAlmostEqual(attribution_cosine_similarity(a, a), 1.0, places=5)
        self.assertAlmostEqual(attribution_cosine_similarity(a, np.zeros((4, 4))), 0.0, places=5)


if __name__ == "__main__":
    unittest.main()
