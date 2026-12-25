"""Tests for architecture-aware target layers and spatial reshaping."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

from src.explainability.target_layers import (
    default_target_layer,
    list_candidate_layers,
    resolve_target_layer,
    to_spatial_nchw,
)

MODELS_DIR = str(Path(__file__).resolve().parents[1] / "src/models")
if MODELS_DIR not in sys.path:
    sys.path.insert(0, MODELS_DIR)
from model_registry import build_model


class TargetLayerTests(unittest.TestCase):
    def test_convnext_layers(self):
        model = build_model("convnext_tiny", num_classes=100, image_size=32, device="cpu")
        default = default_target_layer(model, "convnext_tiny")
        self.assertEqual(default, "backbone.stages.3.blocks.2")
        cands = list_candidate_layers(model, "convnext_tiny")
        self.assertEqual(len(cands), 18)
        resolved = resolve_target_layer(model, "convnext_tiny", default)
        self.assertEqual(resolved.family, "convnext")
        t = torch.randn(1, 768, 4, 4)
        self.assertEqual(tuple(to_spatial_nchw(t, resolved).shape), (1, 768, 4, 4))

    def test_swin_layers_and_bnc_reshape(self):
        model = build_model("swin_tiny", num_classes=100, image_size=32, device="cpu")
        default = default_target_layer(model, "swin_tiny")
        self.assertEqual(default, "backbone.stages.2.blocks.5")
        cands = list_candidate_layers(model, "swin_tiny")
        self.assertEqual(len(cands), 12)
        resolved = resolve_target_layer(model, "swin_tiny", default)
        self.assertEqual(resolved.expected_grid, (4, 4))
        t = torch.randn(1, 16, 384)
        self.assertEqual(tuple(to_spatial_nchw(t, resolved).shape), (1, 384, 4, 4))

        with self.assertRaises(ValueError):
            to_spatial_nchw(torch.randn(1, 15, 384), resolved)

    def test_invalid_layer_rejected(self):
        model = build_model("convnext_tiny", num_classes=100, image_size=32, device="cpu")
        with self.assertRaises(ValueError):
            resolve_target_layer(model, "convnext_tiny", "nonexistent.layer")


if __name__ == "__main__":
    unittest.main()
