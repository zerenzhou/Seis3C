from __future__ import annotations

import unittest

import torch
import torch.nn as nn

from src.data.seismic_views import prepare_seismic_view
from src.models.seismic_baselines import ZHNormTSFMWrapper, ZOnlyTSFMWrapper


class FakeFeatureWrapper(nn.Module):
    feature_dim = 3

    def __init__(self):
        super().__init__()
        self.freeze_backbone = True
        self.encoder = nn.Linear(3, self.feature_dim, bias=False)
        self.classifier = nn.Linear(self.feature_dim, 2)

    def _preprocess(self, x):
        return x

    def extract_features(self, x):
        summary = torch.stack([
            x.mean(dim=-1).squeeze(1),
            x.square().mean(dim=-1).squeeze(1),
            x.abs().mean(dim=-1).squeeze(1),
        ], dim=-1)
        return self.encoder(summary)


class SeismicBaselineTests(unittest.TestCase):
    def setUp(self):
        generator = torch.Generator().manual_seed(19)
        self.raw = torch.randn(4, 3, 64, generator=generator)

    def test_z_only_ignores_horizontal_components(self):
        model = ZOnlyTSFMWrapper(FakeFeatureWrapper(), num_classes=2).eval()
        changed = self.raw.clone()
        changed[:, 1:] *= 100

        torch.testing.assert_close(model(self.raw), model(changed))

    def test_zh_norm_is_invariant_to_horizontal_rotation(self):
        model = ZHNormTSFMWrapper(FakeFeatureWrapper(), num_classes=2).eval()
        clean, _ = prepare_seismic_view(self.raw)
        rotated, _ = prepare_seismic_view(self.raw, angles_radians=0.83)

        torch.testing.assert_close(model(clean), model(rotated), rtol=2e-6, atol=2e-6)

    def test_backbones_remain_frozen_in_training_mode(self):
        model = ZHNormTSFMWrapper(FakeFeatureWrapper(), num_classes=2)
        model.train()

        self.assertFalse(model.base.training)
        self.assertTrue(all(not parameter.requires_grad for parameter in model.base.parameters()))
        self.assertTrue(all(parameter.requires_grad for parameter in model.classifier.parameters()))


if __name__ == '__main__':
    unittest.main()
