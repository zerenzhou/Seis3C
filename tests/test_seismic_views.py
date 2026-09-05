from __future__ import annotations

import unittest
from math import pi

import numpy as np
import torch

from src.data.seismic_protocol import shared_3c_rms
from src.data.seismic_views import (
    MISSING_COMPONENT_PATTERNS,
    horizontal_rotate,
    prepare_seismic_view,
    sample_missing_component_masks,
    sample_rotation_angles,
    shared_3c_rms_torch,
)


class RotationTests(unittest.TestCase):
    def test_quarter_turn_rotates_only_horizontal_components(self):
        x = torch.zeros(2, 3, 5)
        x[:, 0] = 3
        x[:, 1] = 1
        x[:, 2] = 2

        rotated = horizontal_rotate(x, pi / 2)

        torch.testing.assert_close(rotated[:, 0], x[:, 0])
        torch.testing.assert_close(rotated[:, 1], -x[:, 2], atol=1e-6, rtol=0)
        torch.testing.assert_close(rotated[:, 2], x[:, 1], atol=1e-6, rtol=0)

    def test_sampled_angles_are_reproducible_and_bounded(self):
        generator_a = torch.Generator().manual_seed(42)
        generator_b = torch.Generator().manual_seed(42)
        angles_a = sample_rotation_angles(64, generator=generator_a)
        angles_b = sample_rotation_angles(64, generator=generator_b)

        torch.testing.assert_close(angles_a, angles_b)
        self.assertGreaterEqual(float(angles_a.min()), 0)
        self.assertLess(float(angles_a.max()), 2 * pi)


class ViewNormalizationTests(unittest.TestCase):
    def setUp(self):
        generator = torch.Generator().manual_seed(7)
        self.x = torch.randn(3, 3, 128, generator=generator)
        self.x += torch.tensor([4.0, -2.0, 0.5]).view(1, 3, 1)

    def test_torch_shared_rms_matches_numpy_protocol(self):
        normalized, mask = shared_3c_rms_torch(self.x)

        expected = np.stack([shared_3c_rms(record.numpy()) for record in self.x])
        torch.testing.assert_close(normalized, torch.from_numpy(expected), rtol=2e-6, atol=2e-6)
        self.assertTrue(mask.all())

    def test_mask_is_applied_before_shared_scale(self):
        mask = torch.tensor([
            [True, False, True],
            [False, True, True],
            [True, False, False],
        ])
        normalized, returned_mask = prepare_seismic_view(self.x, component_mask=mask)

        torch.testing.assert_close(returned_mask, mask)
        for index in range(len(normalized)):
            available = normalized[index, mask[index]]
            self.assertAlmostEqual(float(torch.sqrt(available.square().mean())), 1.0, places=5)
            torch.testing.assert_close(
                normalized[index, ~mask[index]],
                torch.zeros_like(normalized[index, ~mask[index]]),
            )

    def test_rotation_view_is_demeaned_and_jointly_scaled(self):
        angles = torch.tensor([0.0, 0.7, 2.2])
        normalized, _ = prepare_seismic_view(self.x, angles_radians=angles)

        torch.testing.assert_close(
            normalized.mean(dim=-1),
            torch.zeros(3, 3),
            atol=2e-6,
            rtol=0,
        )
        rms = torch.sqrt(normalized.square().mean(dim=(1, 2)))
        torch.testing.assert_close(rms, torch.ones(3), atol=2e-6, rtol=0)


class MissingPatternTests(unittest.TestCase):
    def test_missing_patterns_are_reproducible_and_valid(self):
        generator_a = torch.Generator().manual_seed(123)
        generator_b = torch.Generator().manual_seed(123)
        masks_a, choices_a = sample_missing_component_masks(100, generator=generator_a)
        masks_b, choices_b = sample_missing_component_masks(100, generator=generator_b)

        torch.testing.assert_close(masks_a, masks_b)
        torch.testing.assert_close(choices_a, choices_b)
        allowed = {tuple(pattern) for pattern in MISSING_COMPONENT_PATTERNS.values()}
        self.assertTrue(all(tuple(row.tolist()) in allowed for row in masks_a))
        self.assertTrue(masks_a.any(dim=1).all())


if __name__ == '__main__':
    unittest.main()
