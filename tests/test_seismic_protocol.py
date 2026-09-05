from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.data.seismic_protocol import (
    assign_group_splits,
    audit_group_overlap,
    choose_crop_start,
    crop_waveform,
    deterministic_rng,
    shared_3c_rms,
    station_time_group_keys,
    supports_full_onset_range,
)


class GroupSplitTests(unittest.TestCase):
    def test_group_assignments_are_order_independent_and_disjoint(self):
        metadata = pd.DataFrame({
            'group': np.repeat([f'event-{idx:02d}' for idx in range(20)], 3),
        })
        assigned = metadata.assign(
            split=assign_group_splits(metadata, 'group', seed=42),
        )
        shuffled = metadata.sample(frac=1, random_state=9).reset_index(drop=True)
        shuffled = shuffled.assign(
            split=assign_group_splits(shuffled, 'group', seed=42),
        )

        mapping = assigned.drop_duplicates('group').set_index('group')['split'].to_dict()
        shuffled_mapping = (
            shuffled.drop_duplicates('group').set_index('group')['split'].to_dict()
        )
        self.assertEqual(mapping, shuffled_mapping)
        self.assertEqual(
            audit_group_overlap(assigned, group_col='group', split_col='split')[
                'n_overlapping_groups'
            ],
            0,
        )
        self.assertEqual(set(mapping.values()), {'train', 'val', 'test'})

    def test_overlap_audit_detects_leakage(self):
        metadata = pd.DataFrame({
            'group': ['a', 'a', 'b'],
            'split': ['train', 'test', 'test'],
        })
        audit = audit_group_overlap(metadata, group_col='group', split_col='split')
        self.assertEqual(audit['n_overlapping_groups'], 1)
        self.assertEqual(audit['overlapping_groups'], ['a'])

    def test_noise_group_combines_station_and_utc_day(self):
        metadata = pd.DataFrame({
            'station_network_code': ['UW', 'UW', 'UW', 'UW'],
            'station_code': ['AAA', 'AAA', 'AAA', 'BBB'],
            'trace_start_time': [
                '2020-01-01T00:01:00Z',
                '2020-01-01T23:59:00Z',
                '2020-01-02T00:01:00Z',
                '2020-01-01T00:01:00Z',
            ],
        })
        keys = station_time_group_keys(metadata, time_block='1D')
        self.assertEqual(keys.iloc[0], keys.iloc[1])
        self.assertNotEqual(keys.iloc[0], keys.iloc[2])
        self.assertNotEqual(keys.iloc[0], keys.iloc[3])


class CropProtocolTests(unittest.TestCase):
    def test_full_onset_range_filter_rejects_boundary_picks(self):
        eligible = supports_full_onset_range(
            [299, 300, 3150, 3151, np.nan],
            trace_samples=6000,
            window_samples=3000,
        )
        np.testing.assert_array_equal(
            eligible,
            [False, True, True, False, False],
        )

    def test_fixed_arrival_crop_preserves_historical_quarter_position(self):
        start, info = choose_crop_start(
            15001,
            3000,
            mode='p_arrival',
            arrival_sample=6733,
        )
        self.assertEqual(start, 6733 - 750)
        self.assertAlmostEqual(info['arrival_fraction'], 0.25)

    def test_random_onset_is_reproducible_and_in_range(self):
        kwargs = dict(
            trace_samples=15001,
            window_samples=3000,
            mode='random_onset',
            arrival_sample=6733,
            onset_fraction_range=(0.1, 0.5),
        )
        start_a, info_a = choose_crop_start(
            **kwargs,
            rng=deterministic_rng(42, 'train', 0, 'pnw:12'),
        )
        start_b, info_b = choose_crop_start(
            **kwargs,
            rng=deterministic_rng(42, 'train', 0, 'pnw:12'),
        )
        self.assertEqual(start_a, start_b)
        self.assertEqual(info_a, info_b)
        self.assertGreaterEqual(info_a['arrival_fraction'], 0.1)
        self.assertLessEqual(info_a['arrival_fraction'], 0.5)

        starts = {
            choose_crop_start(
                **kwargs,
                rng=deterministic_rng(42, 'train', epoch, 'pnw:12'),
            )[0]
            for epoch in range(6)
        }
        self.assertGreater(len(starts), 1)

    def test_noise_random_crop_and_padding_have_fixed_shape(self):
        trace = np.arange(3 * 6000, dtype=np.float32).reshape(3, 6000)
        crop, info = crop_waveform(
            trace,
            3000,
            mode='random_onset',
            rng=deterministic_rng(123, 'test', 'noise:4'),
        )
        self.assertEqual(crop.shape, (3, 3000))
        self.assertTrue(np.isnan(info['arrival_fraction']))
        self.assertGreaterEqual(info['crop_start_sample'], 0)
        self.assertLessEqual(info['crop_stop_sample'], 6000)

        padded, pad_info = crop_waveform(
            trace[:, :1000],
            3000,
            mode='center',
        )
        self.assertEqual(padded.shape, (3, 3000))
        self.assertTrue(pad_info['crop_was_padded'])
        np.testing.assert_array_equal(padded[:, 1000:], 0)


class SharedRmsTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7)
        self.trace = rng.normal(size=(3, 512)).astype(np.float32)
        self.trace += np.asarray([[4.0], [-2.0], [0.5]], dtype=np.float32)

    def test_shared_rms_demeans_and_uses_one_scale(self):
        normalized, scale = shared_3c_rms(self.trace, return_scale=True)
        np.testing.assert_allclose(normalized.mean(axis=-1), 0.0, atol=2e-6)
        self.assertAlmostEqual(float(np.sqrt(np.mean(normalized ** 2))), 1.0, places=6)
        self.assertGreater(scale, 0)

        centered = self.trace - self.trace.mean(axis=-1, keepdims=True)
        ratios_before = np.sqrt(np.mean(centered ** 2, axis=-1))
        ratios_after = np.sqrt(np.mean(normalized ** 2, axis=-1))
        np.testing.assert_allclose(
            ratios_before / ratios_before[0],
            ratios_after / ratios_after[0],
            rtol=1e-6,
        )

    def test_missing_components_are_excluded_from_scale(self):
        normalized = shared_3c_rms(
            self.trace,
            component_mask=np.asarray([True, False, True]),
        )
        np.testing.assert_array_equal(normalized[1], 0.0)
        available = normalized[[0, 2]]
        self.assertAlmostEqual(float(np.sqrt(np.mean(available ** 2))), 1.0, places=6)

    def test_shared_rms_commutes_with_horizontal_rotation(self):
        angle = np.deg2rad(37.0)

        def rotate(trace):
            rotated = trace.copy()
            north, east = trace[1].copy(), trace[2].copy()
            rotated[1] = np.cos(angle) * north - np.sin(angle) * east
            rotated[2] = np.sin(angle) * north + np.cos(angle) * east
            return rotated

        normalized_then_rotated = rotate(shared_3c_rms(self.trace))
        rotated_then_normalized = shared_3c_rms(rotate(self.trace))
        np.testing.assert_allclose(
            normalized_then_rotated,
            rotated_then_normalized,
            rtol=2e-6,
            atol=2e-6,
        )


if __name__ == '__main__':
    unittest.main()
