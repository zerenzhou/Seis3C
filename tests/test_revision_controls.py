"""Tests for revision controls: token-level concat, station split, training seeds."""
from __future__ import annotations

import unittest

import pandas as pd
import torch

from scripts.run_e1_e2_seis3c import METHODS, _parse_run_key, _run_key
from src.data.pnw_lp import _drop_cross_split_events, _station_keys
from src.models.seis3c_adapter import Seis3CAdapter, TokenConcatAdapter
from tests.test_seis3c_adapter import FakeTokenWrapper


class TokenConcatAdapterTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(3)
        self.base = FakeTokenWrapper()
        target = Seis3CAdapter(self.base, num_classes=2, adapter_dim=8, num_heads=2)
        self.target = target.num_params(trainable_only=True)
        self.model = TokenConcatAdapter(
            self.base,
            num_classes=2,
            target_trainable_params=self.target,
            adapter_dim=8,
        )

    def test_trainable_parameters_match_seis3c_within_one_hidden_unit(self):
        trainable = self.model.num_params(trainable_only=True)
        self.assertLessEqual(abs(trainable - self.target), 2 * 3 * 8 + 1)

    def test_backbone_is_frozen_and_output_shape(self):
        self.assertFalse(any(p.requires_grad for p in self.base.parameters()))
        logits = self.model(torch.randn(5, 3, 16))
        self.assertEqual(tuple(logits.shape), (5, 2))

    def test_has_no_cross_component_structure(self):
        names = {name for name, _ in self.model.named_parameters()}
        for forbidden in ('component_embedding', 'mask_embedding', 'component_attention', 'pool_gate'):
            self.assertFalse(any(forbidden in name for name in names), forbidden)
        self.assertFalse(self.model.supports_component_mask)

    def test_component_order_matters(self):
        # Concatenation keeps per-component position, unlike symmetric pooling.
        self.model.eval()
        x = torch.randn(2, 3, 16)
        swapped = x[:, [1, 0, 2], :]
        self.assertFalse(torch.allclose(self.model(x), self.model(swapped)))

    def test_z_only_variant_uses_only_vertical_and_matches_capacity(self):
        model = TokenConcatAdapter(self.base, num_classes=2, target_trainable_params=self.target,
                                   adapter_dim=8, components=(0,))
        self.assertLessEqual(abs(model.num_params(trainable_only=True) - self.target), 2 * 8 + 1)
        model.eval()
        x = torch.randn(2, 3, 16)
        changed = x.clone(); changed[:, 1:] = torch.randn(2, 2, 16)
        torch.testing.assert_close(model(x), model(changed))
        self.assertEqual(METHODS['token_z_only_matched']['components'], (0,))

    def test_methods_registered(self):
        self.assertEqual(METHODS['token_concat_matched']['training_mode'], 'clean')
        self.assertEqual(METHODS['token_concat_matched_robust']['training_mode'], 'robust')


class StationSplitTests(unittest.TestCase):
    def test_drop_cross_split_events_keeps_train_and_removes_leaking_events(self):
        frame = pd.DataFrame({
            'event_id': ['a', 'a', 'b', 'b', 'c', 'd', 'd'],
            'split':    ['train', 'test', 'val', 'test', 'test', 'val', 'val'],
        })
        kept, dropped = _drop_cross_split_events(frame)
        self.assertEqual(dropped, 2)  # a@test (seen in train), b@test (seen in val)
        self.assertEqual(sorted(kept['event_id'] + ':' + kept['split']),
                         sorted(['a:train', 'b:val', 'c:test', 'd:val', 'd:val']))
        train_events = set(kept.loc[kept['split'] == 'train', 'event_id'])
        held_out = set(kept.loc[kept['split'] != 'train', 'event_id'])
        self.assertFalse(train_events & held_out)

    def test_station_keys_combine_network_and_code(self):
        frame = pd.DataFrame({'station_network_code': ['UW', None], 'station_code': ['GNW', 'X1']})
        self.assertEqual(_station_keys(frame).tolist(), ['station:UW.GNW', 'station:unknown.X1'])


class RunKeyTests(unittest.TestCase):
    def test_historical_key_unchanged_when_train_seed_equals_split_seed(self):
        self.assertEqual(_run_key('seis3c_robust', 42, 42), 'seis3c_robust__seed42')

    def test_round_trip_with_distinct_train_seed(self):
        key = _run_key('seis3c_robust', 123, 7)
        self.assertEqual(key, 'seis3c_robust__seed123__init7')
        self.assertEqual(_parse_run_key(key), ('seis3c_robust', 123, 7))
        self.assertEqual(_parse_run_key('concat__seed2024'), ('concat', 2024, 2024))


if __name__ == '__main__':
    unittest.main()


class NaturalMaskTests(unittest.TestCase):
    def tearDown(self):
        from src.data.seismic_views import set_infer_natural_mask
        set_infer_natural_mask(False)

    def _z_only_record(self):
        x = torch.zeros(1, 3, 50)
        x[0, 0] = torch.sin(torch.linspace(0, 6, 50)) + 0.3
        return x

    def test_default_keeps_historical_behaviour(self):
        from src.data.seismic_views import prepare_seismic_view
        view, mask = prepare_seismic_view(self._z_only_record())
        self.assertTrue(mask.all())
        # RMS over three components: Z is scaled up by sqrt(3)
        self.assertAlmostEqual(float(view[0, 0].square().mean()), 3.0, places=3)

    def test_inferred_mask_drops_zero_channels_and_fixes_rms(self):
        from src.data.seismic_views import prepare_seismic_view, set_infer_natural_mask
        set_infer_natural_mask(True)
        view, mask = prepare_seismic_view(self._z_only_record())
        self.assertEqual(mask.tolist(), [[True, False, False]])
        self.assertAlmostEqual(float(view[0, 0].square().mean()), 1.0, places=3)

    def test_inferred_mask_matches_synthetic_z_only(self):
        from src.data.seismic_views import fixed_condition_mask, prepare_seismic_view, set_infer_natural_mask
        x = torch.randn(2, 3, 40)
        synthetic, synthetic_mask = prepare_seismic_view(
            x, component_mask=fixed_condition_mask('z_only', 2, device='cpu'))
        natural = x.clone(); natural[:, 1:] = 0
        set_infer_natural_mask(True)
        inferred, inferred_mask = prepare_seismic_view(natural)
        torch.testing.assert_close(inferred, synthetic)
        self.assertTrue(torch.equal(inferred_mask, synthetic_mask))

    def test_all_zero_after_drop_keeps_requested_mask(self):
        from src.data.seismic_views import fixed_condition_mask, prepare_seismic_view, set_infer_natural_mask
        set_infer_natural_mask(True)
        _, mask = prepare_seismic_view(
            self._z_only_record(), component_mask=fixed_condition_mask('drop_z', 1, device='cpu'))
        self.assertEqual(mask.tolist(), [[False, True, True]])
