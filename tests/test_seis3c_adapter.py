from __future__ import annotations

import unittest
from types import SimpleNamespace

import torch
import torch.nn as nn

from src.models.seis3c_adapter import Seis3CAdapter
from src.models.sundial_wrapper import SundialWrapper


class FakeTokenWrapper(nn.Module):
    feature_dim = 6

    def __init__(self):
        super().__init__()
        self.encoder = nn.Linear(1, self.feature_dim, bias=False)
        nn.init.constant_(self.encoder.weight, 0.25)

    def _preprocess(self, x: torch.Tensor) -> torch.Tensor:
        return x.squeeze(1)

    def extract_tokens(self, x: torch.Tensor) -> torch.Tensor:
        chunks = x.reshape(x.shape[0], 4, -1).mean(dim=-1, keepdim=True)
        return self.encoder(chunks)


class FakeSundialBackbone(nn.Module):
    def forward(self, x: torch.Tensor, *, output_hidden_states: bool):
        if not output_hidden_states:
            raise AssertionError('hidden states must be requested')
        tokens = x.reshape(x.shape[0], 4, -1).mean(dim=-1, keepdim=True)
        tokens = tokens.repeat(1, 1, 5)
        return SimpleNamespace(hidden_states=(tokens * 0.5, tokens))


class SundialTokenTests(unittest.TestCase):
    def test_extract_tokens_preserves_temporal_axis(self):
        wrapper = SundialWrapper.__new__(SundialWrapper)
        nn.Module.__init__(wrapper)
        wrapper.backbone = FakeSundialBackbone()
        x = torch.arange(32, dtype=torch.float32).reshape(2, 16)

        tokens = wrapper.extract_tokens(x)
        features = wrapper.extract_features(x)

        self.assertEqual(tuple(tokens.shape), (2, 4, 5))
        torch.testing.assert_close(features, tokens.mean(dim=1))


class Seis3CAdapterTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)
        self.base = FakeTokenWrapper()
        self.model = Seis3CAdapter(
            self.base,
            num_classes=3,
            adapter_dim=8,
            num_heads=2,
            dropout=0.0,
        )
        self.x = torch.randn(2, 3, 16)

    def test_output_and_component_token_shapes(self):
        tokens, mask = self.model.extract_component_tokens(self.x)
        logits = self.model(self.x)

        self.assertEqual(tuple(tokens.shape), (2, 4, 3, 8))
        self.assertEqual(tuple(mask.shape), (2, 3))
        self.assertEqual(tuple(logits.shape), (2, 3))

    def test_masked_component_values_do_not_change_output(self):
        self.model.eval()
        mask = torch.tensor([[True, False, True], [True, True, False]])
        changed = self.x.clone()
        changed[0, 1] = 1_000_000
        changed[1, 2] = -1_000_000

        expected = self.model(self.x, mask)
        actual = self.model(changed, mask)

        torch.testing.assert_close(actual, expected)

    def test_backbone_stays_frozen_and_adapter_receives_gradients(self):
        self.model.train()
        self.model(self.x).sum().backward()

        self.assertFalse(self.base.training)
        self.assertTrue(all(not parameter.requires_grad for parameter in self.base.parameters()))
        self.assertTrue(all(parameter.grad is None for parameter in self.base.parameters()))
        self.assertTrue(any(
            parameter.grad is not None
            for name, parameter in self.model.named_parameters()
            if not name.startswith('base.')
        ))

    def test_without_component_embedding_is_component_permutation_invariant(self):
        model = Seis3CAdapter(
            FakeTokenWrapper(),
            num_classes=3,
            adapter_dim=8,
            num_heads=2,
            dropout=0.0,
            use_component_embedding=False,
        ).eval()

        expected = model(self.x)
        actual = model(self.x[:, [0, 2, 1], :])

        self.assertTrue(all(
            not parameter.requires_grad
            for parameter in model.component_embedding.parameters()
        ))
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)

    def test_without_mask_awareness_ignores_explicit_mask_for_zeroed_input(self):
        model = Seis3CAdapter(
            FakeTokenWrapper(),
            num_classes=3,
            adapter_dim=8,
            num_heads=2,
            dropout=0.0,
            use_mask_awareness=False,
        ).eval()
        zeroed = self.x.clone()
        zeroed[:, 1] = 0
        missing_n = torch.tensor([[True, False, True], [True, False, True]])

        expected = model(zeroed)
        actual = model(zeroed, missing_n)

        self.assertTrue(all(
            not parameter.requires_grad
            for parameter in model.mask_embedding.parameters()
        ))
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)

    def test_ablation_preserves_shared_parameter_initialization(self):
        torch.manual_seed(29)
        full = Seis3CAdapter(
            FakeTokenWrapper(),
            num_classes=3,
            adapter_dim=8,
            num_heads=2,
            dropout=0.0,
        )
        torch.manual_seed(29)
        ablated = Seis3CAdapter(
            FakeTokenWrapper(),
            num_classes=3,
            adapter_dim=8,
            num_heads=2,
            dropout=0.0,
            use_component_embedding=False,
            use_mask_awareness=False,
        )

        for name, parameter in full.named_parameters():
            if name in {'component_embedding.weight', 'mask_embedding.weight'}:
                continue
            torch.testing.assert_close(
                parameter,
                dict(ablated.named_parameters())[name],
            )

    def test_observation_mask_ablation_preserves_initialization_for_paper_seeds(self):
        for seed in (42, 123, 2024):
            with self.subTest(seed=seed):
                models = []
                rng_states = []
                for enabled in (True, False):
                    torch.manual_seed(seed)
                    models.append(Seis3CAdapter(
                        FakeTokenWrapper(), num_classes=2, adapter_dim=8,
                        num_heads=2, use_mask_awareness=enabled,
                    ))
                    rng_states.append(torch.get_rng_state())
                full, ablated = models
                for name, parameter in full.named_parameters():
                    torch.testing.assert_close(
                        parameter, dict(ablated.named_parameters())[name], rtol=0, atol=0,
                    )
                self.assertTrue(torch.equal(*rng_states))
                self.assertFalse(ablated.mask_embedding.weight.requires_grad)
                self.assertEqual(full.num_params(trainable_only=True)
                                 - ablated.num_params(trainable_only=True), 16)

    def test_rejects_all_missing_sample(self):
        mask = torch.tensor([[False, False, False], [True, True, True]])
        with self.assertRaisesRegex(ValueError, 'at least one observed'):
            self.model(self.x, mask)


if __name__ == '__main__':
    unittest.main()
