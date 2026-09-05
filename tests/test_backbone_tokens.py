from __future__ import annotations

import unittest
from types import SimpleNamespace

import torch
import torch.nn as nn

from src.models.chronos2_wrapper import Chronos2Wrapper
from src.models.mantis_v2_wrapper import MantisV2Wrapper
from src.models.seismic_baselines import (
    NativeMultivariateMLPWrapper,
    NativeMultivariateTSFMWrapper,
)
from src.models.three_component_adapter import ThreeComponentMLPWrapper


class FakeChronos2Backbone(nn.Module):
    def __init__(self, feature_dim: int = 5):
        super().__init__()
        self.feature_dim = feature_dim
        self.anchor = nn.Parameter(torch.zeros(1))
        self.last_group_ids = None

    @property
    def device(self):
        return self.anchor.device

    def encode(self, *, context, group_ids=None):
        self.last_group_ids = None if group_ids is None else group_ids.detach().clone()
        patches = context.reshape(context.shape[0], 4, -1).mean(dim=-1, keepdim=True)
        patches = patches.repeat(1, 1, self.feature_dim)
        special = torch.zeros(context.shape[0], 2, self.feature_dim, device=context.device)
        output = SimpleNamespace(last_hidden_state=torch.cat([patches, special], dim=1))
        return output, None, None, 4


class FakeTokenGenerator(nn.Module):
    def __init__(self, feature_dim: int):
        super().__init__()
        self.feature_dim = feature_dim

    def forward(self, x):
        patches = x.reshape(x.shape[0], 4, -1).mean(dim=-1, keepdim=True)
        return patches.repeat(1, 1, self.feature_dim)


class FakeTransformer(nn.Module):
    def forward(self, states, return_layer=-1):
        return states + 1


class FakeTransformerUnit(nn.Module):
    def __init__(self, feature_dim: int):
        super().__init__()
        self.cls_token = nn.Parameter(torch.zeros(feature_dim))
        self.transformer = FakeTransformer()


class FakeMantisBackbone(nn.Module):
    def __init__(self, feature_dim: int = 6):
        super().__init__()
        self.tokgen_unit = FakeTokenGenerator(feature_dim)
        self.transf_unit = FakeTransformerUnit(feature_dim)
        self.return_transf_layer = -1


def fake_chronos_wrapper() -> Chronos2Wrapper:
    wrapper = Chronos2Wrapper.__new__(Chronos2Wrapper)
    nn.Module.__init__(wrapper)
    wrapper.backbone = FakeChronos2Backbone()
    wrapper.feature_dim = wrapper.backbone.feature_dim
    wrapper.freeze_backbone = True
    wrapper.classifier = nn.Linear(wrapper.feature_dim, 2)
    return wrapper


class Chronos2TokenTests(unittest.TestCase):
    def test_extract_tokens_excludes_special_and_output_tokens(self):
        wrapper = fake_chronos_wrapper()
        tokens = wrapper.extract_tokens(torch.randn(2, 1, 16))

        self.assertEqual(tuple(tokens.shape), (2, 4, 5))

    def test_native_multivariate_uses_grouped_variates(self):
        wrapper = fake_chronos_wrapper()
        model = NativeMultivariateTSFMWrapper(wrapper, num_classes=2).eval()
        logits = model(torch.randn(2, 3, 16))

        self.assertEqual(tuple(logits.shape), (2, 2))
        torch.testing.assert_close(
            wrapper.backbone.last_group_ids,
            torch.tensor([0, 0, 0, 1, 1, 1]),
        )
        self.assertFalse(wrapper.training)

    def test_univariate_token_api_rejects_multivariate_input(self):
        wrapper = fake_chronos_wrapper()
        with self.assertRaisesRegex(ValueError, 'univariate'):
            wrapper.extract_tokens(torch.randn(2, 3, 16))

    def test_matched_native_mlp_tracks_seis3c_parameter_budget(self):
        wrapper = fake_chronos_wrapper()
        wrapper.feature_dim = 768
        wrapper.backbone.feature_dim = 768
        target = 989_699
        model = NativeMultivariateMLPWrapper(
            wrapper,
            num_classes=2,
            target_trainable_params=target,
        ).eval()

        logits = model(torch.randn(2, 3, 16))

        self.assertEqual(tuple(logits.shape), (2, 2))
        self.assertEqual(model.adapter_hidden_dim, 640)
        self.assertLess(abs(model.num_params(trainable_only=True) - target) / target, 0.001)
        self.assertFalse(any(parameter.requires_grad for parameter in model.base.parameters()))

    def test_matched_concat_mlp_tracks_seis3c_parameter_budget(self):
        wrapper = fake_chronos_wrapper()
        wrapper.feature_dim = 768
        wrapper.backbone.feature_dim = 768
        target = 989_699
        model = ThreeComponentMLPWrapper(
            wrapper,
            num_classes=2,
            target_trainable_params=target,
        ).eval()

        logits = model(torch.randn(2, 3, 16))

        self.assertEqual(tuple(logits.shape), (2, 2))
        self.assertEqual(model.adapter_hidden_dim, 211)
        self.assertLess(abs(model.num_params(trainable_only=True) - target) / target, 0.002)
        self.assertFalse(any(parameter.requires_grad for parameter in model.base.parameters()))
        model.train()
        self.assertFalse(model.base.training)


class MantisV2TokenTests(unittest.TestCase):
    def test_extract_tokens_returns_temporal_patches_without_cls(self):
        wrapper = MantisV2Wrapper.__new__(MantisV2Wrapper)
        nn.Module.__init__(wrapper)
        wrapper.backbone = FakeMantisBackbone()
        wrapper.feature_dim = 6

        tokens = wrapper.extract_tokens(torch.randn(2, 1, 16))

        self.assertEqual(tuple(tokens.shape), (2, 4, 6))


if __name__ == '__main__':
    unittest.main()
