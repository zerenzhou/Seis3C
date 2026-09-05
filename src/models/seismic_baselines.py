"""Frozen-backbone input baselines for synchronized Z/N/E waveforms."""
from __future__ import annotations

import torch
import torch.nn as nn


class _FrozenSeismicBaseline(nn.Module):
    def __init__(self, base_wrapper: nn.Module, num_classes: int, feature_multiplier: int):
        super().__init__()
        self.base = base_wrapper
        self.num_classes = int(num_classes)
        for parameter in self.base.parameters():
            parameter.requires_grad = False
        self.base.eval()
        self.base.classifier = nn.Identity()

        self.feature_dim = int(base_wrapper.feature_dim) * int(feature_multiplier)
        self.classifier = nn.Linear(self.feature_dim, self.num_classes)

    @staticmethod
    def _validate(x: torch.Tensor) -> None:
        if x.dim() != 3 or x.shape[1] != 3:
            raise ValueError(f'expected (B, 3, T) Z/N/E input, got {tuple(x.shape)}')

    def _encode(self, x: torch.Tensor) -> torch.Tensor:
        preprocessed = self.base._preprocess(x)
        with torch.no_grad():
            features = self.base.extract_features(preprocessed)
        if features.dim() == 3:
            features = features.mean(dim=1)
        if features.dim() != 2:
            raise RuntimeError(f'base features must be 2-D or 3-D, got {tuple(features.shape)}')
        return features.float()

    def train(self, mode: bool = True):
        super().train(mode)
        self.base.eval()
        return self

    def num_params(self, trainable_only: bool = False) -> int:
        if trainable_only:
            return sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)
        return sum(parameter.numel() for parameter in self.parameters())


class ZOnlyTSFMWrapper(_FrozenSeismicBaseline):
    """Use only the vertical component as a frozen-TSFM reference."""

    model_name = 'z_only'

    def __init__(self, base_wrapper: nn.Module, num_classes: int):
        super().__init__(base_wrapper, num_classes, feature_multiplier=1)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        self._validate(x)
        return self._encode(x[:, 0:1])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.extract_features(x))


class ZHNormTSFMWrapper(_FrozenSeismicBaseline):
    """Encode Z and rotation-invariant horizontal magnitude independently."""

    model_name = 'zh_norm'

    def __init__(self, base_wrapper: nn.Module, num_classes: int, eps: float = 1e-8):
        super().__init__(base_wrapper, num_classes, feature_multiplier=2)
        if float(eps) <= 0:
            raise ValueError(f'eps must be positive, got {eps}')
        self.eps = float(eps)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        self._validate(x)
        horizontal_norm = torch.sqrt(
            x[:, 1].square() + x[:, 2].square() + self.eps
        ).unsqueeze(1)
        vertical_features = self._encode(x[:, 0:1])
        horizontal_features = self._encode(horizontal_norm)
        return torch.cat([vertical_features, horizontal_features], dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.extract_features(x))


class NativeMultivariateTSFMWrapper(_FrozenSeismicBaseline):
    """Use a backbone's native multivariate encoder without per-channel pooling."""

    model_name = 'native_multivariate'

    def __init__(self, base_wrapper: nn.Module, num_classes: int):
        if not hasattr(base_wrapper, 'extract_multivariate_features'):
            raise TypeError('base_wrapper must expose extract_multivariate_features(x)')
        super().__init__(base_wrapper, num_classes, feature_multiplier=1)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        self._validate(x)
        preprocessed = self.base._preprocess(x)
        with torch.no_grad():
            features = self.base.extract_multivariate_features(preprocessed)
        if features.dim() != 2:
            raise RuntimeError(
                'native multivariate features must be 2-D, '
                f'got {tuple(features.shape)}'
            )
        return features.float()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.extract_features(x))


class NativeMultivariateMLPWrapper(NativeMultivariateTSFMWrapper):
    """Native multivariate encoding with a parameter-matched residual MLP head.

    This controls for trainable capacity when comparing a native multivariate
    backbone with Seis3C. It deliberately adds no component identity, explicit
    observation mask, or rotation-specific structure.
    """

    model_name = 'native_multivariate_matched'

    def __init__(
        self,
        base_wrapper: nn.Module,
        num_classes: int,
        *,
        target_trainable_params: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__(base_wrapper, num_classes)
        if int(target_trainable_params) <= 0:
            raise ValueError('target_trainable_params must be positive')
        if not 0 <= float(dropout) < 1:
            raise ValueError(f'dropout must be in [0, 1), got {dropout}')

        feature_dim = self.feature_dim
        # Two LayerNorms, the second projection bias, and the classifier do not
        # depend on the MLP width. Each hidden unit contributes 2D + 1 weights.
        fixed_params = (
            4 * feature_dim
            + feature_dim
            + feature_dim * self.num_classes
            + self.num_classes
        )
        params_per_hidden_unit = 2 * feature_dim + 1
        hidden_dim = round(
            (int(target_trainable_params) - fixed_params) / params_per_hidden_unit
        )
        if hidden_dim <= 0:
            raise ValueError(
                'target_trainable_params is too small for the matched MLP head: '
                f'{target_trainable_params}'
            )

        self.target_trainable_params = int(target_trainable_params)
        self.adapter_hidden_dim = int(hidden_dim)
        self.input_norm = nn.LayerNorm(feature_dim)
        self.adapter = nn.Sequential(
            nn.Linear(feature_dim, self.adapter_hidden_dim),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(self.adapter_hidden_dim, feature_dim),
            nn.Dropout(float(dropout)),
        )
        self.output_norm = nn.LayerNorm(feature_dim)
        self.classifier = nn.Linear(feature_dim, self.num_classes)

    def extract_adapted_features(self, x: torch.Tensor) -> torch.Tensor:
        features = self.extract_features(x)
        return self.output_norm(features + self.adapter(self.input_norm(features)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.extract_adapted_features(x))
