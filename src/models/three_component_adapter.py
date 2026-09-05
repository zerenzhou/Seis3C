"""Three-component (Z/N/E) input adapter for single-variate TSFMs.

Per `paper_seis_plan.md` §A0 "单变量适配 — 主方案":
    For TSFMs that only accept univariate input (B, 1, T), we encode each of
    the 3 components separately through the same frozen backbone, then
    concatenate the per-component features into a (B, 3·D) vector for the
    linear-probe classifier head.

This adapter wraps a frozen `TSFMWrapper` and exposes the same interface as
the wrapper itself (`_preprocess`, `extract_features`, `forward`,
`num_params`), so it plugs directly into the LP pipeline.

Native multi-component TSFMs (those that accept (B, C>1, T) directly) do not
need this adapter — they can be used as-is.
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from .base import TSFMWrapper


class ThreeComponentTSFMWrapper(nn.Module):
    """Wrap a single-variate TSFMWrapper to accept (B, 3, T) seismic input.

    Args:
        base_wrapper: a TSFMWrapper instance, ideally with freeze_backbone=True.
        num_classes:  classifier head size for the adapter (independent of the
                      wrapped TSFMWrapper's own head).
        pool_3d:      if base_wrapper.extract_features returns a 3-D tensor
                      (B, T_feat, D), how to pool over the time axis before
                      concatenating across components ('mean' default).
    """

    model_name = '3c_adapter'

    def __init__(
        self,
        base_wrapper: TSFMWrapper,
        num_classes: int,
        pool_3d: str = 'mean',
    ):
        super().__init__()
        if pool_3d not in ('mean', 'max'):
            raise ValueError(f"pool_3d must be 'mean' or 'max', got {pool_3d}")

        self.base = base_wrapper
        self.pool_3d = pool_3d
        self.num_classes = int(num_classes)
        for parameter in self.base.parameters():
            parameter.requires_grad = False
        self.base.eval()
        base_dim = int(base_wrapper.feature_dim)
        self.feature_dim = 3 * base_dim       # concatenated D-dim per component
        self.classifier = nn.Linear(self.feature_dim, self.num_classes)

        # Free the unused base classifier (we built our own over 3D features)
        self.base.classifier = nn.Identity()

    # ------------------------------------------------------------------ utils

    def _pool(self, feats: torch.Tensor) -> torch.Tensor:
        """Reduce (B, T_feat, D) → (B, D); pass through 2-D inputs unchanged."""
        if feats.dim() <= 2:
            return feats
        if self.pool_3d == 'mean':
            return feats.mean(dim=1)
        # 'max'
        return feats.max(dim=1).values

    # ------------------------------------------------------------------ TSFM API

    def _preprocess(self, x: torch.Tensor) -> torch.Tensor:
        """No-op at adapter level — per-component preprocessing happens
        inside `extract_features` (each channel is passed through the base
        wrapper's own `_preprocess`)."""
        return x

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """(B, 3, T) → (B, 3·D).

        Iterates Z/N/E, runs each through the base wrapper, and concatenates.
        """
        if x.dim() != 3 or x.shape[1] != 3:
            raise ValueError(
                f'ThreeComponentTSFMWrapper expects (B, 3, T) input, got {tuple(x.shape)}'
            )
        feats = []
        for c in range(3):
            x_c = x[:, c:c + 1, :]                          # (B, 1, T)
            x_c_pp = self.base._preprocess(x_c)
            feat_c = self.base.extract_features(x_c_pp)     # (B, D) or (B, T_feat, D)
            feats.append(self._pool(feat_c))
        return torch.cat(feats, dim=-1)                     # (B, 3D)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.extract_features(self._preprocess(x))
        return self.classifier(feats)

    def train(self, mode: bool = True):
        """Keep a frozen shared backbone in evaluation mode."""
        super().train(mode)
        self.base.eval()
        return self

    # ------------------------------------------------------------------ misc

    def num_params(self, trainable_only: bool = False) -> int:
        if trainable_only:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())


class ThreeComponentMLPWrapper(ThreeComponentTSFMWrapper):
    """Independent 3C encoding with a parameter-matched residual MLP head.

    This is the capacity control for Seis3C: Z/N/E are still encoded and
    pooled independently, so the head receives no temporal tokens, component
    mask, or explicit rotation structure.
    """

    model_name = '3c_concat_matched'

    def __init__(
        self,
        base_wrapper: TSFMWrapper,
        num_classes: int,
        *,
        target_trainable_params: int,
        dropout: float = 0.1,
        pool_3d: str = 'mean',
    ) -> None:
        super().__init__(base_wrapper, num_classes=num_classes, pool_3d=pool_3d)
        if int(target_trainable_params) <= 0:
            raise ValueError('target_trainable_params must be positive')
        if not 0 <= float(dropout) < 1:
            raise ValueError(f'dropout must be in [0, 1), got {dropout}')

        feature_dim = self.feature_dim
        # Two LayerNorms, the second projection bias, and the classifier are
        # width-independent. Each hidden unit contributes 2D + 1 parameters.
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
