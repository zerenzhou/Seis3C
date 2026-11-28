"""Mask-aware, time-aligned fusion for three-component seismic signals."""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn


class Seis3CAdapter(nn.Module):
    """Fuse synchronized Z/N/E tokens from one shared frozen TSFM backbone.

    The wrapped backbone must provide ``_preprocess`` and ``extract_tokens``.
    Its token output must have shape ``(batch, token_length, feature_dim)``.
    Missing components are zeroed before encoding and excluded from component
    attention and gated pooling using an explicit observation mask.
    """

    model_name = 'seis3c_adapter'
    supports_component_mask = True

    def __init__(
        self,
        base_wrapper: nn.Module,
        num_classes: int,
        *,
        adapter_dim: int = 256,
        num_heads: int = 4,
        dropout: float = 0.1,
        use_component_embedding: bool = True,
        use_mask_awareness: bool = True,
    ) -> None:
        super().__init__()
        if not hasattr(base_wrapper, 'extract_tokens'):
            raise TypeError('base_wrapper must expose extract_tokens(x)')
        if not hasattr(base_wrapper, '_preprocess'):
            raise TypeError('base_wrapper must expose _preprocess(x)')
        if not hasattr(base_wrapper, 'feature_dim'):
            raise TypeError('base_wrapper must expose feature_dim')
        if int(num_classes) <= 0:
            raise ValueError(f'num_classes must be positive, got {num_classes}')
        if int(adapter_dim) <= 0:
            raise ValueError(f'adapter_dim must be positive, got {adapter_dim}')
        if int(num_heads) <= 0 or int(adapter_dim) % int(num_heads):
            raise ValueError('num_heads must be positive and divide adapter_dim')
        if not 0 <= float(dropout) < 1:
            raise ValueError(f'dropout must be in [0, 1), got {dropout}')

        self.base = base_wrapper
        self.num_classes = int(num_classes)
        self.feature_dim = int(adapter_dim)
        self.use_component_embedding = bool(use_component_embedding)
        self.use_mask_awareness = bool(use_mask_awareness)

        for parameter in self.base.parameters():
            parameter.requires_grad = False
        self.base.eval()

        base_dim = int(base_wrapper.feature_dim)
        self.feature_projection = nn.Linear(base_dim, self.feature_dim)
        # Always construct both embeddings so ablations preserve the full
        # model's random initialization sequence for all shared layers.
        self.component_embedding = nn.Embedding(3, self.feature_dim)
        self.mask_embedding = nn.Embedding(2, self.feature_dim)
        if not self.use_component_embedding:
            self.component_embedding.requires_grad_(False)
        if not self.use_mask_awareness:
            self.mask_embedding.requires_grad_(False)

        self.attention_norm = nn.LayerNorm(self.feature_dim)
        self.component_attention = nn.MultiheadAttention(
            self.feature_dim,
            int(num_heads),
            dropout=float(dropout),
            batch_first=True,
        )
        self.attention_dropout = nn.Dropout(float(dropout))
        self.feed_forward_norm = nn.LayerNorm(self.feature_dim)
        self.feed_forward = nn.Sequential(
            nn.Linear(self.feature_dim, 4 * self.feature_dim),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(4 * self.feature_dim, self.feature_dim),
        )
        self.pool_gate = nn.Sequential(
            nn.LayerNorm(self.feature_dim),
            nn.Linear(self.feature_dim, 1),
        )
        self.output_norm = nn.LayerNorm(self.feature_dim)
        self.classifier = nn.Linear(self.feature_dim, self.num_classes)

    def train(self, mode: bool = True):
        """Train the adapter while keeping the frozen backbone deterministic."""
        super().train(mode)
        self.base.eval()
        return self

    @staticmethod
    def _component_mask(
        x: torch.Tensor,
        component_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        batch_size = x.shape[0]
        if component_mask is None:
            mask = torch.ones((batch_size, 3), dtype=torch.bool, device=x.device)
        else:
            if component_mask.shape != (batch_size, 3):
                raise ValueError(
                    f'component_mask must have shape {(batch_size, 3)}, '
                    f'got {tuple(component_mask.shape)}'
                )
            mask = component_mask.to(device=x.device, dtype=torch.bool)
        if not mask.any(dim=1).all():
            raise ValueError('each sample must contain at least one observed component')
        return mask

    def extract_component_tokens(
        self,
        x: torch.Tensor,
        component_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode Z/N/E and return aligned tokens shaped ``(B, L, 3, D_a)``."""
        if x.dim() != 3 or x.shape[1] != 3:
            raise ValueError(f'Seis3CAdapter expects (B, 3, T), got {tuple(x.shape)}')
        mask = self._component_mask(x, component_mask)
        batch_size, _, trace_length = x.shape

        masked_x = x.masked_fill(~mask.unsqueeze(-1), 0)
        component_batch = masked_x.reshape(batch_size * 3, 1, trace_length)
        with torch.no_grad():
            preprocessed = self.base._preprocess(component_batch)
            tokens = self.base.extract_tokens(preprocessed)
        if tokens.dim() != 3 or tokens.shape[0] != batch_size * 3:
            raise RuntimeError(
                'extract_tokens must return (B*3, token_length, feature_dim); '
                f'got {tuple(tokens.shape)}'
            )
        if tokens.shape[-1] != self.feature_projection.in_features:
            raise RuntimeError(
                f'extract_tokens returned feature dim {tokens.shape[-1]}, expected '
                f'{self.feature_projection.in_features}'
            )

        token_length = tokens.shape[1]
        tokens = tokens.reshape(batch_size, 3, token_length, -1).permute(0, 2, 1, 3)
        tokens = self.feature_projection(tokens)

        if self.use_component_embedding:
            component_ids = torch.arange(3, device=x.device)
            component_bias = self.component_embedding(component_ids).view(1, 1, 3, -1)
            tokens = tokens + component_bias
        if self.use_mask_awareness:
            tokens = tokens + self.mask_embedding(mask.long()).unsqueeze(1)
        return tokens, mask

    def extract_features(
        self,
        x: torch.Tensor,
        component_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Return one fused ``(B, adapter_dim)`` representation per record."""
        tokens, mask = self.extract_component_tokens(x, component_mask)
        batch_size, token_length, _, adapter_dim = tokens.shape
        states = tokens.reshape(batch_size * token_length, 3, adapter_dim)
        missing = (~mask).unsqueeze(1).expand(-1, token_length, -1)
        missing = missing.reshape(batch_size * token_length, 3)

        normalized = self.attention_norm(states)
        attended, _ = self.component_attention(
            normalized,
            normalized,
            normalized,
            key_padding_mask=missing if self.use_mask_awareness else None,
            need_weights=False,
        )
        states = states + self.attention_dropout(attended)
        states = states + self.feed_forward(self.feed_forward_norm(states))

        gates = self.pool_gate(states).squeeze(-1)
        if self.use_mask_awareness:
            gates = gates.masked_fill(missing, torch.finfo(gates.dtype).min)
        weights = torch.softmax(gates, dim=-1)
        temporal_tokens = (states * weights.unsqueeze(-1)).sum(dim=1)
        temporal_tokens = temporal_tokens.reshape(batch_size, token_length, adapter_dim)
        return self.output_norm(temporal_tokens.mean(dim=1))

    def forward(
        self,
        x: torch.Tensor,
        component_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self.classifier(self.extract_features(x, component_mask))

    def num_params(self, trainable_only: bool = False) -> int:
        if trainable_only:
            return sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)
        return sum(parameter.numel() for parameter in self.parameters())


class TokenConcatAdapter(nn.Module):
    """Token-level concatenation control for Seis3C (no cross-component structure).

    Uses exactly the Seis3C readout: each of Z/N/E is passed through the same
    frozen backbone ``_preprocess`` + ``extract_tokens`` and the same shared
    linear projection to ``adapter_dim``. The three projected tokens at each
    time position are then concatenated, passed through a residual MLP,
    mean-pooled over time, and classified. There is no component attention,
    component-identity embedding, observation-mask embedding, or gated
    component pooling. Missing components arrive zero-filled, as for the
    global concatenation baselines. The MLP width is solved so the trainable
    parameter count matches ``target_trainable_params``.
    """

    model_name = 'token_concat_matched'
    supports_component_mask = False

    def __init__(
        self,
        base_wrapper: nn.Module,
        num_classes: int,
        *,
        target_trainable_params: int,
        adapter_dim: int = 256,
        dropout: float = 0.1,
        components: tuple[int, ...] = (0, 1, 2),
    ) -> None:
        super().__init__()
        components = tuple(int(c) for c in components)
        if not components or any(c not in (0, 1, 2) for c in components) or len(set(components)) != len(components):
            raise ValueError(f'components must be distinct indices in (0, 1, 2), got {components}')
        self.components = components
        for name in ('extract_tokens', '_preprocess', 'feature_dim'):
            if not hasattr(base_wrapper, name):
                raise TypeError(f'base_wrapper must expose {name}')
        if int(num_classes) <= 0:
            raise ValueError(f'num_classes must be positive, got {num_classes}')
        if int(adapter_dim) <= 0:
            raise ValueError(f'adapter_dim must be positive, got {adapter_dim}')
        if not 0 <= float(dropout) < 1:
            raise ValueError(f'dropout must be in [0, 1), got {dropout}')

        self.base = base_wrapper
        self.num_classes = int(num_classes)
        self.adapter_dim = int(adapter_dim)
        for parameter in self.base.parameters():
            parameter.requires_grad = False
        self.base.eval()

        base_dim = int(base_wrapper.feature_dim)
        concat_dim = len(self.components) * self.adapter_dim
        self.feature_dim = concat_dim
        # Width-independent parameters: shared projection, input/output
        # LayerNorms, second-linear bias, and the classifier.
        fixed_params = (
            base_dim * self.adapter_dim + self.adapter_dim
            + 2 * concat_dim
            + concat_dim
            + 2 * concat_dim
            + concat_dim * self.num_classes + self.num_classes
        )
        params_per_hidden_unit = 2 * concat_dim + 1
        hidden_dim = round(
            (int(target_trainable_params) - fixed_params) / params_per_hidden_unit
        )
        if hidden_dim <= 0:
            raise ValueError(
                'target_trainable_params is too small for the token-concat head: '
                f'{target_trainable_params}'
            )
        self.target_trainable_params = int(target_trainable_params)
        self.adapter_hidden_dim = int(hidden_dim)

        self.feature_projection = nn.Linear(base_dim, self.adapter_dim)
        self.input_norm = nn.LayerNorm(concat_dim)
        self.adapter = nn.Sequential(
            nn.Linear(concat_dim, self.adapter_hidden_dim),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(self.adapter_hidden_dim, concat_dim),
            nn.Dropout(float(dropout)),
        )
        self.output_norm = nn.LayerNorm(concat_dim)
        self.classifier = nn.Linear(concat_dim, self.num_classes)

    def train(self, mode: bool = True):
        super().train(mode)
        self.base.eval()
        return self

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 3 or x.shape[1] != 3:
            raise ValueError(f'TokenConcatAdapter expects (B, 3, T), got {tuple(x.shape)}')
        batch_size, _, trace_length = x.shape
        n_comp = len(self.components)
        selected = x[:, list(self.components), :]
        component_batch = selected.reshape(batch_size * n_comp, 1, trace_length)
        with torch.no_grad():
            tokens = self.base.extract_tokens(self.base._preprocess(component_batch))
        if tokens.dim() != 3 or tokens.shape[0] != batch_size * n_comp:
            raise RuntimeError(
                f'extract_tokens must return (B*{n_comp}, token_length, feature_dim); '
                f'got {tuple(tokens.shape)}'
            )
        token_length = tokens.shape[1]
        tokens = tokens.reshape(batch_size, n_comp, token_length, -1).permute(0, 2, 1, 3)
        tokens = self.feature_projection(tokens)
        tokens = tokens.reshape(batch_size, token_length, n_comp * self.adapter_dim)
        tokens = tokens + self.adapter(self.input_norm(tokens))
        return self.output_norm(tokens.mean(dim=1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.extract_features(x))

    def num_params(self, trainable_only: bool = False) -> int:
        if trainable_only:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())
