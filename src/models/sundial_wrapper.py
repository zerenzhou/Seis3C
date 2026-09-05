"""Wrapper for Sundial (THUML, ICML 2025 Oral, arXiv 2502.00816).

"Timer 3.0" — decoder-only Transformer pretrained on 1 trillion time-points,
with TimeFlow flow-matching loss instead of MSE. 128M params.

Same monkey-patch trick as Timer for DynamicCache API compat.
"""
import torch

from .base import TSFMWrapper

try:
    from transformers.cache_utils import DynamicCache
    if not hasattr(DynamicCache, 'get_usable_length'):
        DynamicCache.get_usable_length = lambda self, new_seq_length, layer_idx=0: self.get_seq_length(layer_idx)
except Exception:
    pass


SUNDIAL_PATCH_LEN = 16
SUNDIAL_DEFAULT_CTX = 960  # 60 patches


class SundialWrapper(TSFMWrapper):
    model_name = 'sundial'

    def _load_pretrained(self, repo_id: str = 'thuml/sundial-base-128m',
                          context_length: int = SUNDIAL_DEFAULT_CTX, **kwargs):
        from transformers import AutoModelForCausalLM
        self._context_length = context_length
        return AutoModelForCausalLM.from_pretrained(repo_id, trust_remote_code=True)

    def _get_feature_dim(self) -> int:
        return int(self.backbone.config.hidden_size)

    def _preprocess(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 3 and x.shape[1] == 1:
            x = x.squeeze(1)
        if x.shape[-1] != self._context_length:
            x = torch.nn.functional.interpolate(
                x.unsqueeze(1), size=self._context_length,
                mode='linear', align_corners=False,
            ).squeeze(1)
        return x

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.extract_tokens(x).mean(dim=1)

    def extract_tokens(self, x: torch.Tensor) -> torch.Tensor:
        """Return the final unpooled temporal tokens for Seis3C adapters."""
        out = self.backbone(x, output_hidden_states=True)
        h = out.hidden_states[-1]
        if h.dim() != 3:
            raise RuntimeError(
                f'Sundial hidden state must have shape (batch, tokens, dim), got {tuple(h.shape)}'
            )
        return h.float()
