"""Wrapper for Chronos-2 (Amazon, 2026-01).

Successor to Chronos / Chronos-Bolt. Notable architectural change vs Chronos-Bolt:
moved AWAY from token-quantized categorical outputs to **21-quantile** outputs.
This is a per-quantile MSE objective — closer to TimesFM's family than to the
original Chronos's categorical AR.

Worth comparing against Chronos-Bolt-S to test whether the "categorical vs
quantile" axis flips robustness within the same vendor's lineage.

T5 architecture, d_model=768, 12 layers. ~119 M params.
"""
import torch

from .base import TSFMWrapper


class Chronos2Wrapper(TSFMWrapper):
    model_name = 'chronos2'

    def _load_pretrained(self,
                          repo_id: str = 'amazon/chronos-2',
                          dtype: str = 'bfloat16',
                          device_map: str = 'cuda',
                          **kwargs):
        from chronos import Chronos2Pipeline
        torch_dtype = getattr(torch, dtype, torch.bfloat16)
        self._pipeline = Chronos2Pipeline.from_pretrained(
            repo_id, device_map=device_map, dtype=torch_dtype,
        )
        return self._pipeline.model

    def _get_feature_dim(self) -> int:
        return int(self.backbone.config.d_model)

    def _preprocess(self, x: torch.Tensor) -> torch.Tensor:
        # Chronos-2 embed expects (n_series, n_variates, history_length)
        if x.dim() == 2:
            x = x.unsqueeze(1)
        return x

    def _encode(
        self,
        context: torch.Tensor,
        group_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, int]:
        """Return encoder states and the number of real context-patch tokens."""
        context = context.to(device=self.backbone.device, dtype=torch.float32)
        if group_ids is not None:
            group_ids = group_ids.to(device=self.backbone.device, dtype=torch.long)
        encoder_outputs, _loc_scale, _future_mask, n_context = self.backbone.encode(
            context=context,
            group_ids=group_ids,
        )
        hidden = encoder_outputs.last_hidden_state
        if hidden is None or hidden.dim() != 3:
            raise RuntimeError('Chronos-2 encoder did not return 3-D hidden states')
        return hidden.float(), int(n_context)

    def extract_tokens(self, x: torch.Tensor) -> torch.Tensor:
        """Return unpooled context-patch tokens for a univariate input."""
        if x.dim() == 3 and x.shape[1] == 1:
            context = x.squeeze(1)
        elif x.dim() == 2:
            context = x
        else:
            raise ValueError(
                'extract_tokens expects (B, T) or univariate (B, 1, T) input; '
                f'got {tuple(x.shape)}'
            )
        hidden, n_context = self._encode(context)
        return hidden[:, :n_context]

    def extract_multivariate_features(self, x: torch.Tensor) -> torch.Tensor:
        """Encode variates jointly through Chronos-2 group attention."""
        if x.dim() != 3 or x.shape[1] < 2:
            raise ValueError(f'expected multivariate (B, C>=2, T), got {tuple(x.shape)}')
        batch_size, n_variates, trace_length = x.shape
        context = x.reshape(batch_size * n_variates, trace_length)
        group_ids = torch.arange(batch_size, device=x.device).repeat_interleave(n_variates)
        hidden, _n_context = self._encode(context, group_ids=group_ids)
        hidden = hidden.reshape(batch_size, n_variates, hidden.shape[1], hidden.shape[2])
        return hidden.mean(dim=(1, 2))

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        # Keep the standard Chronos-2 pooled embedding, including its REG and
        # masked-output tokens. Seis3C uses extract_tokens() instead.
        if x.dim() == 3 and x.shape[1] > 1:
            return self.extract_multivariate_features(x)
        context = x.squeeze(1) if x.dim() == 3 else x
        hidden, _n_context = self._encode(context)
        return hidden.mean(dim=1)
