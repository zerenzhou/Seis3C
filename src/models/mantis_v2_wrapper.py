"""Wrapper for Mantis V2 (Huawei Noah, 2025-11).

Successor to Mantis-8M; smaller (4.2 M params) but a later iteration of the
classification-pretrained TS-FM. Same input shape (B, 1, 512) and feature dim 256.

Note: the `MantisV2.from_pretrained` method in mantis-tsfm 0.2.0 is implemented
as an instance method but called like a classmethod, which crashes. Workaround:
instantiate first, then call `from_pretrained` on the instance.
"""
import torch
import torch.nn.functional as F

from .base import TSFMWrapper


MANTIS_FIXED_LEN = 512


class MantisV2Wrapper(TSFMWrapper):
    model_name = 'mantis_v2'

    def _load_pretrained(
        self,
        repo_id: str = 'paris-noah/MantisV2',
        device: str = 'cuda',
        **kwargs,
    ):
        from mantis.architecture import MantisV2
        stub = MantisV2(device=device)
        model = stub.from_pretrained(repo_id)
        return model

    def _get_feature_dim(self) -> int:
        return int(self.backbone.hidden_dim)

    def _preprocess(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            x = x.unsqueeze(1)
        if x.shape[-1] != MANTIS_FIXED_LEN:
            x = F.interpolate(x, size=MANTIS_FIXED_LEN, mode='linear', align_corners=False)
        return x

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def extract_tokens(self, x: torch.Tensor) -> torch.Tensor:
        """Return final temporal patch tokens before Mantis-v2 pooling."""
        if x.dim() != 3 or x.shape[1] != 1:
            raise ValueError(f'Mantis-v2 expects univariate (B, 1, T), got {tuple(x.shape)}')
        patch_tokens = self.backbone.tokgen_unit(x)
        batch_size = patch_tokens.shape[0]
        cls_tokens = self.backbone.transf_unit.cls_token.view(1, 1, -1).expand(
            batch_size, 1, -1
        )
        states = torch.cat([patch_tokens, cls_tokens], dim=1).unsqueeze(1)
        states = self.backbone.transf_unit.transformer(
            states,
            return_layer=self.backbone.return_transf_layer,
        )[:, 0]
        # The final position is the global CLS token; Seis3C consumes only the
        # 32 time-aligned patch tokens.
        return states[:, :-1].float()
