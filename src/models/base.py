"""Unified interface every TS-FM wrapper must implement."""
from abc import ABC, abstractmethod
from typing import List, Optional

import torch
import torch.nn as nn


# Per-model default LoRA target modules. Different TS-FMs use different submodule
# names; a single generic list (q_proj, k_proj, v_proj) does NOT work for all of them.
# When adding a new model with LoRA, inspect its named_modules() and add an entry here,
# or rely on find_lora_targets() to auto-discover Linear layers.
DEFAULT_LORA_TARGETS = {
    'mantis': ['to_qkv', 'to_out.0'],   # Mantis V1 (lucidrains ViT): combined Q/K/V + output proj
    'mantis_v2': ['wQKV', 'wO'],        # Mantis V2: combined Q/K/V + output proj (different naming)
    'moment': ['q', 'k', 'v', 'o'],
    'chronos': ['q', 'k', 'v', 'o'],
    'timesfm': ['q_proj', 'k_proj', 'v_proj', 'o_proj'],
    'lag_llama': ['q_proj', 'k_proj', 'v_proj', 'c_proj'],   # CausalSelfAttention
    'timer': ['Wq', 'Wk', 'Wv'],
    'sundial': ['q_proj', 'k_proj', 'v_proj', 'o_proj'],
    'timer_s1': ['q_proj', 'k_proj', 'v_proj', 'o_proj'],
    'chronos2': ['q', 'k', 'v', 'o'],
    'tirex': [],                       # xLSTM (sLSTM blocks), no attention → LoRA N/A
    # Domain-specific foundation models can be appended here when ported.
}


class TSFMWrapper(nn.Module, ABC):
    """Common wrapper interface.

    Subclasses implement four methods:
        _load_pretrained  : load backbone weights, return nn.Module
        _get_feature_dim  : return int, the feature dim out of extract_features
        _preprocess       : per-model input shaping / resizing
        extract_features  : run frozen-or-tuned backbone, return features

    Plus the per-class attribute `model_name` (str) which is used as the
    DEFAULT_LORA_TARGETS key.
    """

    model_name: str = 'base'

    def __init__(
        self,
        num_classes: int,
        freeze_backbone: bool = False,
        n_channels: int = 1,
        **kwargs,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.freeze_backbone = freeze_backbone
        self.n_channels = n_channels
        self.backbone = self._load_pretrained(**kwargs)
        self.feature_dim = self._get_feature_dim()
        self.classifier = nn.Linear(self.feature_dim, num_classes)
        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False

    @abstractmethod
    def _load_pretrained(self, **kwargs) -> nn.Module:
        ...

    @abstractmethod
    def _get_feature_dim(self) -> int:
        ...

    @abstractmethod
    def _preprocess(self, x: torch.Tensor) -> torch.Tensor:
        ...

    @abstractmethod
    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        ...

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self._preprocess(x)
        feats = self.extract_features(x)
        if feats.dim() > 2:
            feats = feats.mean(dim=1)
        return self.classifier(feats)

    def apply_lora(
        self,
        lora_r: int = 16,
        lora_alpha: int = 32,
        dropout: float = 0.1,
        target_modules: Optional[List[str]] = None,
        bias: str = 'none',
    ):
        from peft import LoraConfig, get_peft_model
        if target_modules is None:
            target_modules = DEFAULT_LORA_TARGETS.get(self.model_name)
            if target_modules is None:
                target_modules = find_lora_targets(self.backbone)
                print(f'[lora] auto-discovered targets for {self.model_name}: {target_modules}')
        cfg = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=dropout,
            target_modules=target_modules,
            bias=bias,
        )
        self.backbone = get_peft_model(self.backbone, cfg)
        return self

    def num_params(self, trainable_only: bool = False) -> int:
        if trainable_only:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())


def find_lora_targets(module: nn.Module) -> List[str]:
    """Discover unique Linear-layer leaf names — fallback when DEFAULT_LORA_TARGETS misses."""
    names = set()
    for name, mod in module.named_modules():
        if isinstance(mod, nn.Linear):
            names.add(name.split('.')[-1])
    return sorted(names)
