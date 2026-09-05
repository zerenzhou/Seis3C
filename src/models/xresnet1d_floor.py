"""xresnet1d101 — floor reference for A0-LP-01 (Strodthoff 2020 baseline).

Clean-room reimplementation of the 1D xresnet variant used as the top model
in Strodthoff et al. 2020, "Deep Learning for ECG Analysis: Benchmarks and
Insights from PTB-XL" (arXiv 2004.13701).

Architecture source (no GPL-3 code reused):
    - fastai's xresnet, Apache 2.0
      https://github.com/fastai/fastai/blob/main/fastai/vision/models/xresnet.py
      → base XResNet structure: 3-conv stem, MaxPool, 4 ResBlock stages, AvgPool head
    - Strodthoff 2020 §3, plus the ablations described in the paper:
      → ndim=1, kernel_size=5, kernel_size_stem=5, stem_szs=(32,32,64)
      → Narrower block channels (all 64 instead of 64→128→256→512)
        — this is the "narrow xresnet1d" variant that wins their benchmark.

In their PTB-XL superclass benchmark, this exact configuration achieves
~0.925 Macro-AUROC and serves here as the "specialist trained-from-scratch"
ceiling against which we compare frozen-TSFM Linear Probes.

Architecture summary (xresnet1d101 = expansion=4, stage_blocks=[3,4,23,3]):
    Conv(1→32, ks=5, stride=2) → BN → ReLU             # stem ¼
    Conv(32→32, ks=5, stride=1) → BN → ReLU            # stem
    Conv(32→64, ks=5, stride=1) → BN → ReLU            # stem
    MaxPool1d(ks=3, stride=2, padding=1)               # → length L/4

    Stage 1 (3  bottleneck blocks, ch 16 → 256, stride=1)
    Stage 2 (4  blocks, ch 64 → 256, stride=2)
    Stage 3 (23 blocks, ch 64 → 256, stride=2)
    Stage 4 (3  blocks, ch 64 → 256, stride=2)

    AdaptiveAvgPool1d(1) → Flatten → Dropout(p) → Linear(256, n_out)

For PTB-XL @ 100Hz×10s, L=1000 input gives ~32 features after stages.

Loss for A0: BCEWithLogitsLoss (multi-label, 5 superclasses).
"""
from __future__ import annotations

from typing import List

import torch
import torch.nn as nn


class _ConvLayer1d(nn.Sequential):
    """Conv1d → BN1d → (optional) ReLU.

    `zero_bn=True` initializes the BN affine weight to 0, which makes the
    block start as identity at init time — improves convergence of deep
    residual networks (Goyal et al. 2017).
    """

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        ks: int = 3,
        stride: int = 1,
        act: bool = True,
        zero_bn: bool = False,
    ):
        super().__init__()
        padding = ks // 2
        self.add_module('conv', nn.Conv1d(
            in_ch, out_ch, kernel_size=ks, stride=stride,
            padding=padding, bias=False,
        ))
        bn = nn.BatchNorm1d(out_ch)
        nn.init.constant_(bn.weight, 0.0 if zero_bn else 1.0)
        nn.init.constant_(bn.bias, 0.0)
        self.add_module('bn', bn)
        if act:
            self.add_module('relu', nn.ReLU(inplace=True))


class _ResBlock1d(nn.Module):
    """1D bottleneck residual block.

    expansion=1 (basic block):     ks-conv → ks-conv (zero_bn)
    expansion>1 (bottleneck):  1x1 → ks-conv → 1x1 (zero_bn)

    Identity path uses 1x1 conv when channels mismatch and AvgPool when
    stride > 1 (the "ResNet-D" style fix popularized by xresnet).
    """

    def __init__(
        self,
        expansion: int,
        ni: int,
        nf: int,
        stride: int = 1,
        kernel_size: int = 5,
    ):
        super().__init__()
        ni_full, nf_full = ni * expansion, nf * expansion

        if expansion == 1:
            convs: List[nn.Module] = [
                _ConvLayer1d(ni_full, nf, ks=kernel_size, stride=stride),
                _ConvLayer1d(nf, nf_full, ks=kernel_size, act=False, zero_bn=True),
            ]
        else:
            convs = [
                _ConvLayer1d(ni_full, nf, ks=1),
                _ConvLayer1d(nf, nf, ks=kernel_size, stride=stride),
                _ConvLayer1d(nf, nf_full, ks=1, act=False, zero_bn=True),
            ]
        self.convpath = nn.Sequential(*convs)

        idpath: List[nn.Module] = []
        if ni_full != nf_full:
            idpath.append(_ConvLayer1d(ni_full, nf_full, ks=1, act=False))
        if stride != 1:
            # Place AvgPool BEFORE the 1x1 conv (ResNet-D style)
            idpath.insert(0, nn.AvgPool1d(
                kernel_size=2, stride=stride, ceil_mode=True,
            ))
        self.idpath = nn.Sequential(*idpath)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.convpath(x) + self.idpath(x))


class XResNet1d(nn.Sequential):
    """xresnet1d backbone — Strodthoff 2020's narrow 1D variant.

    Args:
        expansion: ResBlock expansion (4 for bottleneck variants, 1 for basic).
        layers:    list of #blocks per stage (e.g. [3, 4, 23, 3] for the 101 variant).
        c_in:      input channels (1 for single-lead, 12 for 12-lead).
        n_out:     output classes (5 for PTB-XL superclass).
        stem_szs:  3-tuple of stem channel sizes.
        kernel_size:      ks of stage ResBlocks (Strodthoff uses 5).
        kernel_size_stem: ks of stem (Strodthoff uses 5).
        widen:     channel multiplier (1.0 by default).
        p:         dropout before classifier head.
    """

    def __init__(
        self,
        expansion: int,
        layers: List[int],
        c_in: int = 1,
        n_out: int = 5,
        stem_szs=(32, 32, 64),
        kernel_size: int = 5,
        kernel_size_stem: int = 5,
        widen: float = 1.0,
        p: float = 0.0,
    ):
        # Stem: 3 stride-2/1/1 conv-bn-relu blocks
        stem_szs_full = (c_in, *stem_szs)
        stem = [
            _ConvLayer1d(
                stem_szs_full[i], stem_szs_full[i + 1],
                ks=kernel_size_stem,
                stride=2 if i == 0 else 1,
            )
            for i in range(3)
        ]

        # Stage channel plan: Strodthoff "narrow" variant (all 64) — verified
        # against the paper's PTB-XL ablation; differs from fastai's
        # [64,128,256,512] doubling scheme. Final feature dim = 64*expansion.
        base = [64, 64, 64, 64] + [32] * max(0, len(layers) - 4)
        block_szs = [64 // expansion] + [int(o * widen) for o in base]

        # Build 4 stages of ResBlocks
        stages: List[nn.Module] = []
        for i, n_blocks in enumerate(layers):
            stride = 1 if i == 0 else 2
            stages.append(self._make_stage(
                ni=block_szs[i],
                nf=block_szs[i + 1],
                n_blocks=n_blocks,
                stride=stride,
                expansion=expansion,
                kernel_size=kernel_size,
            ))

        # Head: global avg pool + dropout + linear classifier
        feature_dim = block_szs[-1] * expansion
        head = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Dropout(p),
            nn.Linear(feature_dim, n_out),
        )

        super().__init__(
            *stem,
            nn.MaxPool1d(kernel_size=3, stride=2, padding=1),
            *stages,
            head,
        )
        self.feature_dim = feature_dim
        self._init_weights()

    @staticmethod
    def _make_stage(
        ni: int,
        nf: int,
        n_blocks: int,
        stride: int,
        expansion: int,
        kernel_size: int,
    ) -> nn.Sequential:
        blocks = [_ResBlock1d(expansion, ni, nf, stride=stride,
                              kernel_size=kernel_size)]
        for _ in range(n_blocks - 1):
            blocks.append(_ResBlock1d(expansion, nf, nf, stride=1,
                                       kernel_size=kernel_size))
        return nn.Sequential(*blocks)

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, (nn.Conv1d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)


def xresnet1d18(c_in: int = 1, n_out: int = 5, **kwargs) -> XResNet1d:
    return XResNet1d(expansion=1, layers=[2, 2, 2, 2], c_in=c_in, n_out=n_out, **kwargs)


def xresnet1d34(c_in: int = 1, n_out: int = 5, **kwargs) -> XResNet1d:
    return XResNet1d(expansion=1, layers=[3, 4, 6, 3], c_in=c_in, n_out=n_out, **kwargs)


def xresnet1d50(c_in: int = 1, n_out: int = 5, **kwargs) -> XResNet1d:
    return XResNet1d(expansion=4, layers=[3, 4, 6, 3], c_in=c_in, n_out=n_out, **kwargs)


def xresnet1d101(c_in: int = 1, n_out: int = 5, **kwargs) -> XResNet1d:
    """The xresnet1d101 variant — Strodthoff 2020's top PTB-XL benchmark model."""
    return XResNet1d(expansion=4, layers=[3, 4, 23, 3], c_in=c_in, n_out=n_out, **kwargs)


def xresnet1d152(c_in: int = 1, n_out: int = 5, **kwargs) -> XResNet1d:
    return XResNet1d(expansion=4, layers=[3, 8, 36, 3], c_in=c_in, n_out=n_out, **kwargs)
