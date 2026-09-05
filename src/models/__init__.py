"""Core Seis3C models and supported time-series foundation backbones."""

from .base import DEFAULT_LORA_TARGETS, TSFMWrapper, find_lora_targets
from .chronos2_wrapper import Chronos2Wrapper
from .mantis_v2_wrapper import MantisV2Wrapper
from .seis3c_adapter import Seis3CAdapter
from .seismic_baselines import (
    NativeMultivariateMLPWrapper,
    NativeMultivariateTSFMWrapper,
    ZHNormTSFMWrapper,
    ZOnlyTSFMWrapper,
)
from .sundial_wrapper import SundialWrapper
from .three_component_adapter import (
    ThreeComponentMLPWrapper,
    ThreeComponentTSFMWrapper,
)
from .xresnet1d_floor import xresnet1d101

__all__ = [
    "DEFAULT_LORA_TARGETS",
    "TSFMWrapper",
    "find_lora_targets",
    "Chronos2Wrapper",
    "MantisV2Wrapper",
    "Seis3CAdapter",
    "NativeMultivariateMLPWrapper",
    "NativeMultivariateTSFMWrapper",
    "ZHNormTSFMWrapper",
    "ZOnlyTSFMWrapper",
    "SundialWrapper",
    "ThreeComponentMLPWrapper",
    "ThreeComponentTSFMWrapper",
    "xresnet1d101",
]
