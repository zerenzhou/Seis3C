"""Torch transforms for clean and cross-condition three-component views."""
from __future__ import annotations

from math import pi
from typing import Mapping, Optional, Sequence

import torch


COMPONENT_ORDER = ('Z', 'N', 'E')
MISSING_COMPONENT_PATTERNS: Mapping[str, tuple[bool, bool, bool]] = {
    'drop_n': (True, False, True),
    'drop_e': (True, True, False),
    'drop_z': (False, True, True),
    'z_only': (True, False, False),
}


def _validate_waveforms(x: torch.Tensor) -> None:
    if x.dim() != 3 or x.shape[1] != 3:
        raise ValueError(f'waveforms must have shape (B, 3, T), got {tuple(x.shape)}')
    if not x.is_floating_point():
        raise TypeError(f'waveforms must be floating point, got {x.dtype}')


def validate_component_mask(
    x: torch.Tensor,
    component_mask: Optional[torch.Tensor],
) -> torch.Tensor:
    """Return a boolean ``(B, 3)`` observation mask on the waveform device."""
    _validate_waveforms(x)
    if component_mask is None:
        mask = torch.ones((x.shape[0], 3), dtype=torch.bool, device=x.device)
    else:
        if component_mask.shape != (x.shape[0], 3):
            raise ValueError(
                f'component_mask must have shape {(x.shape[0], 3)}, '
                f'got {tuple(component_mask.shape)}'
            )
        mask = component_mask.to(device=x.device, dtype=torch.bool)
    if not mask.any(dim=1).all():
        raise ValueError('each sample must contain at least one observed component')
    return mask


def horizontal_rotate(
    x: torch.Tensor,
    angles_radians: torch.Tensor | float,
) -> torch.Tensor:
    """Rotate synchronized N/E components; leave Z unchanged."""
    _validate_waveforms(x)
    angles = torch.as_tensor(angles_radians, dtype=x.dtype, device=x.device)
    if angles.ndim == 0:
        angles = angles.expand(x.shape[0])
    if angles.shape != (x.shape[0],):
        raise ValueError(
            f'angles_radians must be scalar or shape {(x.shape[0],)}, '
            f'got {tuple(angles.shape)}'
        )

    cosine = torch.cos(angles).unsqueeze(-1)
    sine = torch.sin(angles).unsqueeze(-1)
    north = x[:, 1]
    east = x[:, 2]
    rotated = x.clone()
    rotated[:, 1] = cosine * north - sine * east
    rotated[:, 2] = sine * north + cosine * east
    return rotated


def shared_3c_rms_torch(
    x: torch.Tensor,
    component_mask: Optional[torch.Tensor] = None,
    *,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """De-mean available components and scale them with one record-level RMS."""
    mask = validate_component_mask(x, component_mask)
    mask_3d = mask.unsqueeze(-1)
    centered = x - x.mean(dim=-1, keepdim=True)
    centered = centered.masked_fill(~mask_3d, 0)
    denominator = mask.sum(dim=1).to(x.dtype) * x.shape[-1]
    mean_square = centered.square().sum(dim=(1, 2), keepdim=False) / denominator
    scale = torch.sqrt(mean_square + float(eps)).view(-1, 1, 1)
    return centered / scale, mask


def prepare_seismic_view(
    x: torch.Tensor,
    *,
    component_mask: Optional[torch.Tensor] = None,
    angles_radians: torch.Tensor | float | None = None,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply de-mean, optional horizontal rotation/mask, then shared RMS.

    This function encodes the fixed E1--E3 processing order. Rotation is
    applied after per-component de-meaning. Missing components are then zeroed,
    and the final scale is computed only from components visible to the model.
    """
    mask = validate_component_mask(x, component_mask)
    centered = x - x.mean(dim=-1, keepdim=True)
    if angles_radians is not None:
        centered = horizontal_rotate(centered, angles_radians)
    centered = centered.masked_fill(~mask.unsqueeze(-1), 0)

    denominator = mask.sum(dim=1).to(x.dtype) * x.shape[-1]
    mean_square = centered.square().sum(dim=(1, 2), keepdim=False) / denominator
    scale = torch.sqrt(mean_square + float(eps)).view(-1, 1, 1)
    return centered / scale, mask


def sample_rotation_angles(
    batch_size: int,
    *,
    generator: Optional[torch.Generator] = None,
    device: torch.device | str = 'cpu',
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Sample one horizontal angle per record from ``[0, 2*pi)``."""
    if int(batch_size) <= 0:
        raise ValueError(f'batch_size must be positive, got {batch_size}')
    angles = torch.rand(int(batch_size), generator=generator, dtype=dtype)
    return (angles * (2 * pi)).to(device=device)


def sample_missing_component_masks(
    batch_size: int,
    *,
    generator: Optional[torch.Generator] = None,
    patterns: Sequence[str] = tuple(MISSING_COMPONENT_PATTERNS),
    device: torch.device | str = 'cpu',
) -> tuple[torch.Tensor, torch.Tensor]:
    """Uniformly sample predefined missing-component patterns for a batch."""
    if int(batch_size) <= 0:
        raise ValueError(f'batch_size must be positive, got {batch_size}')
    patterns = tuple(patterns)
    if not patterns:
        raise ValueError('patterns must not be empty')
    unknown = [name for name in patterns if name not in MISSING_COMPONENT_PATTERNS]
    if unknown:
        raise KeyError(f'unknown missing-component patterns: {unknown}')

    choices = torch.randint(
        len(patterns),
        (int(batch_size),),
        generator=generator,
    )
    pattern_tensor = torch.tensor(
        [MISSING_COMPONENT_PATTERNS[name] for name in patterns],
        dtype=torch.bool,
    )
    return pattern_tensor[choices].to(device=device), choices.to(device=device)


def fixed_condition_mask(
    condition: str,
    batch_size: int,
    *,
    device: torch.device | str,
) -> torch.Tensor:
    """Build a repeated component mask for one named E2 condition."""
    if condition == 'clean':
        pattern = (True, True, True)
    elif condition in MISSING_COMPONENT_PATTERNS:
        pattern = MISSING_COMPONENT_PATTERNS[condition]
    else:
        raise KeyError(f'unknown component condition {condition!r}')
    return torch.tensor(pattern, dtype=torch.bool, device=device).expand(batch_size, -1)
