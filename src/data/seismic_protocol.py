"""Shared data-protocol utilities for three-component seismic experiments."""
from __future__ import annotations

from hashlib import blake2b
from typing import Iterable, Sequence, Tuple

import numpy as np


PAPER_SPLIT_SEEDS = (42, 123, 2024)
VALID_CROP_MODES = ('p_arrival', 'center', 'random_onset')
VALID_NORMALIZATIONS = ('zscore', 'shared_rms', None)
DEFAULT_ONSET_FRACTION_RANGE = (0.05, 0.10)


def _validate_ratios(ratios: Sequence[float]) -> Tuple[float, float, float]:
    if len(ratios) != 3:
        raise ValueError(f'split ratios must contain train/val/test, got {ratios}')
    values = tuple(float(value) for value in ratios)
    if any(value < 0 for value in values) or not np.isclose(sum(values), 1.0):
        raise ValueError(f'split ratios must be nonnegative and sum to 1, got {ratios}')
    return values


def deterministic_rng(seed: int, *parts: object) -> np.random.Generator:
    """Create a process-independent RNG for one sample and epoch."""
    payload = '\x1f'.join([str(int(seed)), *(str(part) for part in parts)])
    digest = blake2b(payload.encode('utf-8'), digest_size=8).digest()
    return np.random.default_rng(int.from_bytes(digest, byteorder='little'))


def assign_group_splits(
    metadata,
    group_col: str,
    ratios: Sequence[float] = (0.7, 0.15, 0.15),
    seed: int = 42,
):
    """Assign complete groups to deterministic train/val/test partitions."""
    ratios = _validate_ratios(ratios)
    if group_col not in metadata.columns:
        raise KeyError(f'metadata has no group column {group_col!r}')

    groups = metadata[group_col]
    if groups.isna().any():
        raise ValueError(f'group column {group_col!r} contains missing values')

    normalized = groups.astype(str)
    unique_groups = np.asarray(sorted(normalized.unique()), dtype=object)
    rng = np.random.default_rng(int(seed))
    rng.shuffle(unique_groups)

    n_groups = len(unique_groups)
    n_train = int(n_groups * ratios[0])
    n_val = int(n_groups * ratios[1])
    mapping = {
        **{group: 'train' for group in unique_groups[:n_train]},
        **{group: 'val' for group in unique_groups[n_train:n_train + n_val]},
        **{group: 'test' for group in unique_groups[n_train + n_val:]},
    }
    return normalized.map(mapping).rename('protocol_split')


def station_time_group_keys(
    metadata,
    *,
    time_col: str = 'trace_start_time',
    station_cols: Iterable[str] = ('station_network_code', 'station_code'),
    time_block: str = '1D',
):
    """Build station/time-block keys so adjacent noise windows stay together."""
    import pandas as pd

    station_cols = tuple(station_cols)
    missing = [column for column in (*station_cols, time_col) if column not in metadata]
    if missing:
        raise KeyError(f'metadata is missing station/time columns: {missing}')

    station = metadata.loc[:, station_cols].fillna('unknown').astype(str).agg('.'.join, axis=1)
    timestamps = pd.to_datetime(metadata[time_col], utc=True, errors='coerce')
    if timestamps.isna().any():
        raise ValueError(f'{time_col!r} contains unparseable timestamps')
    blocks = timestamps.dt.floor(time_block).dt.strftime('%Y-%m-%dT%H:%M:%SZ')
    return ('noise:' + station + '|' + blocks).rename('group_key')


def audit_group_overlap(
    metadata,
    *,
    group_col: str,
    split_col: str,
    max_examples: int = 20,
) -> dict:
    """Summarize whether any group appears in more than one split."""
    required = {group_col, split_col}
    missing = required.difference(metadata.columns)
    if missing:
        raise KeyError(f'metadata is missing audit columns: {sorted(missing)}')

    pairs = metadata.loc[:, [group_col, split_col]].dropna().astype(str).drop_duplicates()
    split_counts = pairs.groupby(group_col)[split_col].nunique()
    overlapping = split_counts[split_counts > 1]
    return {
        'n_rows': int(len(metadata)),
        'n_groups': int(split_counts.size),
        'n_overlapping_groups': int(overlapping.size),
        'max_splits_per_group': int(split_counts.max()) if len(split_counts) else 0,
        'overlapping_groups': overlapping.index.tolist()[:max_examples],
        'overlapping_groups_truncated': bool(overlapping.size > max_examples),
    }


def supports_full_onset_range(
    arrival_samples,
    *,
    trace_samples: int,
    window_samples: int,
    onset_fraction_range: Tuple[float, float] = DEFAULT_ONSET_FRACTION_RANGE,
):
    """Return a boolean mask for records that support every allowed P offset."""
    onset_min, onset_max = (float(value) for value in onset_fraction_range)
    if not 0 <= onset_min < onset_max <= 1:
        raise ValueError(
            f'onset_fraction_range must satisfy 0 <= min < max <= 1, got '
            f'{onset_fraction_range}'
        )
    arrivals = np.asarray(arrival_samples, dtype=np.float64)
    min_offset = int(np.ceil(onset_min * int(window_samples)))
    max_offset = int(np.floor(onset_max * int(window_samples)))
    max_start = int(trace_samples) - int(window_samples)
    return (
        np.isfinite(arrivals)
        & (arrivals - max_offset >= 0)
        & (arrivals - min_offset <= max_start)
    )


def _finite_sample(value: object) -> float | None:
    try:
        sample = float(value)
    except (TypeError, ValueError):
        return None
    return sample if np.isfinite(sample) else None


def choose_crop_start(
    trace_samples: int,
    window_samples: int,
    *,
    mode: str,
    arrival_sample: object = None,
    rng: np.random.Generator | None = None,
    onset_fraction_range: Tuple[float, float] = DEFAULT_ONSET_FRACTION_RANGE,
) -> tuple[int, dict]:
    """Choose a crop start and return onset-position audit metadata."""
    trace_samples = int(trace_samples)
    window_samples = int(window_samples)
    if trace_samples <= 0 or window_samples <= 0:
        raise ValueError('trace_samples and window_samples must be positive')
    if mode not in VALID_CROP_MODES:
        raise ValueError(f'crop mode must be one of {VALID_CROP_MODES}, got {mode!r}')

    onset_min, onset_max = (float(value) for value in onset_fraction_range)
    if not 0 <= onset_min < onset_max <= 1:
        raise ValueError(
            f'onset_fraction_range must satisfy 0 <= min < max <= 1, got '
            f'{onset_fraction_range}'
        )

    arrival = _finite_sample(arrival_sample)
    max_start = max(0, trace_samples - window_samples)

    if trace_samples <= window_samples:
        start = 0
    elif mode == 'center':
        start = max_start // 2
    elif mode == 'p_arrival' and arrival is not None:
        start = int(round(arrival)) - window_samples // 4
        start = int(np.clip(start, 0, max_start))
    elif mode == 'random_onset':
        if rng is None:
            raise ValueError('random_onset crop requires an explicit RNG')
        if arrival is None:
            start = int(rng.integers(0, max_start + 1))
        else:
            min_offset = int(np.ceil(onset_min * window_samples))
            max_offset = int(np.floor(onset_max * window_samples))
            start_low = max(0, int(np.ceil(arrival - max_offset)))
            start_high = min(max_start, int(np.floor(arrival - min_offset)))
            if start_low <= start_high:
                start = int(rng.integers(start_low, start_high + 1))
            else:
                start = int(np.clip(round(arrival) - window_samples // 4, 0, max_start))
    else:
        start = max_start // 2

    arrival_in_window = float('nan') if arrival is None else float(arrival - start)
    arrival_fraction = (
        float('nan') if arrival is None else arrival_in_window / window_samples
    )
    return start, {
        'crop_start_sample': int(start),
        'crop_stop_sample': int(start + window_samples),
        'arrival_sample_in_window': arrival_in_window,
        'arrival_fraction': arrival_fraction,
        'crop_mode': mode,
        'crop_was_padded': bool(trace_samples < window_samples),
    }


def crop_waveform(
    trace: np.ndarray,
    window_samples: int,
    *,
    mode: str,
    arrival_sample: object = None,
    rng: np.random.Generator | None = None,
    onset_fraction_range: Tuple[float, float] = DEFAULT_ONSET_FRACTION_RANGE,
) -> tuple[np.ndarray, dict]:
    """Crop or right-pad a ``(components, time)`` waveform."""
    trace = np.asarray(trace)
    if trace.ndim != 2:
        raise ValueError(f'trace must have shape (components, time), got {trace.shape}')

    start, info = choose_crop_start(
        trace.shape[-1],
        window_samples,
        mode=mode,
        arrival_sample=arrival_sample,
        rng=rng,
        onset_fraction_range=onset_fraction_range,
    )
    stop = min(start + int(window_samples), trace.shape[-1])
    cropped = trace[..., start:stop]
    if cropped.shape[-1] < window_samples:
        pad = np.zeros(
            (trace.shape[0], window_samples - cropped.shape[-1]),
            dtype=trace.dtype,
        )
        cropped = np.concatenate([cropped, pad], axis=-1)
    return np.ascontiguousarray(cropped), info


def zscore_per_component(trace: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Apply the historical E0 per-component z-score normalization."""
    trace = np.asarray(trace, dtype=np.float32)
    mean = trace.mean(axis=-1, keepdims=True)
    std = trace.std(axis=-1, keepdims=True)
    return ((trace - mean) / (std + eps)).astype(np.float32, copy=False)


def shared_3c_rms(
    trace: np.ndarray,
    *,
    component_mask: np.ndarray | Sequence[bool] | None = None,
    eps: float = 1e-8,
    return_scale: bool = False,
):
    """De-mean components and divide all available samples by one RMS scale.

    For augmented E2 views, call this after horizontal rotation and component
    masking so the shared scale only uses the components presented to the model.
    """
    trace = np.asarray(trace, dtype=np.float32)
    if trace.ndim != 2:
        raise ValueError(f'trace must have shape (components, time), got {trace.shape}')
    if trace.shape[0] != 3:
        raise ValueError(f'shared_3c_rms requires Z/N/E input, got {trace.shape[0]} components')

    if component_mask is None:
        mask = np.ones(3, dtype=bool)
    else:
        mask = np.asarray(component_mask, dtype=bool)
        if mask.shape != (3,):
            raise ValueError(f'component_mask must have shape (3,), got {mask.shape}')
    if not mask.any():
        raise ValueError('at least one component must be available')

    normalized = trace.copy()
    normalized[mask] -= normalized[mask].mean(axis=-1, keepdims=True)
    normalized[~mask] = 0.0
    mean_square = np.square(normalized[mask], dtype=np.float64).mean()
    scale = float(np.sqrt(mean_square + float(eps)))
    normalized /= scale
    normalized = normalized.astype(np.float32, copy=False)
    if return_scale:
        return normalized, scale
    return normalized
