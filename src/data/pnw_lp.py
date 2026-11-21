"""PNW dataset for A0 Linear-Probing tasks (LP-01 detection + LP-02 classification).

Combines two SeisBench datasets:
    - **PNW** (sbd.PNW)         — 183,909 traces, source_type ∈ {earthquake, explosion},
                                  46,614 events, avg 3.9 traces/event
    - **PNWNoise** (sbd.PNWNoise) — 51,462 noise traces, no events (independent)

Both are 100 Hz, native ENZ component order (we request ZNE on load), 150-second
windows (15,001 samples). Historical E0 runs use the fixed P-arrival/center
crop. E1--E3 can request deterministic random-onset/random-noise crops.

Tasks:
    detection      — binary  : earthquake (1) vs noise (0)   ← LP-01
    event_type     — binary  : earthquake (0) vs explosion (1), PNW only
    classification — ternary : noise (0) / eq (1) / blast (2) ← LP-02
    polarity       — binary  : negative (0) / positive (1)   ← LP-05
                     (PNW eq+blast traces with decidable trace_P_polarity)

Splits (per plan: event-level, no leakage):
    - PNW (eq+blast): grouped by event_id
    - PNWNoise:       grouped by station and UTC time block (no event_id available)
    - Deterministic 70/15/15 train/val/test assignment by group key
    - Optional ``split_unit='station'``: PNW and PNWNoise are both split by
      network.station, so held-out sets contain only unseen stations (the same
      event may still be recorded at training stations).
    - Optional ``split_unit='station_event'``: as 'station', and val/test
      traces whose event also has a trace in an earlier split (train, then
      val) are dropped, so held-out sets are disjoint in station and event.
    - Optional ``split_unit='source_block'``: PNW events are split by a
      0.5 x 0.5 degree source-location cell, so held-out sets contain only
      source regions (e.g. quarries) unseen in training. Noise, which has no
      source, falls back to the station split.
    ``group_key`` (used for bootstrap resampling) remains the event key.

Output:
    {'signal': torch.Tensor (3, window_samples),    # ZNE three-component
     'label':  int,                                  # task-specific
     'meta':   {event_id, station, source_type, ...}}
"""
from __future__ import annotations

import warnings
from typing import Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from .seismic_protocol import (
    DEFAULT_ONSET_FRACTION_RANGE,
    VALID_CROP_MODES,
    VALID_NORMALIZATIONS,
    assign_group_splits,
    crop_waveform,
    deterministic_rng,
    shared_3c_rms,
    station_time_group_keys,
    supports_full_onset_range,
    zscore_per_component,
)


# Label maps: source_type string → integer label (per task)
TASK_LABELS = {
    'detection': {'noise': 0, 'earthquake': 1},
    'event_type': {'earthquake': 0, 'explosion': 1},
    'classification': {'noise': 0, 'earthquake': 1, 'explosion': 2},
    'polarity': {'negative': 0, 'positive': 1},
}

# Class names for reporting (index → name)
CLASS_NAMES = {
    'detection': ('noise', 'earthquake'),
    'event_type': ('earthquake', 'explosion'),
    'classification': ('noise', 'earthquake', 'explosion'),
    'polarity': ('negative', 'positive'),
}


def _event_level_split(
    metadata,
    group_col: str,
    ratios: Tuple[float, float, float],
    seed: int,
):
    """Return one deterministic split label per metadata row."""
    return assign_group_splits(metadata, group_col, ratios, seed).rename('_split')


VALID_SPLIT_UNITS = ('event', 'station', 'station_event', 'source_block')
SOURCE_BLOCK_DEGREES = 0.5


def _source_block_keys(metadata, degrees: float = SOURCE_BLOCK_DEGREES):
    import pandas as pd

    if len(metadata) == 0:
        return pd.Series([], index=metadata.index, dtype=object)
    lat = np.floor(metadata['source_latitude_deg'].astype(float) / degrees).astype(int)
    lon = np.floor(metadata['source_longitude_deg'].astype(float) / degrees).astype(int)
    return 'block:' + lat.astype(str) + '_' + lon.astype(str)


def _station_keys(metadata):
    import pandas as pd

    if len(metadata) == 0:
        return pd.Series([], index=metadata.index, dtype=object)
    stations = (
        metadata.loc[:, ['station_network_code', 'station_code']]
        .fillna('unknown')
        .astype(str)
        .agg('.'.join, axis=1)
    )
    return 'station:' + stations


def _drop_cross_split_events(metadata):
    """Drop val/test traces whose event already appears in an earlier split.

    Splits are prioritized train > val > test: the training set is kept
    intact, val loses events seen in train, and test loses events seen in
    train or val. Returns the filtered frame and the number of rows dropped.
    """
    events = metadata['event_id'].astype(str)
    train_events = set(events[metadata['split'] == 'train'])
    val_events = set(events[metadata['split'] == 'val'])
    drop = (
        ((metadata['split'] == 'val') & events.isin(train_events))
        | ((metadata['split'] == 'test') & (events.isin(train_events) | events.isin(val_events)))
    )
    return metadata.loc[~drop].copy(), int(drop.sum())


class PNWLPDataset(Dataset):
    """PNW (+PNWNoise) loader for LP-01 / LP-02 tasks.

    Args:
        task:           'detection', PNW-only 'event_type', 'classification',
                        or 'polarity'. These are distinct label protocols.
        split:          'train' | 'val' | 'test'.
        split_ratios:   (train, val, test) — applied per source (PNW & PNWNoise).
        seed:           split RNG seed.
        target_fs:      sampling rate (default 100 — matches native PNW fs).
        window_seconds: crop window length in seconds (default 30 per plan).
        window_anchor:  'p_arrival', 'center', or 'random_onset'. In
                        random-onset mode, noise receives a uniform random crop.
        onset_fraction_range: allowed P position for random-onset event crops.
        noise_time_block: pandas offset used with station ID to group noise.
        split_unit:     'event' (default, historical), 'station' (held-out
                        stations), 'station_event' (held-out stations and
                        events), or 'source_block' (held-out source cells).
        component_order:'ZNE' (plan default) or 'ENZ' (native).
        balance:        if True, undersample to the minimum class size per split.
        normalize:      'zscore' (historical E0), 'shared_rms' (clean E1--E3),
                        or None. Augmented E2 pipelines must use None and apply
                        shared RMS after rotation or component masking.
    """

    def __init__(
        self,
        task: str = 'detection',
        split: str = 'train',
        split_ratios: Tuple[float, float, float] = (0.7, 0.15, 0.15),
        seed: int = 42,
        target_fs: int = 100,
        window_seconds: int = 30,
        window_anchor: str = 'p_arrival',
        onset_fraction_range: Tuple[float, float] = DEFAULT_ONSET_FRACTION_RANGE,
        noise_time_block: str = '1D',
        component_order: str = 'ZNE',
        balance: bool = True,
        normalize: Optional[str] = 'zscore',
        split_unit: str = 'event',
    ):
        if task not in TASK_LABELS:
            raise ValueError(f"task must be in {list(TASK_LABELS)}, got {task!r}")
        if split not in ('train', 'val', 'test'):
            raise ValueError(f"split must be train/val/test, got {split!r}")
        if abs(sum(split_ratios) - 1.0) > 1e-6:
            raise ValueError(f"split_ratios must sum to 1.0, got {split_ratios}")
        if window_anchor not in VALID_CROP_MODES:
            raise ValueError(f"window_anchor must be in {VALID_CROP_MODES}, got {window_anchor}")
        if component_order not in ('ZNE', 'ENZ'):
            raise ValueError(f"component_order must be ZNE/ENZ, got {component_order}")
        if split_unit not in VALID_SPLIT_UNITS:
            raise ValueError(
                f"split_unit must be one of {VALID_SPLIT_UNITS}, got {split_unit!r}"
            )
        if normalize not in VALID_NORMALIZATIONS:
            raise ValueError(
                f"normalize must be one of {VALID_NORMALIZATIONS}, got {normalize!r}"
            )

        self.task = task
        self.split = split
        self.split_ratios = split_ratios
        self.seed = seed
        self.target_fs = int(target_fs)
        self.window_samples = int(target_fs * window_seconds)
        self.window_anchor = window_anchor
        self.onset_fraction_range = tuple(float(value) for value in onset_fraction_range)
        self.noise_time_block = str(noise_time_block)
        self.component_order = component_order
        self.balance = bool(balance)
        self.normalize = normalize
        self.split_unit = split_unit
        self._crop_epoch = 0
        self._cross_split_event_traces_dropped = 0
        self._onset_excluded_traces = 0

        # Load SeisBench datasets (cache hit)
        import seisbench.data as sbd
        warnings.filterwarnings('ignore', category=UserWarning, module='seisbench')

        self._sb_pnw = sbd.PNW(
            sampling_rate=self.target_fs,
            component_order=self.component_order,
        )
        self._sb_noise = sbd.PNWNoise(
            sampling_rate=self.target_fs,
            component_order=self.component_order,
        )

        # Build a unified registry: each entry = (source, sb_idx, label)
        entries = self._build_registry()
        # Apply event-level split
        entries = entries[entries['split'] == split].reset_index(drop=True)
        # Optionally balance class sizes
        if balance:
            entries = self._balance_classes(entries)

        self._entries = entries.reset_index(drop=True)
        self._label_map = TASK_LABELS[task]
        self._class_names = CLASS_NAMES[task]
        self._num_classes = len(self._class_names)

    # ------------------------------------------------------------------ registry

    def _build_registry(self):
        """Return a DataFrame: source, sb_idx, source_type, group_key, split.

        For task='polarity', we overwrite the `source_type` column with the
        trace_P_polarity value so the downstream label/balance code reuses the
        existing path; noise is excluded (polarity is a P-pick property).
        """
        import pandas as pd

        # --- PNW (eq+blast) ---
        pnw_meta = self._sb_pnw.metadata.copy()
        pnw_meta['source'] = 'pnw'
        pnw_meta['sb_idx'] = np.arange(len(pnw_meta))
        pnw_meta['group_key'] = 'event:' + pnw_meta['event_id'].astype(str)

        if self.task == 'polarity':
            # Keep only rows with decidable P polarity; rewrite source_type
            # to the polarity value so the rest of the pipeline works unchanged.
            pol_col = 'trace_P_polarity'
            if pol_col not in pnw_meta.columns:
                raise KeyError(f"PNW metadata missing {pol_col!r}")
            keep = pnw_meta[pol_col].isin(['positive', 'negative'])
            pnw_meta = pnw_meta[keep].copy()
            pnw_meta['source_type'] = pnw_meta[pol_col].astype(str)
        else:
            pnw_meta = pnw_meta[pnw_meta['source_type'].isin(self._task_keep_types())]

        if self.window_anchor == 'random_onset':
            eligible = supports_full_onset_range(
                pnw_meta['trace_P_arrival_sample'],
                trace_samples=int(round(150 * self.target_fs)) + 1,
                window_samples=self.window_samples,
                onset_fraction_range=self.onset_fraction_range,
            )
            self._onset_excluded_traces = int((~eligible).sum())
            pnw_meta = pnw_meta[eligible].copy()

        # --- PNWNoise ---
        noise_meta = self._sb_noise.metadata.copy()
        noise_meta['source'] = 'noise'
        noise_meta['sb_idx'] = np.arange(len(noise_meta))
        noise_meta['source_type'] = 'noise'
        noise_meta['group_key'] = station_time_group_keys(
            noise_meta,
            time_block=self.noise_time_block,
        )
        # Only include if the task uses noise (detection / classification do)
        if 'noise' not in self._task_keep_types():
            noise_meta = noise_meta.iloc[0:0]

        # Split each source independently (so train ratios are honored within each)
        if self.split_unit == 'event':
            pnw_meta['split'] = _event_level_split(
                pnw_meta, 'group_key', self.split_ratios, self.seed,
            ).values
            noise_meta['split'] = _event_level_split(
                noise_meta, 'group_key', self.split_ratios, self.seed + 1,
            ).values
        else:
            pnw_meta['split_key'] = (
                _source_block_keys(pnw_meta)
                if self.split_unit == 'source_block'
                else _station_keys(pnw_meta)
            )
            noise_meta['split_key'] = _station_keys(noise_meta)
            pnw_meta['split'] = _event_level_split(
                pnw_meta, 'split_key', self.split_ratios, self.seed,
            ).values
            noise_meta['split'] = _event_level_split(
                noise_meta, 'split_key', self.split_ratios, self.seed + 1,
            ).values
            if self.split_unit == 'station_event':
                pnw_meta, dropped = _drop_cross_split_events(pnw_meta)
                self._cross_split_event_traces_dropped = int(dropped)

        # Concatenate
        cols = ['source', 'sb_idx', 'source_type', 'group_key', 'split']
        return pd.concat([pnw_meta[cols], noise_meta[cols]], ignore_index=True)

    @property
    def cross_split_event_traces_dropped(self) -> int:
        return int(self._cross_split_event_traces_dropped)

    def _task_keep_types(self):
        return set(TASK_LABELS[self.task].keys())

    def _balance_classes(self, df):
        """Downsample each source_type to the minimum class size."""
        import pandas as pd
        rng = np.random.default_rng(self.seed + 7)
        counts = df['source_type'].value_counts()
        n_min = counts.min()
        parts = []
        for st, n in counts.items():
            sub = df[df['source_type'] == st]
            if n > n_min:
                idx = rng.choice(sub.index.values, size=n_min, replace=False)
                sub = sub.loc[idx]
            parts.append(sub)
        return pd.concat(parts, ignore_index=True).sample(
            frac=1, random_state=self.seed + 13,
        )

    # ------------------------------------------------------------------ dataset API

    def __len__(self):
        return len(self._entries)

    @property
    def num_classes(self) -> int:
        return self._num_classes

    @property
    def class_names(self) -> Tuple[str, ...]:
        return self._class_names

    @property
    def onset_excluded_traces(self) -> int:
        """Number of event traces rejected by the full-onset-range rule."""
        return self._onset_excluded_traces

    def set_epoch(self, epoch: int) -> None:
        """Change deterministic train-time crops without worker-local RNG state."""
        if int(epoch) < 0:
            raise ValueError(f'epoch must be nonnegative, got {epoch}')
        self._crop_epoch = int(epoch)

    def __getitem__(self, idx: int) -> dict:
        row = self._entries.iloc[idx]
        sb_ds = self._sb_pnw if row['source'] == 'pnw' else self._sb_noise
        sb_idx = int(row['sb_idx'])

        # Lazy waveform load
        trace, meta = sb_ds.get_sample(sb_idx)   # (3, T) float
        # Apply windowing
        trace, crop_meta = self._crop(
            trace,
            meta,
            sample_key=f"{row['source']}:{sb_idx}",
        )
        if self.normalize == 'zscore':
            trace = zscore_per_component(trace)
        elif self.normalize == 'shared_rms':
            trace = shared_3c_rms(trace)

        label = int(self._label_map[row['source_type']])
        sample_id = f"{row['source']}:{sb_idx}"
        return {
            'signal': torch.from_numpy(np.ascontiguousarray(trace)).float(),
            'label': label,
            'meta': {
                'source': row['source'],
                'source_type': row['source_type'],
                'sample_id': sample_id,
                'group_key': row['group_key'],
                'sb_idx': sb_idx,
                **crop_meta,
            },
        }

    # ------------------------------------------------------------------ helpers

    def _crop(
        self,
        trace: np.ndarray,
        meta: dict,
        *,
        sample_key: object,
    ) -> tuple[np.ndarray, dict]:
        """Apply the selected crop protocol and expose onset audit metadata."""
        rng = deterministic_rng(
            self.seed,
            self.split,
            self._crop_epoch,
            sample_key,
        )
        return crop_waveform(
            trace,
            self.window_samples,
            mode=self.window_anchor,
            arrival_sample=meta.get('trace_P_arrival_sample'),
            rng=rng,
            onset_fraction_range=self.onset_fraction_range,
        )

    @staticmethod
    def _zscore_per_channel(trace: np.ndarray) -> np.ndarray:
        """Per-channel z-score; preserves shape (3, T)."""
        return zscore_per_component(trace)
