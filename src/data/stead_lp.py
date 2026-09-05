"""STEAD dataset for A0 Linear-Probing — primary LP-01 source (revert to plan).

STEAD (Stanford EArthquake Dataset, Mousavi et al. 2019) is the original
A0 LP-01 source per `paper_seis_plan.md`. PNW substituted during the May
2026 setup when rebrand.ly download links were unreachable; once the user
manually placed merge.{csv,hdf5} and SeisBench rewrote them into the
native bucket format, STEAD became usable and was restored as the LP-01
main dataset (Jun 2026).

Schema:
    1,265,657 traces (5.4× PNW); 1.03M earthquake_local + 235k noise.
    100 Hz uniform; native window (3, 6000) = 60 s ZNE.
    Official train/dev/test split: 1.08M / 63k / 127k — same partition the
    EQTransformer + PhaseNet benchmarks use, so wrapper results are
    directly comparable.

Tasks:
    detection — binary: noise (0) vs earthquake (1)
    magnitude — regression: source_magnitude in [-0.5, 7.9] (eq only, ~1.03M rows;
                81.4% of full STEAD has non-NaN source_magnitude)

Window crop:
    Native 60 s → plan-required 30 s @ 100 Hz = 3000 samples. Historical E0
    runs use fixed P-arrival/center crops. E3 uses deterministic random-onset
    event crops and uniformly sampled noise crops.

Output dict per item:
    {'signal': torch.Tensor (3, window_samples)   — ZNE z-scored per channel
     'label':  int                                — 0=noise, 1=earthquake
     'meta':   {trace_category, source_magnitude, split, sb_idx, ...}}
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


TASK_LABELS = {
    'detection': {'noise': 0, 'earthquake_local': 1},
    # Regression task: 'magnitude' has no discrete class map; the dataset
    # emits float labels directly. The sentinel keeps the task-validation
    # path uniform.
    'magnitude': None,
}
CLASS_NAMES = {
    'detection': ('noise', 'earthquake'),
    'magnitude': ('magnitude',),
}


class STEADLPDataset(Dataset):
    """STEAD loader for LP-01 (event detection).

    Args:
        task:            'detection' only (STEAD has no blast/explosion class).
        split:           'train' | 'val' | 'test'.
        split_strategy:  'official' preserves E0; 'event_group' is the E3
                         leakage-controlled event/station-time protocol.
        split_ratios:    train/val/test ratios for event_group.
        target_fs:       sampling rate (default 100 — matches native).
        window_seconds:  crop window (default 30 per plan).
        window_anchor:   'p_arrival', 'center', or 'random_onset'.
        onset_fraction_range: allowed P position for random-onset event crops.
        noise_time_block: pandas offset used with station ID to group noise.
        component_order: 'ZNE' default.
        balance:         if True, undersample to the minimum class size per split.
        normalize:       'zscore' (historical E0), 'shared_rms' (clean E1--E3),
                         or None. Augmented E2 pipelines must use None and apply
                         shared RMS after rotation or component masking.
        seed:            RNG seed for class balancing (split is fixed/official).
        sb_kwargs:       passthrough to seisbench.data.STEAD().
    """

    SPLIT_MAP = {'train': 'train', 'val': 'dev', 'test': 'test'}

    def __init__(
        self,
        task: str = 'detection',
        split: str = 'train',
        split_strategy: str = 'official',
        split_ratios: Tuple[float, float, float] = (0.7, 0.15, 0.15),
        target_fs: int = 100,
        window_seconds: int = 30,
        window_anchor: str = 'p_arrival',
        onset_fraction_range: Tuple[float, float] = DEFAULT_ONSET_FRACTION_RANGE,
        noise_time_block: str = '1D',
        component_order: str = 'ZNE',
        balance: bool = True,
        normalize: Optional[str] = 'zscore',
        seed: int = 42,
        sb_kwargs: Optional[dict] = None,
    ):
        if task not in TASK_LABELS:
            raise ValueError(
                f"STEAD only supports {list(TASK_LABELS)} (no blast/explosion class); got {task!r}"
            )
        if split not in ('train', 'val', 'test'):
            raise ValueError(f"split must be train/val/test, got {split!r}")
        if split_strategy not in ('official', 'event_group'):
            raise ValueError(
                f"split_strategy must be official/event_group, got {split_strategy!r}"
            )
        if abs(sum(split_ratios) - 1.0) > 1e-6:
            raise ValueError(f"split_ratios must sum to 1.0, got {split_ratios}")
        if window_anchor not in VALID_CROP_MODES:
            raise ValueError(f"window_anchor must be in {VALID_CROP_MODES}, got {window_anchor}")
        if component_order not in ('ZNE', 'ENZ'):
            raise ValueError(f"component_order must be ZNE/ENZ, got {component_order}")
        if normalize not in VALID_NORMALIZATIONS:
            raise ValueError(
                f"normalize must be one of {VALID_NORMALIZATIONS}, got {normalize!r}"
            )

        self.task = task
        self.split = split
        self.split_strategy = split_strategy
        self.split_ratios = split_ratios
        self.target_fs = int(target_fs)
        self.window_samples = int(target_fs * window_seconds)
        self.window_anchor = window_anchor
        self.onset_fraction_range = tuple(float(value) for value in onset_fraction_range)
        self.noise_time_block = str(noise_time_block)
        self.component_order = component_order
        self.balance = bool(balance)
        self.normalize = normalize
        self.seed = int(seed)
        self._crop_epoch = 0
        self._onset_excluded_traces = 0

        import seisbench.data as sbd
        warnings.filterwarnings('ignore', category=UserWarning, module='seisbench')
        kw = sb_kwargs or {}
        kw.setdefault('sampling_rate', self.target_fs)
        kw.setdefault('component_order', self.component_order)
        self._sb = sbd.STEAD(**kw)

        self._is_regression = (task == 'magnitude')

        # Build the entry registry: integer SeisBench index + label + split
        self._entries = self._build_registry()
        if balance and not self._is_regression:
            self._entries = self._balance_classes(self._entries)
        self._entries = self._entries.reset_index(drop=True)

        self._label_map = TASK_LABELS[task]
        self._class_names = CLASS_NAMES[task]
        self._num_classes = len(self._class_names)

    # ------------------------------------------------------------------ registry

    def _build_registry(self):
        """Filter SeisBench metadata to the requested split + task labels."""
        import pandas as pd

        md = self._sb.metadata.copy()
        md['sb_idx'] = np.arange(len(md))
        md['official_split'] = md['split']

        if self.task == 'magnitude':
            md = md[md['trace_category'] == 'earthquake_local']
            md = md[md['source_magnitude'].notna()].copy()
            md['source_type'] = 'earthquake_local'
            md['target'] = md['source_magnitude'].astype(np.float32)
        else:
            wanted = set(TASK_LABELS[self.task].keys())
            md = md[md['trace_category'].isin(wanted)].copy()
            md['source_type'] = md['trace_category']

        if self.window_anchor == 'random_onset':
            event_mask = md['source_type'] != 'noise'
            eligible_events = supports_full_onset_range(
                md.loc[event_mask, 'trace_p_arrival_sample'],
                trace_samples=int(round(60 * self.target_fs)),
                window_samples=self.window_samples,
                onset_fraction_range=self.onset_fraction_range,
            )
            self._onset_excluded_traces = int((~eligible_events).sum())
            keep = np.ones(len(md), dtype=bool)
            keep[np.flatnonzero(event_mask.to_numpy())] = eligible_events
            md = md.iloc[np.flatnonzero(keep)].copy()

        event_mask = md['source_type'] != 'noise'
        event_ids = md.loc[event_mask, 'source_id'].astype('string')
        fallback = md.loc[event_mask, 'trace_name_original'].fillna(
            md.loc[event_mask, 'trace_name']
        ).astype(str)
        md.loc[event_mask, 'group_key'] = (
            'event:' + event_ids.fillna('trace:' + fallback).astype(str)
        )
        if (~event_mask).any():
            md.loc[~event_mask, 'group_key'] = station_time_group_keys(
                md.loc[~event_mask],
                time_block=self.noise_time_block,
            )

        if self.split_strategy == 'official':
            md = md[md['official_split'] == self.SPLIT_MAP[self.split]].copy()
            md['protocol_split'] = self.split
        else:
            event_md = md[event_mask].copy()
            noise_md = md[~event_mask].copy()
            event_md['protocol_split'] = assign_group_splits(
                event_md,
                'group_key',
                self.split_ratios,
                self.seed,
            ).values
            if len(noise_md):
                noise_md['protocol_split'] = assign_group_splits(
                    noise_md,
                    'group_key',
                    self.split_ratios,
                    self.seed + 1,
                ).values
            md = pd.concat([event_md, noise_md], ignore_index=True)
            md = md[md['protocol_split'] == self.split].copy()

        columns = ['sb_idx', 'source_type', 'group_key', 'protocol_split']
        if self.task == 'magnitude':
            columns.append('target')
        return md[columns]

    def _balance_classes(self, df):
        """Downsample each class to the size of the smallest one."""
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
        sb_idx = int(row['sb_idx'])

        trace, meta = self._sb.get_sample(sb_idx)
        trace, crop_meta = self._crop(trace, meta, sample_key=f'stead:{sb_idx}')
        if self.normalize == 'zscore':
            trace = zscore_per_component(trace)
        elif self.normalize == 'shared_rms':
            trace = shared_3c_rms(trace)

        if self._is_regression:
            label = float(row['target'])
        else:
            label = int(self._label_map[row['source_type']])
        sample_id = f'stead:{sb_idx}'
        return {
            'signal': torch.from_numpy(np.ascontiguousarray(trace)).float(),
            'label': label,
            'meta': {
                'source_type': row['source_type'],
                'sample_id': sample_id,
                'sb_idx': sb_idx,
                'split': self.split,
                'group_key': row['group_key'],
                'split_strategy': self.split_strategy,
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
            arrival_sample=meta.get('trace_p_arrival_sample'),
            rng=rng,
            onset_fraction_range=self.onset_fraction_range,
        )

    @staticmethod
    def _zscore_per_channel(trace: np.ndarray) -> np.ndarray:
        return zscore_per_component(trace)
