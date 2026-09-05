#!/usr/bin/env python3
"""Audit split leakage and onset-position policies without loading waveforms."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.seismic_protocol import (  # noqa: E402
    DEFAULT_ONSET_FRACTION_RANGE,
    PAPER_SPLIT_SEEDS,
    assign_group_splits,
    audit_group_overlap,
    choose_crop_start,
    deterministic_rng,
    station_time_group_keys,
    supports_full_onset_range,
)


def _summary(values) -> dict:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if not len(values):
        return {'n': 0}
    return {
        'n': int(len(values)),
        'min': float(values.min()),
        'p05': float(np.quantile(values, 0.05)),
        'median': float(np.median(values)),
        'p95': float(np.quantile(values, 0.95)),
        'max': float(values.max()),
        'std': float(values.std()),
    }


def _split_counts(metadata) -> dict:
    return {
        split: {
            'traces': int(len(part)),
            'groups': int(part['group_key'].nunique()),
            'classes': {
                str(label): int(count)
                for label, count in part['source_type'].value_counts().items()
            },
        }
        for split, part in metadata.groupby('protocol_split')
    }


def _event_keys(metadata, id_col: str):
    ids = metadata[id_col].astype('string')
    fallback_col = 'trace_name_original' if 'trace_name_original' in metadata else 'trace_name'
    fallback = metadata[fallback_col].astype(str)
    return ('event:' + ids.fillna('trace:' + fallback).astype(str)).rename('group_key')


def _proposed_split(
    metadata,
    *,
    event_id_col: str,
    arrival_col: str,
    trace_samples: int,
    window_samples: int,
    seed: int,
    time_block: str,
):
    event_mask = metadata['source_type'] != 'noise'
    eligible = supports_full_onset_range(
        metadata.loc[event_mask, arrival_col],
        trace_samples=trace_samples,
        window_samples=window_samples,
    )
    keep = np.ones(len(metadata), dtype=bool)
    keep[np.flatnonzero(event_mask.to_numpy())] = eligible
    metadata = metadata.iloc[np.flatnonzero(keep)].copy()
    event_mask = metadata['source_type'] != 'noise'
    events = metadata[event_mask].copy()
    noise = metadata[~event_mask].copy()

    events['group_key'] = _event_keys(events, event_id_col)
    events['protocol_split'] = assign_group_splits(
        events, 'group_key', seed=seed,
    ).values
    if len(noise):
        noise['group_key'] = station_time_group_keys(noise, time_block=time_block)
        noise['protocol_split'] = assign_group_splits(
            noise, 'group_key', seed=seed + 1,
        ).values

    import pandas as pd

    combined = pd.concat([events, noise], ignore_index=True)
    return {
        'excluded_events_without_full_onset_range': int((~eligible).sum()),
        'overlap': audit_group_overlap(
            combined,
            group_col='group_key',
            split_col='protocol_split',
        ),
        'counts': _split_counts(combined),
    }


def _onset_audit(
    metadata,
    *,
    dataset_name: str,
    arrival_col: str,
    trace_samples: int,
    window_samples: int,
    seed: int,
    max_events: int,
):
    events = metadata[metadata[arrival_col].notna()].copy()
    eligible = supports_full_onset_range(
        events[arrival_col],
        trace_samples=trace_samples,
        window_samples=window_samples,
    )
    n_events = len(events)
    events = events.iloc[np.flatnonzero(eligible)].copy()
    if len(events) > max_events:
        events = events.sample(n=max_events, random_state=seed)

    fixed_fractions = []
    random_fractions = []
    for index, row in events.iterrows():
        arrival = row[arrival_col]
        _, fixed = choose_crop_start(
            trace_samples,
            window_samples,
            mode='p_arrival',
            arrival_sample=arrival,
        )
        _, randomized = choose_crop_start(
            trace_samples,
            window_samples,
            mode='random_onset',
            arrival_sample=arrival,
            rng=deterministic_rng(seed, dataset_name, index),
        )
        fixed_fractions.append(fixed['arrival_fraction'])
        random_fractions.append(randomized['arrival_fraction'])

    return {
        'allowed_fraction_range': list(DEFAULT_ONSET_FRACTION_RANGE),
        'eligible_events': int(eligible.sum()),
        'excluded_events': int((~eligible).sum()),
        'retained_fraction': float(eligible.mean()) if n_events else float('nan'),
        'fixed_p_arrival_fraction': _summary(fixed_fractions),
        'random_p_arrival_fraction': _summary(random_fractions),
    }


def run_audit(*, seed: int, time_block: str, max_events: int) -> dict:
    import seisbench.data as sbd

    pnw = sbd.PNW(sampling_rate=100, component_order='ZNE').metadata.copy()
    pnw['source_type'] = pnw['source_type'].astype(str)
    pnw = pnw[pnw['source_type'] == 'earthquake'].copy()
    pnw_noise = sbd.PNWNoise(sampling_rate=100, component_order='ZNE').metadata.copy()
    pnw_noise['source_type'] = 'noise'

    stead = sbd.STEAD(sampling_rate=100, component_order='ZNE').metadata.copy()
    stead = stead[stead['trace_category'].isin(['earthquake_local', 'noise'])].copy()
    stead['source_type'] = stead['trace_category'].map({
        'earthquake_local': 'earthquake',
        'noise': 'noise',
    })

    import pandas as pd

    pnw_combined = pd.concat([pnw, pnw_noise], ignore_index=True)
    stead_events = stead[stead['source_type'] == 'earthquake'].copy()
    stead_events['group_key'] = _event_keys(stead_events, 'source_id')
    stead_events['official_split'] = stead_events['split'].replace({'dev': 'val'})

    return {
        'seed': int(seed),
        'paper_split_seeds': list(PAPER_SPLIT_SEEDS),
        'label_protocol': {
            'name': 'strict_earthquake_vs_noise',
            'noise': 0,
            'earthquake': 1,
            'excluded_pnw_labels': ['explosion', 'surface event'],
        },
        'noise_time_block': time_block,
        'stead_official_event_overlap': audit_group_overlap(
            stead_events,
            group_col='group_key',
            split_col='official_split',
        ),
        'proposed_group_splits': {
            'pnw': _proposed_split(
                pnw_combined,
                event_id_col='event_id',
                arrival_col='trace_P_arrival_sample',
                trace_samples=15001,
                window_samples=3000,
                seed=seed,
                time_block=time_block,
            ),
            'stead': _proposed_split(
                stead,
                event_id_col='source_id',
                arrival_col='trace_p_arrival_sample',
                trace_samples=6000,
                window_samples=3000,
                seed=seed,
                time_block=time_block,
            ),
        },
        'onset_position': {
            'pnw': _onset_audit(
                pnw,
                dataset_name='pnw',
                arrival_col='trace_P_arrival_sample',
                trace_samples=15001,
                window_samples=3000,
                seed=seed,
                max_events=max_events,
            ),
            'stead': _onset_audit(
                stead,
                dataset_name='stead',
                arrival_col='trace_p_arrival_sample',
                trace_samples=6000,
                window_samples=3000,
                seed=seed,
                max_events=max_events,
            ),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=PAPER_SPLIT_SEEDS[0])
    parser.add_argument('--noise-time-block', default='1D')
    parser.add_argument('--max-events', type=int, default=10_000)
    parser.add_argument('--output', type=Path, default=None)
    args = parser.parse_args()

    report = run_audit(
        seed=args.seed,
        time_block=args.noise_time_block,
        max_events=args.max_events,
    )
    rendered = json.dumps(report, indent=2)
    print(rendered)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
