#!/usr/bin/env python3
"""Audit the concrete E3 loaders and a small set of waveform samples."""
from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.pnw_lp import PNWLPDataset  # noqa: E402
from src.data.stead_lp import STEADLPDataset  # noqa: E402


def _build_dataset(dataset_name: str, split: str, seed: int):
    common = {
        'task': 'detection',
        'split': split,
        'seed': int(seed),
        'window_anchor': 'random_onset',
        'balance': False,
        'normalize': 'shared_rms',
    }
    if dataset_name == 'pnw':
        return PNWLPDataset(**common)
    if dataset_name == 'stead':
        return STEADLPDataset(split_strategy='event_group', **common)
    raise ValueError(f'unsupported dataset: {dataset_name}')


def _sample_audit(dataset, source_type: str) -> dict:
    matches = np.flatnonzero(
        dataset._entries['source_type'].astype(str).to_numpy() == source_type
    )
    if not len(matches):
        raise RuntimeError(f'no {source_type!r} sample available for waveform audit')
    index = int(matches[0])
    first = dataset[index]
    second = dataset[index]
    signal = first['signal'].numpy()
    arrival_fraction = float(first['meta']['arrival_fraction'])
    if signal.shape != (3, dataset.window_samples):
        raise RuntimeError(f'unexpected waveform shape: {signal.shape}')
    if not np.isfinite(signal).all():
        raise RuntimeError('waveform contains non-finite values')
    if not np.array_equal(signal, second['signal'].numpy()):
        raise RuntimeError('repeated test-split crop is not deterministic')
    if source_type == 'noise':
        if not np.isnan(arrival_fraction):
            raise RuntimeError('noise sample unexpectedly has an arrival fraction')
    elif not 0.05 <= arrival_fraction <= 0.10:
        raise RuntimeError(
            f'event arrival fraction {arrival_fraction} is outside [0.05, 0.10]'
        )
    return {
        'sample_id': first['meta']['sample_id'],
        'source_type': source_type,
        'shape': list(signal.shape),
        'arrival_fraction': arrival_fraction,
        'component_means': [float(value) for value in signal.mean(axis=-1)],
        'shared_rms': float(np.sqrt(np.mean(signal ** 2))),
        'repeat_crop_identical': True,
    }


def run_audit(seed: int) -> dict:
    report = {
        'seed': int(seed),
        'protocol': {
            'task': 'strict_earthquake_vs_noise',
            'split_strategy': 'event_group',
            'window_anchor': 'random_onset',
            'normalization': 'shared_rms',
        },
        'datasets': {},
    }
    for dataset_name in ('pnw', 'stead'):
        split_groups = {}
        split_results = {}
        waveform_samples = None
        for split in ('train', 'val', 'test'):
            dataset = _build_dataset(dataset_name, split, seed)
            entries = dataset._entries
            split_groups[split] = set(entries['group_key'].astype(str))
            split_results[split] = {
                'traces': int(len(entries)),
                'groups': int(entries['group_key'].nunique()),
                'classes': {
                    str(label): int(count)
                    for label, count in entries['source_type'].value_counts().items()
                },
                'onset_excluded_traces': int(dataset.onset_excluded_traces),
            }
            if split == 'test':
                waveform_samples = {
                    'earthquake': _sample_audit(dataset, 'earthquake' if dataset_name == 'pnw' else 'earthquake_local'),
                    'noise': _sample_audit(dataset, 'noise'),
                }
            del dataset
            gc.collect()

        overlaps = {
            'train_val': len(split_groups['train'] & split_groups['val']),
            'train_test': len(split_groups['train'] & split_groups['test']),
            'val_test': len(split_groups['val'] & split_groups['test']),
        }
        if any(overlaps.values()):
            raise RuntimeError(f'{dataset_name} loader has group overlap: {overlaps}')
        report['datasets'][dataset_name] = {
            'splits': split_results,
            'group_overlap': overlaps,
            'waveform_samples': waveform_samples,
        }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output', type=Path, default=None)
    args = parser.parse_args()
    report = run_audit(args.seed)
    rendered = json.dumps(report, indent=2, allow_nan=True)
    print(rendered)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
