#!/usr/bin/env python3
"""Recompute E1 and E2 metrics on complete three-component records only.

About 27% of PNW event traces are vertical-only records stored with
zero-filled horizontals. Under the synthetic E2 views these records are not
perturbed by missing-N, missing-E, or Z-only masks, and the missing-Z view
turns them into all-zero inputs whose predicted class is a constant set by the
training run. Including them therefore dilutes the stress tests and makes
Miss.-Z scores depend on how a model labels an empty input. This script
re-scores every stored E2 run from its saved per-condition predictions using
only records with ``trace_missing_channel == 0`` (complete Z/N/E).

Definitions match the main E2 analysis: Rot.-H is the mean over the 11 nonzero
rotations; Miss.-1H the mean of missing N and missing E; robust average the
mean of Rot.-H, Miss.-1H, Miss.-Z and Z-only; drop is clean minus robust
average; worst is the minimum over the 11 rotations and the four missing
conditions; missing mean averages Miss.-1H, Miss.-Z and Z-only.

E1 earthquake/explosion runs (clean predictions only) are re-scored as well,
giving clean Macro-F1 and macro-AUROC on the same records.

Output: results/SEIS-REV/analysis/e2_complete_records.csv, one row per run,
keyed by the run's per-split result path (E2 columns empty for E1 runs).

Example:
    .venv/bin/python scripts/analyze_e2_complete_records.py
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
E2_ROOTS = [
    'results/SEIS-E2/pnw/event_type/mvp',
    'results/SEIS-E2/pnw/event_type/chronos2',
    'results/SEIS-E2/pnw/event_type/mantis_v2',
    'results/SEIS-E2/references/event_type',
    'results/SEIS-REV/E2-token-concat/event_type/sundial',
    'results/SEIS-REV/E2-token-concat/event_type/chronos2',
    'results/SEIS-REV/E2-token-concat/event_type/mantis_v2',
    'results/SEIS-REV/E2-train-seeds/event_type/sundial',
]
E1_ROOTS = [
    'results/SEIS-E1/pnw/event_type/mvp',
    'results/SEIS-E1/pnw/event_type/chronos2',
    'results/SEIS-E1/pnw/event_type/mantis_v2',
    'results/SEIS-REV/E1-token-concat/event_type/sundial',
    'results/SEIS-REV/E1-token-concat/event_type/chronos2',
    'results/SEIS-REV/E1-token-concat/event_type/mantis_v2',
    'results/SEIS-REV/E1-token-z-only/event_type/sundial',
    'results/SEIS-REV/E1-train-seeds/event_type/sundial',
    'results/SEIS-REV/E1-train-seeds/event_type/chronos2',
    'results/SEIS-REV/E1-train-seeds/event_type/mantis_v2',
]
ROTATIONS = [f'rotation_{angle:03d}' for angle in range(30, 360, 30)]


def _f1(arrays, keep) -> float:
    return float(f1_score(arrays['labels'][keep], arrays['logits'][keep].argmax(1), average='macro'))


def _auroc(arrays, keep) -> float:
    from sklearn.metrics import roc_auc_score
    logits = arrays['logits'][keep].astype(float)
    return float(roc_auc_score(arrays['labels'][keep], logits[:, 1] - logits[:, 0]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--output', type=Path, default=ROOT / 'results/SEIS-REV/analysis/e2_complete_records.csv')
    args = parser.parse_args()
    warnings.filterwarnings('ignore')
    import seisbench.data as sbd

    missing = sbd.PNW(sampling_rate=100, component_order='ZNE').metadata['trace_missing_channel'].to_numpy()
    rows = []
    for rel in E1_ROOTS:
        root = ROOT / rel
        for result in sorted((root / 'per_split').glob('*.json')):
            clean = root / 'predictions' / result.stem / 'clean.npz'
            if not clean.exists():
                continue
            with np.load(clean, allow_pickle=False) as arrays:
                data = {k: arrays[k] for k in ('labels', 'logits', 'sample_ids')}
            keep = np.array([s.startswith('pnw:') and missing[int(s.split(':')[1])] == 0 for s in data['sample_ids']])
            rows.append({'result': str(result.relative_to(ROOT)), 'n_records': int(keep.sum()),
                         'clean': _f1(data, keep), 'auroc': _auroc(data, keep)})
    print(f'[done] {len(rows)} E1 runs', flush=True)
    for rel in E2_ROOTS:
        root = ROOT / rel
        for result in sorted((root / 'per_split').glob('*.json')):
            prediction_dir = root / 'predictions' / result.stem
            if not (prediction_dir / 'drop_z.npz').exists():
                continue
            values = {}
            keep = None
            for condition in ['clean', 'drop_n', 'drop_e', 'drop_z', 'z_only'] + ROTATIONS:
                with np.load(prediction_dir / f'{condition}.npz', allow_pickle=False) as arrays:
                    data = {k: arrays[k] for k in ('labels', 'logits', 'sample_ids')}
                if keep is None:
                    ids = data['sample_ids']
                    keep = np.array([s.startswith('pnw:') and missing[int(s.split(':')[1])] == 0 for s in ids])
                    reference_ids = ids
                elif not np.array_equal(data['sample_ids'], reference_ids):
                    raise ValueError(f'condition {condition} is misaligned in {prediction_dir}')
                values[condition] = _f1(data, keep)
                if condition == 'clean':
                    clean_auroc = _auroc(data, keep)
            roth = float(np.mean([values[c] for c in ROTATIONS]))
            m1h = float(np.mean([values['drop_n'], values['drop_e']]))
            robust = float(np.mean([roth, m1h, values['drop_z'], values['z_only']]))
            worst = float(min([values[c] for c in ROTATIONS] + [values[c] for c in ('drop_n', 'drop_e', 'drop_z', 'z_only')]))
            rows.append({
                'result': str(result.relative_to(ROOT)), 'n_records': int(keep.sum()),
                'clean': values['clean'], 'auroc': clean_auroc, 'roth': roth, 'm1h': m1h, 'drop_z': values['drop_z'],
                'z_only': values['z_only'], 'robust': robust, 'drop': values['clean'] - robust,
                'worst': worst, 'missing_mean': float(np.mean([m1h, values['drop_z'], values['z_only']])),
            })
            print(f"[done] {rows[-1]['result']} robust={robust:.4f}", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output, index=False)
    print(f'[done] {len(rows)} runs -> {args.output}')


if __name__ == '__main__':
    sys.exit(main())
