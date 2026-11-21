#!/usr/bin/env python3
"""Re-score stored clean predictions on revision-relevant subsets (no training).

1. E0 balance check (R2-4): E1 predictions restricted to the exact class-
   balanced test records used by the historical E0 probe, next to the E0
   probe itself, to separate test prevalence from method differences.
2. Natural channel missingness (R2-3, R1-2, R1-9): Macro-F1 and explosion
   recall per stratum of PNW ``trace_missing_channel`` (0 = complete 3C,
   1 = one channel missing (almost always Z), 2 = vertical-only EH records).

Reads results/SEIS-E0, SEIS-E1, SEIS-E2 and optional results/SEIS-REV
roots; writes results/SEIS-REV/analysis/{e0_balance_check.json,natural_missing_strata.csv}.

Example:
    .venv/bin/python scripts/analyze_revision_strata.py
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, recall_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SPLITS = (42, 123, 2024)
STRATA = {0: 'complete 3C', 1: 'natural Z-missing', 2: 'natural Z-only'}
E1 = ROOT / 'results' / 'SEIS-E1' / 'pnw' / 'event_type'
E2 = ROOT / 'results' / 'SEIS-E2' / 'pnw' / 'event_type'
REV = ROOT / 'results' / 'SEIS-REV'

STRATA_SOURCES = [
    ('E1 sundial', E1 / 'mvp', ('concat_matched', 'seis3c')),
    ('E1 chronos2', E1 / 'chronos2', ('concat_matched', 'seis3c')),
    ('E1 mantis_v2', E1 / 'mantis_v2', ('concat_matched', 'seis3c')),
    ('E2 sundial', E2 / 'mvp', ('concat', 'seis3c', 'concat_matched_robust', 'seis3c_robust')),
    ('E2 chronos2', E2 / 'chronos2', ('concat_matched_robust', 'seis3c_robust')),
    ('E2 mantis_v2', E2 / 'mantis_v2', ('concat_matched_robust', 'seis3c_robust')),
    ('E1 sundial token-concat', REV / 'E1-token-concat' / 'event_type' / 'sundial', ('token_concat_matched',)),
    ('E1 chronos2 token-concat', REV / 'E1-token-concat' / 'event_type' / 'chronos2', ('token_concat_matched',)),
    ('E1 mantis_v2 token-concat', REV / 'E1-token-concat' / 'event_type' / 'mantis_v2', ('token_concat_matched',)),
]
for _stage in ('E1', 'E2'):
    for _backbone in ('sundial', 'chronos2', 'mantis_v2'):
        _methods = ('concat_matched', 'seis3c') if _stage == 'E1' else ('concat_matched_robust', 'seis3c_robust')
        STRATA_SOURCES.append((
            f'{_stage} {_backbone} natural-mask eval',
            REV / 'natural-mask-eval' / _stage / 'event_type' / _backbone,
            _methods,
        ))


def _predictions(root: Path, method: str, split: int):
    path = root / 'predictions' / f'{method}__seed{split}' / 'clean.npz'
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as arrays:
        return arrays['labels'], arrays['logits'].argmax(axis=1), arrays['sample_ids']


def e0_balance_check() -> list[dict]:
    from src.data.pnw_lp import PNWLPDataset

    rows = []
    for split in SPLITS:
        balanced = PNWLPDataset(task='event_type', split='test', seed=split,
                                window_anchor='p_arrival', normalize=None, balance=True)
        balanced_ids = set('pnw:' + balanced._entries['sb_idx'].astype(str))
        e0 = np.load(ROOT / 'results' / 'SEIS-E0' / 'event_type' / 'predictions' / f'sundial__seed{split}' / 'clean.npz')
        row = {
            'split': split,
            'n_balanced_test': len(balanced_ids),
            'e0_ids_match_balanced_test': set(e0['sample_ids'].tolist()) == balanced_ids,
            'E0 sundial linear probe | balanced': float(f1_score(e0['labels'], e0['logits'].argmax(1), average='macro')),
        }
        for label, root, method in [
            ('E1 sundial seis3c', E1 / 'mvp', 'seis3c'),
            ('E1 sundial concat_matched', E1 / 'mvp', 'concat_matched'),
            ('E1 sundial concat', E1 / 'mvp', 'concat'),
            ('E1 chronos2 seis3c', E1 / 'chronos2', 'seis3c'),
            ('E1 mantis_v2 seis3c', E1 / 'mantis_v2', 'seis3c'),
        ]:
            loaded = _predictions(root, method, split)
            if loaded is None:
                continue
            labels, predicted, ids = loaded
            selected = np.isin(ids, list(balanced_ids))
            row[f'{label} | natural'] = float(f1_score(labels, predicted, average='macro'))
            row[f'{label} | balanced'] = float(f1_score(labels[selected], predicted[selected], average='macro'))
        rows.append(row)
    return rows


def natural_missing_strata() -> pd.DataFrame:
    import seisbench.data as sbd

    missing = sbd.PNW(sampling_rate=100, component_order='ZNE').metadata['trace_missing_channel'].to_numpy()
    rows = []
    for experiment, root, methods in STRATA_SOURCES:
        for method in methods:
            for split in SPLITS:
                loaded = _predictions(root, method, split)
                if loaded is None:
                    continue
                labels, predicted, ids = loaded
                stratum = missing[np.array([int(s.split(':')[1]) for s in ids])]
                for code, name in STRATA.items():
                    selected = stratum == code
                    rows.append({
                        'experiment': experiment, 'method': method, 'split': split, 'stratum': name,
                        'n': int(selected.sum()), 'n_explosion': int(labels[selected].sum()),
                        'macro_f1': float(f1_score(labels[selected], predicted[selected], average='macro')),
                        'explosion_recall': float(recall_score(labels[selected], predicted[selected],
                                                               pos_label=1, zero_division=0)),
                    })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--output-dir', type=Path, default=REV / 'analysis')
    parser.add_argument('--skip-e0', action='store_true')
    args = parser.parse_args()
    warnings.filterwarnings('ignore')
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if not args.skip_e0:
        e0_rows = e0_balance_check()
        (args.output_dir / 'e0_balance_check.json').write_text(json.dumps(e0_rows, indent=1) + '\n')
        means = pd.DataFrame(e0_rows).drop(columns=['split']).mean(numeric_only=True)
        print(means.round(4).to_string())

    strata = natural_missing_strata()
    strata.to_csv(args.output_dir / 'natural_missing_strata.csv', index=False)
    summary = strata.groupby(['experiment', 'method', 'stratum']).agg(
        n=('n', 'mean'), macro_f1=('macro_f1', 'mean'),
        macro_f1_sd=('macro_f1', lambda v: v.std(ddof=1)), n_splits=('split', 'nunique'),
    )
    summary.reset_index().to_csv(args.output_dir / 'natural_missing_strata_summary.csv', index=False)
    print(summary.round(4).to_string())


if __name__ == '__main__':
    main()
