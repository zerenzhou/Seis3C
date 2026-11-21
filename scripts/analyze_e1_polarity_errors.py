#!/usr/bin/env python3
"""Audit saved E1 polarity pairs and describe class errors without training."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.analyze_e2_split_errors import describe_pair  # noqa: E402
from src.evaluation.seismic_bootstrap import (  # noqa: E402
    align_prediction_artifacts, load_prediction_artifact,
)

CLASSES = ('negative', 'positive')
BACKBONES = {'mvp': 'sundial', 'chronos2': 'chronos2', 'mantis_v2': 'mantis_v2'}
METHODS = ('concat_matched', 'seis3c')


def check_metadata(artifact, metadata):
    ids = pd.Series(artifact.sample_ids)
    if not ids.str.fullmatch(r'pnw:\d+').all():
        raise ValueError('Expected pnw:<row> sample IDs')
    indices = ids.str.split(':').str[1].astype(int).to_numpy()
    rows = metadata.iloc[indices]
    labels = rows['trace_P_polarity'].map({'negative': 0, 'positive': 1}).to_numpy()
    groups = 'event:' + rows['event_id'].astype(str).to_numpy()
    if not np.array_equal(labels, artifact.labels):
        raise ValueError('Metadata polarity labels differ from saved predictions')
    if not np.array_equal(groups, artifact.group_keys):
        raise ValueError('Metadata event groups differ from saved predictions')


def check_records(records, *, seed, backbone, counts):
    expected = {
        'stage': 'e1', 'task': 'polarity', 'backbone': backbone, 'seed': seed,
        'class_names': list(CLASSES), 'window_anchor': 'p_arrival',
        'normalization': 'shared_3c_rms_after_view_transform',
        'balance_train': True, 'training_mode': 'clean', 'lambda_js': 0.0,
        'n_train': counts['train_balanced'], 'n_val': counts['val'],
        'n_test': counts['test'],
    }
    for method, record in zip(METHODS, records):
        for key, value in {**expected, 'method': method}.items():
            if record.get(key) != value:
                raise ValueError(f'{method}: unexpected {key}: {record.get(key)!r}')
        history = record['history']
        if len(history) != record['epochs_used'] or not history:
            raise ValueError('Incomplete training history')
        best = max(history, key=lambda row: row['val_macro_f1'])
        if (best['epoch'] != record['best_epoch']
                or best['val_macro_f1'] != record['best_val_macro_f1']):
            raise ValueError('Checkpoint does not match best validation Macro-F1')
        for epoch in history:
            if (epoch['view_counts']['rotation'] != 0
                    or epoch['view_counts']['missing'] != 0):
                raise ValueError('Unexpected augmentation in clean E1 training')
    for key in ('lr', 'weight_decay'):
        if key not in records[0] or records[0][key] != records[1].get(key):
            raise ValueError(f'Mismatched training setting: {key}')
    if records[0]['history'][0]['view_counts'] != records[1]['history'][0]['view_counts']:
        raise ValueError('Different training batches per epoch')
    if records[0]['parameter_match_target'] != records[1]['n_trainable']:
        raise ValueError('Parameter target does not match Seis3C')
    gap = (records[0]['n_trainable'] / records[1]['n_trainable'] - 1) * 100
    return {'checked_fields': expected, 'lr': records[0]['lr'],
            'weight_decay': records[0]['weight_decay'], 'parameter_gap_percent': gap,
            'trainable_parameters': [r['n_trainable'] for r in records],
            'best_epochs': [r['best_epoch'] for r in records],
            'epochs_used': [r['epochs_used'] for r in records]}


def analyze(root, seeds, metadata):
    pairs = []
    for seed in seeds:
        audit_path = root / 'mvp' / f'protocol_audit_seed{seed}.json'
        audit = json.loads(audit_path.read_text())
        if not audit['passed'] or not all(audit['checks'].values()) or audit['seed'] != seed:
            raise ValueError(f'Existing protocol audit failed: {audit_path}')
        anchor = load_prediction_artifact(
            root / 'mvp' / 'predictions' / f'concat_matched__seed{seed}' / 'clean.npz')
        check_metadata(anchor, metadata)
        for folder, backbone in BACKBONES.items():
            directory = root / folder
            paths = [directory / 'per_split' / f'{m}__seed{seed}.json' for m in METHODS]
            records = [json.loads(path.read_text()) for path in paths]
            protocol = check_records(records, seed=seed, backbone=backbone,
                                     counts=audit['expected_counts'])
            predictions = [directory / 'predictions' / f'{m}__seed{seed}' / 'clean.npz'
                           for m in METHODS]
            artifacts = [load_prediction_artifact(path) for path in predictions]
            for artifact in artifacts:
                align_prediction_artifacts(anchor, artifact)
                if artifact.condition != 'clean' or artifact.n_samples != audit['expected_counts']['test']:
                    raise ValueError('Unexpected condition or test size')
            pair = describe_pair(*artifacts, class_names=CLASSES)
            for role, record in zip(('reference', 'candidate'), records):
                np.testing.assert_allclose(pair[role]['macro_f1'],
                                           record['test_clean']['macro_f1'], atol=1e-10, rtol=0)
                np.testing.assert_allclose(
                    [pair[role]['classes'][c]['f1'] for c in CLASSES],
                    record['test_clean']['per_class_f1'], atol=1e-10, rtol=0)
            pairs.append({'seed': seed, 'backbone': backbone, **pair, 'protocol': protocol,
                          'source_results': [str(p) for p in paths],
                          'source_predictions': [str(p) for p in predictions],
                          'prior_protocol_audit': str(audit_path)})
    summary = []
    for backbone in BACKBONES.values():
        selected = [p for p in pairs if p['backbone'] == backbone]
        for role, method in zip(('reference', 'candidate'), METHODS):
            row = {'backbone': backbone, 'method': method}
            for name in ('macro', *CLASSES):
                values = [p[role]['macro_f1'] if name == 'macro'
                          else p[role]['classes'][name]['f1'] for p in selected]
                row[f'{name}_f1_mean'] = float(np.mean(values))
                row[f'{name}_f1_std'] = float(np.std(values))
            summary.append(row)
    return {'seeds': seeds, 'class_order': CLASSES, 'methods': METHODS,
            'all_checks_passed': True, 'pairs': pairs, 'summary': summary}


def write_outputs(result, output):
    output.mkdir(parents=True, exist_ok=True)
    (output / 'analysis.json').write_text(json.dumps(result, indent=2) + '\n')
    with (output / 'summary.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(result['summary'][0]))
        writer.writeheader()
        writer.writerows(result['summary'])
    lines = ['# E1 Polarity Error Analysis', '',
             'Saved clean test predictions only; no retraining, threshold fitting, or selection.',
             'Class order: negative (0), positive (1). Confusion rows = truth, columns = prediction.',
             'Metrics are trace-level; mean and population SD are computed over split seeds,',
             'not by pooling repeated test traces across splits.', '',
             '## Mean Class F1', '',
             '| Backbone | Method | Negative F1 | Positive F1 | Macro-F1 |',
             '| --- | --- | ---: | ---: | ---: |']
    for row in result['summary']:
        values = ' | '.join(f"{row[f'{c}_f1_mean']:.4f} +/- {row[f'{c}_f1_std']:.4f}"
                            for c in (*CLASSES, 'macro'))
        lines.append(f"| {row['backbone']} | {row['method']} | {values} |")
    lines += ['', '## Per-Split Confusion Matrices', '',
              '| Seed | Backbone | Matched concat | Seis3C | Macro-F1 delta |',
              '| --- | --- | --- | --- | ---: |']
    for pair in result['pairs']:
        lines.append(f"| {pair['seed']} | {pair['backbone']} | "
                     f"{pair['reference']['confusion_matrix']} | {pair['candidate']['confusion_matrix']} | "
                     f"{pair['delta_macro_f1']:+.4f} |")
    lines += ['', '## Protocol Checks', '',
              '- Sample IDs, labels and event groups align across all six models for each split.',
              '- PNW catalog polarity labels/event IDs match the saved test artifacts.',
              '- Recomputed macro and class F1 match the source per-split result JSONs.',
              '- Saved stage, task, class order, anchor, normalization, balanced training counts,',
              '  validation/test counts, learning rate and weight decay agree within each pair.',
              '- Training histories contain clean batches only; checkpoint epochs match maximum validation F1.',
              '- Earlier Sundial split/arrival/waveform audits passed for all seeds. These are reused,',
              '  not represented as newly repeated waveform checks.', '',
              '| Seed | Backbone | Trainable params (concat / Seis3C) | Gap (%) | Best epochs | Epochs used |',
              '| --- | --- | --- | ---: | --- | --- |']
    for pair in result['pairs']:
        p = pair['protocol']
        lines.append(f"| {pair['seed']} | {pair['backbone']} | {p['trainable_parameters']} | "
                     f"{p['parameter_gap_percent']:+.4f} | {p['best_epochs']} | {p['epochs_used']} |")
    lines += ['', '## Interpretation Scope', '',
              'The comparison changes representation readout and the adapter jointly. Sundial concat',
              'uses mean temporal tokens; Chronos-2 concat pools all encoder tokens (including special',
              'tokens), whereas Seis3C uses context tokens; Mantis-v2 concat uses the native global',
              'representation, whereas Seis3C uses temporal patch tokens. Both methods call the same',
              'per-component input preprocessing within each backbone.', '',
              'Saved metadata does not include every run argument (e.g. patience and batch size).',
              'The shared runner defaults are 30 epochs, patience 5, batch size 32, AdamW and',
              'cosine decay with warmup. Source-code defaults alone do not prove every historical',
              'run argument; training histories and stored fields are the direct evidence here.', '',
              'These descriptive errors do not isolate gating, attention, pooling, or resampling',
              'as a causal mechanism. No attention/gate visualization was computed.', '']
    (output / 'report.md').write_text('\n'.join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT / 'results/SEIS-E1/pnw/polarity')
    parser.add_argument('--seeds', nargs='+', type=int, default=[42, 123, 2024])
    parser.add_argument('--pnw-metadata', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error('Seeds must be unique')
    metadata = pd.read_csv(args.pnw_metadata, usecols=['event_id', 'trace_P_polarity'])
    result = analyze(args.root, args.seeds, metadata)
    result['metadata_source'] = str(args.pnw_metadata)
    write_outputs(result, args.output_dir)
    print(json.dumps(result['summary'], indent=2))


if __name__ == '__main__':
    main()
