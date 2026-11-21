#!/usr/bin/env python3
"""Describe paired E2 condition/class errors from saved predictions, without training."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.seismic_bootstrap import (  # noqa: E402
    E2_NONZERO_ROTATIONS,
    E2_REQUIRED_CONDITIONS,
    align_prediction_artifacts,
    load_prediction_artifact,
)

CLASSES = ('earthquake', 'explosion')
FAMILIES = {
    'rotation': E2_NONZERO_ROTATIONS,
    'missing_1h': ('drop_n', 'drop_e'),
    'missing_z': ('drop_z',),
    'z_only': ('z_only',),
}


def describe_pair(reference, candidate, *, class_names=CLASSES):
    reference, candidate = align_prediction_artifacts(reference, candidate)
    if (len(class_names) != 2 or len(set(class_names)) != 2
            or reference.logits.shape[1] != 2 or not np.isin(reference.labels, [0, 1]).all()):
        raise ValueError('This analysis requires binary predictions and two distinct class names')
    labels = reference.labels
    predictions = [artifact.logits.argmax(axis=1) for artifact in (reference, candidate)]
    scores = []
    for predicted in predictions:
        precision, recall, f1, support = precision_recall_fscore_support(
            labels, predicted, labels=[0, 1], zero_division=0,
        )
        scores.append({
            'macro_f1': float(f1.mean()),
            'confusion_matrix': confusion_matrix(labels, predicted, labels=[0, 1]).tolist(),
            'classes': {
                name: {'precision': float(precision[k]), 'recall': float(recall[k]),
                       'f1': float(f1[k]), 'support': int(support[k])}
                for k, name in enumerate(class_names)
            },
        })
    ref_correct = predictions[0] == labels
    cand_correct = predictions[1] == labels
    changes = {}
    for k, name in enumerate(class_names):
        mask = labels == k
        changes[name] = {
            'corrected': int((mask & ~ref_correct & cand_correct).sum()),
            'new_errors': int((mask & ref_correct & ~cand_correct).sum()),
            'both_wrong': int((mask & ~ref_correct & ~cand_correct).sum()),
            'n_events': int(np.unique(reference.group_keys[mask]).size),
        }
    return {'reference': scores[0], 'candidate': scores[1], 'paired_changes': changes,
            'delta_macro_f1': scores[1]['macro_f1'] - scores[0]['macro_f1']}


def family_effects(conditions):
    effects = {}
    for name, members in FAMILIES.items():
        reference = float(np.mean([conditions[c]['reference']['macro_f1'] for c in members]))
        candidate = float(np.mean([conditions[c]['candidate']['macro_f1'] for c in members]))
        effects[name] = {'reference': reference, 'candidate': candidate,
                         'delta': candidate - reference}
    effects['robust_average'] = {
        key: float(np.mean([effects[name][key] for name in FAMILIES]))
        for key in ('reference', 'candidate', 'delta')
    }
    return effects


def align_pnw_metadata(artifact, metadata):
    ids = pd.Series(artifact.sample_ids)
    if not ids.str.fullmatch(r'pnw:\d+').all():
        raise ValueError('Metadata analysis requires pnw:<row> sample IDs')
    indices = ids.str.split(':').str[1].astype(int).to_numpy()
    selected = metadata.iloc[indices].reset_index(drop=True).copy()
    if not np.array_equal('event:' + selected['event_id'].astype(str).to_numpy(), artifact.group_keys):
        raise ValueError('PNW metadata event IDs do not match saved predictions')
    labels = selected['source_type'].map({'earthquake': 0, 'explosion': 1}).to_numpy()
    if not np.array_equal(labels, artifact.labels):
        raise ValueError('PNW metadata classes do not match saved predictions')
    return selected


def metadata_errors(root, reference, candidate, seed, metadata):
    ref, cand = [load_prediction_artifact(root / 'predictions' / f'{m}__seed{seed}' / 'clean.npz')
                 for m in (reference, candidate)]
    ref, cand = align_prediction_artifacts(ref, cand)
    frame = align_pnw_metadata(ref, metadata)
    frame['station'] = (frame['station_network_code'].fillna('unknown').astype(str) + '.'
                        + frame['station_code'].fillna('unknown').astype(str))
    # Catalog component SNRs describe original records, not the transformed 30-s windows.
    snr = frame['trace_snr_db'].astype(str).str.split('|', expand=True).apply(pd.to_numeric, errors='coerce')
    frame['snr_median_db'] = snr.median(axis=1)
    frame['snr_bin'] = pd.cut(frame['snr_median_db'], [-np.inf, 0, 10, 20, np.inf],
                              labels=['<0', '0-10', '10-20', '>=20'], right=False).astype('string').fillna('missing')
    ref_wrong = ref.logits.argmax(axis=1) != ref.labels
    cand_wrong = cand.logits.argmax(axis=1) != cand.labels
    frame['reference_errors'] = ref_wrong.astype(int)
    frame['candidate_errors'] = cand_wrong.astype(int)
    frame['corrected'] = (ref_wrong & ~cand_wrong).astype(int)
    frame['new_errors'] = (~ref_wrong & cand_wrong).astype(int)
    rows = []
    for field in ('station', 'snr_bin'):
        for (group, label), subset in frame.groupby([field, 'source_type'], sort=True):
            n = len(subset)
            row = {'seed': seed, 'condition': 'clean', 'field': field, 'group': str(group),
                   'class': label, 'n_traces': n, 'n_events': int(subset['event_id'].nunique())}
            row.update({key: int(subset[key].sum()) for key in
                        ('reference_errors', 'candidate_errors', 'corrected', 'new_errors')})
            row['net_extra_errors'] = row['candidate_errors'] - row['reference_errors']
            row['error_rate_delta'] = row['net_extra_errors'] / n
            rows.append(row)
    profile = {'explosion_fraction': float((ref.labels == 1).mean()),
               'n_stations': int(frame['station'].nunique()), 'classes': {}}
    for label, subset in frame.groupby('source_type'):
        valid = subset['snr_median_db'].dropna()
        profile['classes'][label] = {
            'n_traces': len(subset), 'n_missing_snr': int(subset['snr_median_db'].isna().sum()),
            'catalog_median_snr_db': float(valid.median()) if len(valid) else None,
        }
    return profile, rows


def analyze_split(root, reference, candidate, seed):
    methods = (reference, candidate)
    records = [json.loads((root / 'per_split' / f'{m}__seed{seed}.json').read_text())
               for m in methods]
    for record in records:
        if record['task'] != 'event_type' or tuple(record['class_names']) != CLASSES:
            raise ValueError('Result task/class mapping does not match event_type')
    clean = load_prediction_artifact(root / 'predictions' / f'{reference}__seed{seed}' / 'clean.npz')
    conditions = {}
    sources = []
    for condition in E2_REQUIRED_CONDITIONS:
        artifacts = []
        for method in methods:
            path = root / 'predictions' / f'{method}__seed{seed}' / f'{condition}.npz'
            artifact = load_prediction_artifact(path)
            if artifact.condition != condition:
                raise ValueError(f'{path}: condition metadata mismatch')
            _, artifact = align_prediction_artifacts(clean, artifact)
            artifacts.append(artifact)
            sources.append(str(path))
        conditions[condition] = describe_pair(*artifacts)
    families = family_effects(conditions)
    # Reconstruct published aggregation, not a pooled score across repeated views.
    for role, record in zip(('reference', 'candidate'), records):
        np.testing.assert_allclose(conditions['clean'][role]['macro_f1'],
                                   record['test_clean']['macro_f1'], rtol=0, atol=1e-10)
        np.testing.assert_allclose(families['robust_average'][role],
                                   record['test_e2']['summary']['f1_robust'], rtol=0, atol=1e-10)
    return {'seed': seed, 'n_traces': clean.n_samples,
            'n_events': int(np.unique(clean.group_keys).size),
            'conditions': conditions, 'families': families,
            'source_artifacts': sources, 'stored_summary_verified': True}


def write_report(result, path):
    lines = ['# E2 Split Error Analysis', '',
             f"Reference: `{result['reference']}`; candidate: `{result['candidate']}`.", '',
             'Exploratory description of fixed test predictions; no retraining or model selection.',
             'Scores and confusion matrices are trace-level; repeated views are not independent samples.',
             'Rows in confusion matrices are true classes, columns predicted classes: earthquake, explosion.',
             'Robust average gives equal weight to rotation, missing-1H, missing-Z, and Z-only.',
             'Rotation averages 11 nonzero angles; missing-1H averages missing N and missing E.',
             'All paired IDs, labels, and event groups were checked across models and conditions.',
             'Recomputed clean and robust-average F1 match the saved per-split summaries.', '',
             '## Condition Effects', '',
             '| Split | Clean delta | Rotation delta | Missing-1H delta | Missing-Z delta | Z-only delta | Robust delta |',
             '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for split in result['splits']:
        values = [split['conditions']['clean']['delta_macro_f1']]
        values.extend(split['families'][name]['delta'] for name in (*FAMILIES, 'robust_average'))
        lines.append(f"| {split['seed']} | " + ' | '.join(f'{v:+.4f}' for v in values) + ' |')
    for split in result['splits']:
        lines.extend(['', f"## Split {split['seed']}", '',
                      f"{split['n_traces']} traces; {split['n_events']} event groups.", '',
                      '| Condition | Class | Traces | Reference F1 | Candidate F1 | Delta | Corrected | New errors |',
                      '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |'])
        for condition, pair in split['conditions'].items():
            for name in CLASSES:
                ref = pair['reference']['classes'][name]
                cand = pair['candidate']['classes'][name]
                changes = pair['paired_changes'][name]
                lines.append(f"| {condition} | {name} | {ref['support']} | {ref['f1']:.4f} | "
                             f"{cand['f1']:.4f} | {cand['f1'] - ref['f1']:+.4f} | "
                             f"{changes['corrected']} | {changes['new_errors']} |")
    if 'metadata_source' in result:
        lines.extend(['', '## Limited Metadata Check', '', result['metadata_scope'], '',
                      f"Source: `{result['metadata_source']}`; event IDs and labels verified against predictions.",
                      'Station and SNR group errors are saved in `metadata_errors.csv`.', '',
                      '| Split | Explosion fraction | Stations | Earthquake median SNR (dB) | Explosion median SNR (dB) |',
                      '| --- | ---: | ---: | ---: | ---: |'])
        for split in result['splits']:
            profile = split['metadata_profile']
            snrs = [profile['classes'][name]['catalog_median_snr_db'] for name in CLASSES]
            snr_text = ' | '.join('n/a' if value is None else f'{value:.3f}' for value in snrs)
            lines.append(f"| {split['seed']} | {profile['explosion_fraction']:.4f} | "
                         f"{profile['n_stations']} | {snr_text} |")
    lines.extend(['', '## Interpretation Limits', '',
                  'Class F1 combines precision and recall: extra earthquake false positives can lower explosion F1.',
                  'These results localize observed errors; they do not identify causal mechanisms or separate',
                  'data-split effects from optimization randomness. No new significance tests are performed.', ''])
    path.write_text('\n'.join(lines), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results_root', type=Path)
    parser.add_argument('--reference', default='concat_matched_robust')
    parser.add_argument('--candidate', default='seis3c_robust')
    parser.add_argument('--seeds', nargs='+', type=int, default=[42, 123, 2024])
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--pnw-metadata', type=Path, default=None)
    args = parser.parse_args()
    result = {'reference': args.reference, 'candidate': args.candidate,
              'exploratory': True, 'splits': [
                  analyze_split(args.results_root, args.reference, args.candidate, seed)
                  for seed in args.seeds]}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.pnw_metadata:
        metadata = pd.read_csv(args.pnw_metadata, low_memory=False)
        metadata_rows = []
        for split in result['splits']:
            profile, group_rows = metadata_errors(args.results_root, args.reference,
                                                  args.candidate, split['seed'], metadata)
            split['metadata_profile'] = profile
            metadata_rows.extend(group_rows)
        result['metadata_source'] = str(args.pnw_metadata)
        result['metadata_scope'] = ('Exploratory clean-condition errors by station and catalog SNR; '
                                    'SNR is the median of available original-record components, '
                                    'not recomputed for cropped or transformed windows. '
                                    'All groups retained, including small groups; no causal inference.')
        with (args.output_dir / 'metadata_errors.csv').open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(metadata_rows[0]))
            writer.writeheader()
            writer.writerows(metadata_rows)
    (args.output_dir / 'analysis.json').write_text(json.dumps(result, indent=2) + '\n')
    rows = []
    for split in result['splits']:
        for condition, pair in split['conditions'].items():
            for name in CLASSES:
                row = {'seed': split['seed'], 'condition': condition, 'class': name}
                for role in ('reference', 'candidate'):
                    row.update({f'{role}_{k}': v for k, v in pair[role]['classes'][name].items()})
                row.update(pair['paired_changes'][name])
                rows.append(row)
    with (args.output_dir / 'class_errors.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_report(result, args.output_dir / 'report.md')
    print(f"[done] {len(result['splits'])} splits verified; output={args.output_dir}")


if __name__ == '__main__':
    main()
