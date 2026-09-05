#!/usr/bin/env python3
"""Audit the PNW polarity protocol and seed-42 E1 prediction alignment."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Mapping

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.pnw_lp import CLASS_NAMES, TASK_LABELS, PNWLPDataset  # noqa: E402
from src.data.seismic_protocol import choose_crop_start, shared_3c_rms  # noqa: E402
from src.evaluation.seismic_bootstrap import (  # noqa: E402
    PredictionArtifact,
    load_prediction_artifact,
)


SPLITS = ('train', 'val', 'test')
DEFAULT_METHODS = ('z_only', 'concat_matched', 'seis3c')


def _pairwise_overlaps(values_by_split: Mapping[str, set[str]]) -> dict:
    overlaps = {}
    for left_index, left in enumerate(SPLITS):
        for right in SPLITS[left_index + 1:]:
            shared = sorted(values_by_split[left].intersection(values_by_split[right]))
            overlaps[f'{left}__{right}'] = {
                'count': len(shared),
                'examples': shared[:10],
            }
    return overlaps


def audit_split_entries(entries_by_split: Mapping[str, object]) -> dict:
    """Check that sample and event assignments are disjoint across splits."""
    sample_sets = {}
    group_sets = {}
    split_counts = {}
    duplicate_samples = {}
    invalid_sources = {}
    missing_event_groups = {}

    for split in SPLITS:
        entries = entries_by_split[split]
        sample_ids = entries['source'].astype(str) + ':' + entries['sb_idx'].astype(str)
        sample_sets[split] = set(sample_ids)
        group_sets[split] = set(entries['group_key'].astype(str))
        duplicate_samples[split] = int(sample_ids.duplicated().sum())
        invalid_sources[split] = sorted(
            set(entries['source'].astype(str)).difference({'pnw'})
        )
        missing_event_groups[split] = int(
            entries['group_key'].astype(str).isin({'event:nan', 'event:<NA>', 'event:None'}).sum()
        )
        split_counts[split] = {
            'traces': int(len(entries)),
            'events': int(entries['group_key'].nunique()),
            'traces_by_class': {
                str(label): int(count)
                for label, count in entries['source_type'].value_counts().sort_index().items()
            },
            'events_by_class': {
                str(label): int(
                    entries.loc[entries['source_type'] == label, 'group_key'].nunique()
                )
                for label in sorted(entries['source_type'].unique())
            },
        }

    sample_overlaps = _pairwise_overlaps(sample_sets)
    group_overlaps = _pairwise_overlaps(group_sets)
    checks = {
        'sample_ids_unique_within_splits': all(value == 0 for value in duplicate_samples.values()),
        'sample_ids_disjoint_across_splits': all(
            item['count'] == 0 for item in sample_overlaps.values()
        ),
        'event_groups_disjoint_across_splits': all(
            item['count'] == 0 for item in group_overlaps.values()
        ),
        'pnw_only': all(not value for value in invalid_sources.values()),
        'event_ids_present': all(value == 0 for value in missing_event_groups.values()),
    }
    return {
        'checks': checks,
        'counts': split_counts,
        'duplicate_sample_ids': duplicate_samples,
        'invalid_sources': invalid_sources,
        'missing_event_groups': missing_event_groups,
        'sample_overlaps': sample_overlaps,
        'event_group_overlaps': group_overlaps,
    }


def audit_prediction_alignment(
    expected_sample_ids: np.ndarray,
    expected_group_keys: np.ndarray,
    expected_labels: np.ndarray,
    artifacts: Mapping[str, PredictionArtifact],
) -> dict:
    """Verify predictions have the exact unshuffled test-registry row order."""
    per_method = {}
    for method, artifact in artifacts.items():
        per_method[method] = {
            'n_samples': artifact.n_samples,
            'condition': artifact.condition,
            'sample_ids_exact': bool(np.array_equal(artifact.sample_ids, expected_sample_ids)),
            'group_keys_exact': bool(np.array_equal(artifact.group_keys, expected_group_keys)),
            'labels_exact': bool(np.array_equal(artifact.labels, expected_labels)),
            'two_class_logits': artifact.logits.shape == (len(expected_labels), 2),
            'finite_logits': bool(np.isfinite(artifact.logits).all()),
        }

    methods = list(artifacts)
    pairwise_exact = {}
    for left_index, left in enumerate(methods):
        for right in methods[left_index + 1:]:
            pairwise_exact[f'{left}__{right}'] = bool(
                np.array_equal(artifacts[left].sample_ids, artifacts[right].sample_ids)
                and np.array_equal(artifacts[left].group_keys, artifacts[right].group_keys)
                and np.array_equal(artifacts[left].labels, artifacts[right].labels)
            )

    return {
        'checks': {
            'all_methods_match_test_registry': all(
                all(
                    item[key]
                    for key in (
                        'sample_ids_exact',
                        'group_keys_exact',
                        'labels_exact',
                        'two_class_logits',
                        'finite_logits',
                    )
                )
                for item in per_method.values()
            ),
            'methods_are_pairwise_aligned': all(pairwise_exact.values()),
        },
        'per_method': per_method,
        'pairwise_exact': pairwise_exact,
    }


def _arrival_audit(dataset: PNWLPDataset) -> dict:
    metadata = dataset._sb_pnw.metadata
    source_indices = dataset._entries['sb_idx'].to_numpy(dtype=np.int64)
    arrivals = metadata.iloc[source_indices]['trace_P_arrival_sample'].to_numpy(dtype=float)
    fractions = []
    for arrival in arrivals:
        _, info = choose_crop_start(
            trace_samples=15001,
            window_samples=dataset.window_samples,
            mode='p_arrival',
            arrival_sample=arrival,
        )
        fractions.append(info['arrival_fraction'])
    fractions = np.asarray(fractions, dtype=np.float64)
    finite = np.isfinite(fractions)
    quarter_aligned = finite & np.isclose(fractions, 0.25, atol=1e-12)
    return {
        'n_traces': int(len(fractions)),
        'missing_p_arrivals': int((~finite).sum()),
        'quarter_aligned_traces': int(quarter_aligned.sum()),
        'non_quarter_traces': int((finite & ~quarter_aligned).sum()),
        'arrival_fraction_min': float(fractions[finite].min()) if finite.any() else None,
        'arrival_fraction_max': float(fractions[finite].max()) if finite.any() else None,
        'checks': {
            'p_arrivals_present': bool(finite.all()),
            'p_arrivals_fixed_at_quarter_window': bool(quarter_aligned.all()),
        },
    }


def _sample_waveforms(
    datasets: Mapping[str, PNWLPDataset],
    *,
    samples_per_class: int,
) -> dict:
    audited = []
    checks = {
        'shape_3_by_3000': True,
        'finite_waveforms': True,
        'nonconstant_waveforms': True,
        'registry_labels_match': True,
        'registry_ids_match': True,
        'loader_arrivals_at_quarter_window': True,
        'shared_rms_is_finite_and_unit_scale': True,
    }
    label_map = TASK_LABELS['polarity']

    for split, dataset in datasets.items():
        entries = dataset._entries
        for source_type in CLASS_NAMES['polarity']:
            candidates = np.flatnonzero(entries['source_type'].to_numpy() == source_type)
            if not len(candidates):
                checks['registry_labels_match'] = False
                continue
            positions = np.linspace(
                0,
                len(candidates) - 1,
                num=min(samples_per_class, len(candidates)),
                dtype=int,
            )
            for dataset_index in candidates[positions]:
                row = entries.iloc[int(dataset_index)]
                item = dataset[int(dataset_index)]
                signal = item['signal'].numpy()
                normalized = shared_3c_rms(signal)
                normalized_rms = float(np.sqrt(np.mean(normalized ** 2)))
                expected_id = f"{row['source']}:{int(row['sb_idx'])}"
                checks['shape_3_by_3000'] &= signal.shape == (3, 3000)
                checks['finite_waveforms'] &= bool(np.isfinite(signal).all())
                checks['nonconstant_waveforms'] &= bool(np.std(signal) > 0)
                checks['registry_labels_match'] &= item['label'] == label_map[source_type]
                checks['registry_ids_match'] &= (
                    item['meta']['sample_id'] == expected_id
                    and item['meta']['group_key'] == row['group_key']
                )
                checks['loader_arrivals_at_quarter_window'] &= bool(
                    np.isclose(item['meta']['arrival_fraction'], 0.25, atol=1e-12)
                )
                checks['shared_rms_is_finite_and_unit_scale'] &= bool(
                    np.isfinite(normalized).all()
                    and np.isclose(normalized_rms, 1.0, atol=1e-5)
                )
                audited.append({
                    'split': split,
                    'sample_id': expected_id,
                    'event_group': str(row['group_key']),
                    'source_type': str(source_type),
                    'label': int(item['label']),
                    'arrival_fraction': float(item['meta']['arrival_fraction']),
                    'raw_std': float(np.std(signal)),
                    'shared_rms_after_normalization': normalized_rms,
                })
    return {'checks': checks, 'n_samples': len(audited), 'samples': audited}


def _result_metadata_audit(
    result_root: Path,
    *,
    methods: tuple[str, ...],
    seed: int,
    expected_counts: Mapping[str, int],
) -> dict:
    expected = {
        'stage': 'e1',
        'task': 'polarity',
        'backbone': 'sundial',
        'seed': seed,
        'window_anchor': 'p_arrival',
        'normalization': 'shared_3c_rms_after_view_transform',
        'balance_train': True,
        'n_train': expected_counts['train_balanced'],
        'n_val': expected_counts['val'],
        'n_test': expected_counts['test'],
    }
    per_method = {}
    for method in methods:
        path = result_root / 'per_split' / f'{method}__seed{seed}.json'
        result = json.loads(path.read_text(encoding='utf-8'))
        mismatches = {
            key: {'expected': value, 'actual': result.get(key)}
            for key, value in expected.items()
            if result.get(key) != value
        }
        if result.get('method') != method:
            mismatches['method'] = {'expected': method, 'actual': result.get('method')}
        if result.get('class_names') != list(CLASS_NAMES['polarity']):
            mismatches['class_names'] = {
                'expected': list(CLASS_NAMES['polarity']),
                'actual': result.get('class_names'),
            }
        per_method[method] = {'path': str(path), 'mismatches': mismatches}
    return {
        'checks': {
            'all_result_metadata_matches_protocol': all(
                not item['mismatches'] for item in per_method.values()
            ),
        },
        'expected': expected,
        'per_method': per_method,
    }


def run_audit(
    *,
    result_root: Path,
    methods: tuple[str, ...],
    seed: int,
    samples_per_class: int,
) -> dict:
    common = {
        'task': 'polarity',
        'seed': seed,
        'window_anchor': 'p_arrival',
        'normalize': None,
        'balance': False,
    }
    datasets = {
        split: PNWLPDataset(split=split, **common)
        for split in SPLITS
    }
    entries_by_split = {split: dataset._entries for split, dataset in datasets.items()}
    split_audit = audit_split_entries(entries_by_split)

    train_counts = entries_by_split['train']['source_type'].value_counts()
    expected_counts = {
        'train_unbalanced': int(len(entries_by_split['train'])),
        'train_balanced': int(len(CLASS_NAMES['polarity']) * train_counts.min()),
        'val': int(len(entries_by_split['val'])),
        'test': int(len(entries_by_split['test'])),
    }

    test_entries = entries_by_split['test']
    expected_sample_ids = (
        test_entries['source'].astype(str) + ':' + test_entries['sb_idx'].astype(str)
    ).to_numpy(dtype=str)
    expected_group_keys = test_entries['group_key'].astype(str).to_numpy(dtype=str)
    expected_labels = test_entries['source_type'].map(TASK_LABELS['polarity']).to_numpy(
        dtype=np.int64
    )
    artifacts = {
        method: load_prediction_artifact(
            result_root / 'predictions' / f'{method}__seed{seed}' / 'clean.npz'
        )
        for method in methods
    }

    label_audit = {
        'expected_mapping': {'negative': 0, 'positive': 1},
        'actual_mapping': TASK_LABELS['polarity'],
        'expected_class_names': ['negative', 'positive'],
        'actual_class_names': list(CLASS_NAMES['polarity']),
    }
    label_audit['checks'] = {
        'mapping_is_negative_zero_positive_one': (
            label_audit['actual_mapping'] == label_audit['expected_mapping']
        ),
        'class_order_matches_mapping': (
            label_audit['actual_class_names'] == label_audit['expected_class_names']
        ),
    }

    sections = {
        'labels': label_audit,
        'splits': split_audit,
        'arrival_anchor': _arrival_audit(datasets['test']),
        'sampled_waveforms': _sample_waveforms(
            datasets,
            samples_per_class=samples_per_class,
        ),
        'prediction_alignment': audit_prediction_alignment(
            expected_sample_ids,
            expected_group_keys,
            expected_labels,
            artifacts,
        ),
        'result_metadata': _result_metadata_audit(
            result_root,
            methods=methods,
            seed=seed,
            expected_counts=expected_counts,
        ),
    }
    checks = {
        f'{section}.{name}': bool(value)
        for section, contents in sections.items()
        for name, value in contents['checks'].items()
    }
    return {
        'protocol': 'PNW positive/negative P-polarity classification',
        'seed': seed,
        'result_root': str(result_root),
        'methods': list(methods),
        'window': {
            'sampling_rate_hz': 100,
            'seconds': 30,
            'samples': 3000,
            'anchor': 'p_arrival',
        },
        'expected_counts': expected_counts,
        'passed': all(checks.values()),
        'checks': checks,
        **sections,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--result-root',
        type=Path,
        default=ROOT / 'results/SEIS-E1/pnw/polarity/mvp',
    )
    parser.add_argument('--methods', nargs='+', default=list(DEFAULT_METHODS))
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--samples-per-class', type=int, default=4)
    parser.add_argument('--output', type=Path, default=None)
    args = parser.parse_args()

    report = run_audit(
        result_root=args.result_root.resolve(),
        methods=tuple(args.methods),
        seed=args.seed,
        samples_per_class=args.samples_per_class,
    )
    rendered = json.dumps(report, indent=2)
    print(rendered)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + '\n', encoding='utf-8')
    if not report['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
