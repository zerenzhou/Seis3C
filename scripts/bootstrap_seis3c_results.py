#!/usr/bin/env python3
"""Compute paired event-cluster confidence intervals from saved predictions."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.seismic_bootstrap import (  # noqa: E402
    SUPPORTED_METRICS,
    load_prediction_artifact,
    paired_e2_cluster_bootstrap,
    paired_event_cluster_bootstrap,
)


def _prediction_dir(root: Path, method: str, seed: int) -> Path:
    return root / 'predictions' / f'{method}__seed{seed}'


def _single_condition_comparison(args, seed: int, condition: str) -> dict:
    reference_path = _prediction_dir(args.reference_root, args.reference, seed) / f'{condition}.npz'
    candidate_path = _prediction_dir(args.candidate_root, args.candidate, seed) / f'{condition}.npz'
    result = paired_event_cluster_bootstrap(
        load_prediction_artifact(reference_path),
        load_prediction_artifact(candidate_path),
        metric=args.metric,
        n_resamples=args.n_resamples,
        confidence=args.confidence,
        seed=args.bootstrap_seed + seed,
        return_effect_samples=True,
    )
    return {
        'split_seed': int(seed),
        'condition': condition,
        'reference_artifact': str(reference_path),
        'candidate_artifact': str(candidate_path),
        **result,
    }


def _e2_comparison(args, seed: int) -> dict:
    reference_dir = _prediction_dir(args.reference_root, args.reference, seed)
    candidate_dir = _prediction_dir(args.candidate_root, args.candidate, seed)
    result = paired_e2_cluster_bootstrap(
        reference_dir,
        candidate_dir,
        n_resamples=args.n_resamples,
        confidence=args.confidence,
        seed=args.bootstrap_seed + seed,
    )
    return {
        'split_seed': int(seed),
        'reference_prediction_dir': str(reference_dir),
        'candidate_prediction_dir': str(candidate_dir),
        **result,
    }


def _effect_across_splits(effects: list[dict]) -> dict:
    points = np.asarray([effect['point_effect'] for effect in effects], dtype=np.float64)
    summary = {
        'n_splits': int(len(points)),
        'point_effect_mean': float(points.mean()),
        'point_effect_std': float(points.std()),
        'n_positive_effects': int((points > 0).sum()),
        'n_ci_excludes_zero_positive': int(sum(
            effect['ci_low'] > 0 for effect in effects
        )),
        'n_ci_excludes_zero_negative': int(sum(
            effect['ci_high'] < 0 for effect in effects
        )),
    }
    sample_sets = [effect.get('_effect_samples') for effect in effects]
    if all(samples is not None for samples in sample_sets):
        mean_effect_samples = np.stack(sample_sets, axis=0).mean(axis=0)
        confidence = float(effects[0]['confidence'])
        alpha = 1.0 - confidence
        ci_low, ci_high = np.quantile(
            mean_effect_samples,
            [alpha / 2, 1 - alpha / 2],
        )
        summary.update({
            'ci_low': float(ci_low),
            'ci_high': float(ci_high),
            'confidence': confidence,
            'n_valid_resamples': int(len(mean_effect_samples)),
            'probability_effect_gt_zero': float(np.mean(mean_effect_samples > 0)),
            'ci_excludes_zero': bool(ci_low > 0 or ci_high < 0),
            'aggregation': 'mean_of_paired_event_bootstrap_effects_across_fixed_splits',
        })
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results_root', type=Path)
    parser.add_argument(
        '--reference-root',
        type=Path,
        default=None,
        help='Result root containing reference predictions (defaults to results_root)',
    )
    parser.add_argument(
        '--candidate-root',
        type=Path,
        default=None,
        help='Result root containing candidate predictions (defaults to results_root)',
    )
    parser.add_argument('--reference', required=True)
    parser.add_argument('--candidate', required=True)
    parser.add_argument('--seeds', nargs='+', type=int, default=[42, 123, 2024])
    parser.add_argument('--conditions', nargs='+', default=['clean'])
    parser.add_argument('--metric', choices=SUPPORTED_METRICS, default='macro_f1')
    parser.add_argument('--e2-composite', action='store_true')
    parser.add_argument('--n-resamples', type=int, default=2000)
    parser.add_argument('--confidence', type=float, default=0.95)
    parser.add_argument('--bootstrap-seed', type=int, default=10_000)
    parser.add_argument('--output', type=Path, default=None)
    args = parser.parse_args()
    args.reference_root = args.reference_root or args.results_root
    args.candidate_root = args.candidate_root or args.results_root

    if args.e2_composite:
        comparisons = [_e2_comparison(args, seed) for seed in args.seeds]
        mode = 'e2_composite'
        across_split_summary = {
            effect_name: _effect_across_splits([
                comparison['effects'][effect_name] for comparison in comparisons
            ])
            for effect_name in ('f1_robust', 'drop_reduction', 'clean_macro_f1')
        }
    else:
        comparisons = [
            _single_condition_comparison(args, seed, condition)
            for condition in args.conditions
            for seed in args.seeds
        ]
        mode = 'single_condition'
        across_split_summary = {
            condition: _effect_across_splits([
                comparison
                for comparison in comparisons
                if comparison['condition'] == condition
            ])
            for condition in args.conditions
        }

    for comparison in comparisons:
        comparison.pop('_effect_samples', None)

    report = {
        'mode': mode,
        'reference': args.reference,
        'candidate': args.candidate,
        'metric': args.metric if not args.e2_composite else 'macro_f1',
        'split_seeds': [int(seed) for seed in args.seeds],
        'n_resamples': int(args.n_resamples),
        'confidence': float(args.confidence),
        'across_split_summary': across_split_summary,
        'comparisons': comparisons,
    }
    output = args.output
    if output is None:
        tag = 'e2' if args.e2_composite else '-'.join(args.conditions)
        output = (
            args.results_root
            / 'bootstrap'
            / f'{args.candidate}_vs_{args.reference}__{tag}.json'
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')

    print(f'[bootstrap] {args.candidate} vs {args.reference} -> {output}')
    for comparison in comparisons:
        if args.e2_composite:
            effect = comparison['effects']['f1_robust']
            label = 'F1_robust'
        else:
            effect = comparison
            label = f"{comparison['condition']} {comparison['metric']}"
        print(
            f"  seed={comparison['split_seed']} {label}: "
            f"effect={effect['point_effect']:+.4f} "
            f"{100 * args.confidence:g}% CI="
            f"[{effect['ci_low']:+.4f}, {effect['ci_high']:+.4f}]"
        )


if __name__ == '__main__':
    main()
