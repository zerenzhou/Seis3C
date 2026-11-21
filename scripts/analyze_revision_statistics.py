#!/usr/bin/env python3
"""Revision statistics recomputed from stored per-split results and predictions.

Addresses reviewer requests that need no new training:
  * R2-1(c): sample SD (ddof=1) instead of the population SD of historical summaries.
  * R2-1, R2-6: between-split SD and range of each paired difference, reported
    next to the method means (the bootstrap intervals are conditional on splits).
  * R2-7, R1-11: per-class precision/recall/F1, macro-AUROC, class balance and n
    per split, and per-split confusion matrices.

Reads results/SEIS-E1, SEIS-E2, SEIS-E3 (never writes them). Writes
results/SEIS-REV/analysis/{paired_differences,per_class_metrics,confusion_matrices}.{csv,json}.

Example:
    .venv/bin/python scripts/analyze_revision_statistics.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
SPLITS = (42, 123, 2024)
BACKBONES = {'sundial': 'mvp', 'chronos2': 'chronos2', 'mantis_v2': 'mantis_v2'}

E2_ABLATIONS = (
    'seis3c_no_component_id_robust',
    'seis3c_no_mask_aware_robust',
    'seis3c_no_rotation_task_loss_robust',
    'seis3c_no_js_robust',
    'seis3c_no_channel_mask_robust',
)


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding='utf-8'))


def _metric(record: dict, metric: str) -> float:
    if metric == 'clean_macro_f1':
        return float(record['test_clean']['macro_f1'])
    if metric == 'clean_macro_auroc':
        return float(record['test_clean']['macro_auroc'])
    if metric.startswith('e2_'):
        return float(record['test_e2']['summary'][metric[3:]])
    if metric == 'target_auroc':
        return float(record['target_test']['macro_auroc'])
    if metric == 'target_macro_f1':
        return float(record['target_test']['macro_f1'])
    raise KeyError(metric)


def _split_values(root: Path, method: str, metric: str) -> dict[int, float] | None:
    values = {}
    for split in SPLITS:
        path = root / 'per_split' / f'{method}__seed{split}.json'
        if not path.exists():
            return None
        values[split] = _metric(_load(path), metric)
    return values


def _summ(values) -> dict:
    array = np.asarray(list(values), dtype=np.float64)
    return {
        'mean': float(array.mean()),
        'sd_sample': float(array.std(ddof=1)),
        'sd_population': float(array.std(ddof=0)),
        'min': float(array.min()),
        'max': float(array.max()),
    }


def paired_rows() -> list[dict]:
    comparisons = []
    for task in ('event_type', 'polarity'):
        for backbone, sub in BACKBONES.items():
            root = ROOT / 'results' / 'SEIS-E1' / 'pnw' / task / sub
            for metric in ('clean_macro_f1', 'clean_macro_auroc'):
                comparisons.append(('E1', task, backbone, root, 'seis3c', 'concat_matched', metric))
            if task == 'polarity' and backbone == 'sundial':
                comparisons.append(('E1', task, backbone, root, 'seis3c', 'xresnet_sup', 'clean_macro_f1'))
    for backbone, sub in BACKBONES.items():
        root = ROOT / 'results' / 'SEIS-E2' / 'pnw' / 'event_type' / sub
        for metric in ('e2_f1_robust', 'clean_macro_f1', 'e2_worst_condition_macro_f1'):
            comparisons.append(('E2', 'event_type', backbone, root, 'seis3c_robust', 'concat_matched_robust', metric))
    root = ROOT / 'results' / 'SEIS-E2' / 'pnw' / 'event_type' / 'mvp'
    for metric in ('e2_f1_robust', 'clean_macro_f1', 'e2_worst_condition_macro_f1'):
        comparisons.append(('E2', 'event_type', 'sundial', root, 'seis3c_robust', 'seis3c', metric))
        comparisons.append(('E2', 'event_type', 'sundial', root, 'concat_matched_robust', 'concat', metric))
        for ablation in E2_ABLATIONS:
            comparisons.append(('E2-ablation', 'event_type', 'sundial', root, 'seis3c_robust', ablation, metric))
    for direction in ('stead_to_pnw', 'pnw_to_stead'):
        root = ROOT / 'results' / 'SEIS-E3' / direction / 'mvp'
        for metric in ('target_auroc', 'target_macro_f1'):
            comparisons.append(('E3', direction, 'sundial', root, 'seis3c_robust', 'concat_matched_robust', metric))

    rows = []
    for stage, task, backbone, root, candidate, reference, metric in comparisons:
        cand = _split_values(root, candidate, metric)
        ref = _split_values(root, reference, metric)
        if cand is None or ref is None:
            continue
        diffs = [cand[s] - ref[s] for s in SPLITS]
        c, r, d = _summ(cand.values()), _summ(ref.values()), _summ(diffs)
        rows.append({
            'stage': stage, 'task': task, 'backbone': backbone, 'metric': metric,
            'candidate': candidate, 'reference': reference,
            'candidate_mean': c['mean'], 'candidate_sd': c['sd_sample'],
            'reference_mean': r['mean'], 'reference_sd': r['sd_sample'],
            'diff_mean': d['mean'], 'diff_sd_between_splits': d['sd_sample'],
            'diff_min': d['min'], 'diff_max': d['max'],
            'n_splits_positive': int(sum(x > 0 for x in diffs)),
            **{f'diff_split{s}': diffs[i] for i, s in enumerate(SPLITS)},
        })
    return rows


def _prediction_paths():
    for task in ('event_type', 'polarity'):
        for backbone, sub in BACKBONES.items():
            root = ROOT / 'results' / 'SEIS-E1' / 'pnw' / task / sub
            for method in ('concat_matched', 'seis3c', 'xresnet_sup'):
                yield 'E1', task, backbone, method, root
    rev = ROOT / 'results' / 'SEIS-REV'
    for task in ('event_type', 'polarity'):
        for backbone in BACKBONES:
            yield 'E1', task, backbone, 'token_concat_matched', rev / 'E1-token-concat' / task / backbone
    for backbone, sub in BACKBONES.items():
        root = ROOT / 'results' / 'SEIS-E2' / 'pnw' / 'event_type' / sub
        for method in ('concat_matched_robust', 'seis3c_robust'):
            yield 'E2', 'event_type', backbone, method, root
        yield ('E2', 'event_type', backbone, 'token_concat_matched_robust',
               rev / 'E2-token-concat' / 'event_type' / backbone)


def per_class_rows() -> tuple[list[dict], list[dict]]:
    metric_rows, matrix_rows = [], []
    for stage, task, backbone, method, root in _prediction_paths():
        for split in SPLITS:
            path = root / 'predictions' / f'{method}__seed{split}' / 'clean.npz'
            result_path = root / 'per_split' / f'{method}__seed{split}.json'
            if not path.exists() or not result_path.exists():
                continue
            names = _load(result_path).get('class_names') or ['class0', 'class1']
            with np.load(path, allow_pickle=False) as arrays:
                logits = arrays['logits'].astype(np.float64)
                labels = arrays['labels']
            predicted = logits.argmax(axis=1)
            shifted = logits - logits.max(axis=1, keepdims=True)
            probs = np.exp(shifted) / np.exp(shifted).sum(axis=1, keepdims=True)
            precision, recall, f1, support = precision_recall_fscore_support(
                labels, predicted, labels=[0, 1], zero_division=0,
            )
            auroc = roc_auc_score(labels, probs[:, 1])
            matrix = confusion_matrix(labels, predicted, labels=[0, 1])
            base = {'stage': stage, 'task': task, 'backbone': backbone, 'method': method, 'split': split,
                    'n': int(len(labels)), 'macro_f1': float(f1.mean()), 'macro_auroc': float(auroc)}
            for index, name in enumerate(names):
                base[f'{name}_n'] = int(support[index])
                base[f'{name}_precision'] = float(precision[index])
                base[f'{name}_recall'] = float(recall[index])
                base[f'{name}_f1'] = float(f1[index])
            metric_rows.append(base)
            matrix_rows.append({
                'stage': stage, 'task': task, 'backbone': backbone, 'method': method, 'split': split,
                'class_names': list(names),
                'rows_true_cols_pred': matrix.tolist(),
            })
    return metric_rows, matrix_rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'results' / 'SEIS-REV' / 'analysis')
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    paired = pd.DataFrame(paired_rows())
    paired.to_csv(args.output_dir / 'paired_differences.csv', index=False)
    metrics, matrices = per_class_rows()
    metric_frame = pd.DataFrame(metrics)
    metric_frame.to_csv(args.output_dir / 'per_class_metrics.csv', index=False)
    (args.output_dir / 'confusion_matrices.json').write_text(json.dumps(matrices, indent=1) + '\n', encoding='utf-8')

    numeric = [c for c in metric_frame.columns if c not in ('stage', 'task', 'backbone', 'method', 'split')]
    summary = metric_frame.groupby(['stage', 'task', 'backbone', 'method'])[numeric].agg(['mean', lambda v: v.std(ddof=1)])
    summary.columns = [f'{a}_{"mean" if b == "mean" else "sd"}' for a, b in summary.columns]
    summary.reset_index().to_csv(args.output_dir / 'per_class_metrics_summary.csv', index=False)
    print(f'[done] {len(paired)} paired comparisons, {len(metric_frame)} per-split metric rows -> {args.output_dir}')


if __name__ == '__main__':
    main()
