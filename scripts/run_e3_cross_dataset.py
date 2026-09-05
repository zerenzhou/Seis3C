#!/usr/bin/env python3
"""Run leakage-controlled E3 cross-dataset seismic transfer experiments."""
from __future__ import annotations

import argparse
import csv
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_e1_e2_seis3c import (  # noqa: E402
    METHODS,
    _build_model,
    _make_loader,
    _subsample,
)
from src.data.pnw_lp import PNWLPDataset  # noqa: E402
from src.data.stead_lp import STEADLPDataset  # noqa: E402
from src.finetune.seismic_classify import (  # noqa: E402
    binary_threshold_metrics,
    predict_condition_records,
    save_prediction_artifact,
    select_binary_macro_f1_threshold,
    train_seismic_classifier,
)
from src.utils.seed import set_seed  # noqa: E402


E3_METHODS = ('concat_matched_robust', 'seis3c_robust')
CLASS_NAMES = ('noise', 'earthquake')


def _build_dataset(
    dataset_name: str,
    split: str,
    *,
    seed: int,
    balance: bool,
):
    common = {
        'task': 'detection',
        'split': split,
        'seed': int(seed),
        'window_anchor': 'random_onset',
        'balance': bool(balance),
        # Training/evaluation applies shared RMS after any robust view transform.
        'normalize': None,
    }
    if dataset_name == 'pnw':
        return PNWLPDataset(**common)
    if dataset_name == 'stead':
        return STEADLPDataset(split_strategy='event_group', **common)
    raise ValueError(f'unsupported E3 dataset: {dataset_name}')


def _prediction_metrics(output, threshold: float) -> dict:
    return binary_threshold_metrics(
        output.logits,
        output.labels,
        threshold=threshold,
    )


def _run_one(args, method: str, seed: int, output_root: Path) -> dict | None:
    result_path = output_root / 'per_split' / f'{method}__seed{seed}.json'
    checkpoint_path = output_root / 'checkpoints' / f'{method}__seed{seed}.pt'
    prediction_dir = output_root / 'predictions' / f'{method}__seed{seed}'
    expected_predictions = [
        prediction_dir / f'{args.source}_validation.npz',
        prediction_dir / f'{args.source}_test.npz',
        prediction_dir / f'{args.target}_test.npz',
    ]
    complete = (
        result_path.exists()
        and checkpoint_path.exists()
        and all(path.exists() for path in expected_predictions)
    )
    if complete and not args.overwrite:
        print(f'[skip] existing result: {result_path}')
        return None

    set_seed(seed)
    source_train = _subsample(
        _build_dataset(args.source, 'train', seed=seed, balance=True),
        args.source_train_budget,
        seed + 11,
    )
    source_val = _subsample(
        _build_dataset(args.source, 'val', seed=seed, balance=False),
        args.source_val_budget,
        seed + 17,
    )
    source_test = _subsample(
        _build_dataset(args.source, 'test', seed=seed, balance=False),
        args.source_test_budget,
        seed + 23,
    )
    pin_memory = str(args.device).startswith('cuda')
    train_loader = _make_loader(
        source_train,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        seed=seed,
        pin_memory=pin_memory,
    )
    val_loader = _make_loader(
        source_val,
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        seed=seed + 1,
        pin_memory=pin_memory,
    )
    source_test_loader = _make_loader(
        source_test,
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        seed=seed + 2,
        pin_memory=pin_memory,
    )

    model = _build_model(args, method, num_classes=2)
    method_config = METHODS[method]
    architecture = method_config['architecture']
    lambda_js = (
        args.lambda_js
        if method_config['lambda_js'] is None
        else method_config['lambda_js']
    )
    use_bf16 = (
        not args.no_bf16
        and (architecture != 'xresnet' or args.xresnet_bf16)
    )
    print(
        f'[run] E3 {args.source}->{args.target} backbone={args.backbone} '
        f'method={method} seed={seed} source train/val/test='
        f'{len(source_train)}/{len(source_val)}/{len(source_test)}'
    )
    training = train_seismic_classifier(
        model,
        train_loader,
        val_loader,
        source_test_loader,
        device=args.device,
        training_mode=method_config['training_mode'],
        lambda_js=lambda_js,
        rotation_probability=args.rotation_probability,
        lr=args.lr,
        weight_decay=args.weight_decay,
        epochs=args.epochs,
        patience=args.patience,
        warmup_steps=args.warmup_steps,
        grad_clip=args.grad_clip,
        use_bf16=use_bf16,
        seed=seed,
        evaluate_robustness=False,
        checkpoint_path=checkpoint_path,
        prediction_dir=None,
        verbose=True,
    )

    # Threshold selection is sealed before the target dataset is constructed.
    source_val_output = predict_condition_records(
        model,
        val_loader,
        device=args.device,
        condition='clean',
        use_bf16=use_bf16,
    )
    threshold_selection = select_binary_macro_f1_threshold(
        source_val_output.logits,
        source_val_output.labels,
    )
    threshold = threshold_selection['threshold']
    source_test_output = predict_condition_records(
        model,
        source_test_loader,
        device=args.device,
        condition='clean',
        use_bf16=use_bf16,
    )

    target_test = _subsample(
        _build_dataset(args.target, 'test', seed=seed, balance=False),
        args.target_test_budget,
        seed + 29,
    )
    target_test_loader = _make_loader(
        target_test,
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        seed=seed + 3,
        pin_memory=pin_memory,
    )
    target_start = time.time()
    target_test_output = predict_condition_records(
        model,
        target_test_loader,
        device=args.device,
        condition='clean',
        use_bf16=use_bf16,
    )
    target_seconds = time.time() - target_start

    source_validation_metrics = _prediction_metrics(source_val_output, threshold)
    source_test_metrics = _prediction_metrics(source_test_output, threshold)
    target_test_metrics = _prediction_metrics(target_test_output, threshold)
    prediction_dir.mkdir(parents=True, exist_ok=True)
    for output, name in (
        (source_val_output, f'{args.source}_validation'),
        (source_test_output, f'{args.source}_test'),
        (target_test_output, f'{args.target}_test'),
    ):
        save_prediction_artifact(
            output,
            prediction_dir / f'{name}.npz',
            condition=name,
        )

    result = {
        'stage': 'e3',
        'protocol': 'harmonized_random_onset_strict_earthquake_vs_noise',
        'direction': f'{args.source}_to_{args.target}',
        'source_dataset': args.source,
        'target_dataset': args.target,
        'target_labels_used_for_selection': False,
        'method': method,
        'backbone': args.backbone,
        'seed': int(seed),
        'class_names': list(CLASS_NAMES),
        'window_anchor': 'random_onset',
        'onset_fraction_range': [0.05, 0.10],
        'normalization': 'shared_3c_rms_after_view_transform',
        'source_split_strategy': 'event_group',
        'target_split_strategy': 'event_group',
        'source_train_balanced': True,
        'source_train_budget': args.source_train_budget,
        'source_val_budget': args.source_val_budget,
        'source_test_budget': args.source_test_budget,
        'target_test_budget': args.target_test_budget,
        'n_source_train': int(len(source_train)),
        'n_source_val': int(len(source_val)),
        'n_source_test': int(len(source_test)),
        'n_target_test': int(len(target_test)),
        'threshold_selection': threshold_selection,
        'source_validation': source_validation_metrics,
        'source_test': source_test_metrics,
        'target_test': target_test_metrics,
        'transfer': {
            'auroc_absolute_drop': float(
                source_test_metrics['macro_auroc'] - target_test_metrics['macro_auroc']
            ),
            'macro_f1_absolute_drop': float(
                source_test_metrics['macro_f1'] - target_test_metrics['macro_f1']
            ),
        },
        'training': training,
        'target_evaluation_seconds': float(target_seconds),
        'n_trainable': int(training['n_trainable']),
        'checkpoint': str(checkpoint_path),
        'prediction_dir': str(prediction_dir),
    }
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(
        f'[done] {method} seed={seed} source_auc='
        f"{source_test_metrics['macro_auroc']:.4f} target_auc="
        f"{target_test_metrics['macro_auroc']:.4f} -> {result_path}"
    )
    del model
    gc.collect()
    if str(args.device).startswith('cuda'):
        torch.cuda.empty_cache()
    return result


def _aggregate(output_root: Path) -> None:
    grouped = {}
    directions = set()
    backbones = set()
    for path in (output_root / 'per_split').glob('*__seed*.json'):
        record = json.loads(path.read_text(encoding='utf-8'))
        directions.add(record['direction'])
        backbones.add(record['backbone'])
        grouped.setdefault(record['method'], []).append(record)
    if len(directions) > 1 or len(backbones) > 1:
        raise RuntimeError(
            'E3 output directory mixes experiment protocols: '
            f'directions={sorted(directions)}, backbones={sorted(backbones)}'
        )
    rows = []
    for method in E3_METHODS:
        records = grouped.get(method, [])
        if not records:
            continue

        def mean_std(key_path):
            values = []
            for record in records:
                value = record
                for key in key_path:
                    value = value[key]
                values.append(value)
            array = np.asarray(values, dtype=np.float64)
            return float(array.mean()), float(array.std())

        source_auc = mean_std(('source_test', 'macro_auroc'))
        target_auc = mean_std(('target_test', 'macro_auroc'))
        target_f1 = mean_std(('target_test', 'macro_f1'))
        transfer_drop = mean_std(('transfer', 'auroc_absolute_drop'))
        rows.append({
            'method': method,
            'n_seeds': len(records),
            'source_test_auroc_mean': source_auc[0],
            'source_test_auroc_std': source_auc[1],
            'target_test_auroc_mean': target_auc[0],
            'target_test_auroc_std': target_auc[1],
            'target_test_macro_f1_mean': target_f1[0],
            'target_test_macro_f1_std': target_f1[1],
            'transfer_auroc_drop_mean': transfer_drop[0],
            'transfer_auroc_drop_std': transfer_drop[1],
            'n_trainable': records[0]['n_trainable'],
        })
    if not rows:
        return
    (output_root / 'summary.json').write_text(
        json.dumps(rows, indent=2) + '\n',
        encoding='utf-8',
    )
    with (output_root / 'summary.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', choices=('stead', 'pnw'), default='stead')
    parser.add_argument('--target', choices=('stead', 'pnw'), default='pnw')
    parser.add_argument('--methods', nargs='+', choices=E3_METHODS, default=list(E3_METHODS))
    parser.add_argument('--seeds', nargs='+', type=int, default=[42, 123, 2024])
    parser.add_argument('--device', default=None)
    parser.add_argument(
        '--backbone',
        choices=('sundial', 'chronos2', 'mantis_v2'),
        default='sundial',
    )
    parser.add_argument('--sundial-repo', default='thuml/sundial-base-128m')
    parser.add_argument('--chronos2-repo', default='amazon/chronos-2')
    parser.add_argument('--mantis-v2-repo', default='paris-noah/MantisV2')
    parser.add_argument(
        '--backbone-dtype',
        choices=('float32', 'bfloat16', 'float16'),
        default='bfloat16',
    )
    parser.add_argument('--context-length', type=int, default=960)
    parser.add_argument('--adapter-dim', type=int, default=256)
    parser.add_argument('--attention-heads', type=int, default=4)
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--xresnet-dropout', type=float, default=0.0)
    parser.add_argument('--lambda-js', type=float, default=0.5)
    parser.add_argument('--rotation-probability', type=float, default=0.5)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--weight-decay', type=float, default=1e-4)
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--patience', type=int, default=5)
    parser.add_argument('--warmup-steps', type=int, default=100)
    parser.add_argument('--grad-clip', type=float, default=1.0)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--eval-batch-size', type=int, default=64)
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--no-bf16', action='store_true')
    parser.add_argument('--xresnet-bf16', action='store_true')
    parser.add_argument('--source-train-budget', type=int, default=72_000)
    parser.add_argument('--source-val-budget', type=int, default=30_000)
    parser.add_argument('--source-test-budget', type=int, default=30_000)
    parser.add_argument('--target-test-budget', type=int, default=None)
    parser.add_argument('--output-dir', default=None)
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument('--smoke', action='store_true')
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if args.source == args.target:
        raise ValueError('E3 source and target datasets must differ')
    budgets = {
        'source_train_budget': args.source_train_budget,
        'source_val_budget': args.source_val_budget,
        'source_test_budget': args.source_test_budget,
        'target_test_budget': args.target_test_budget,
    }
    invalid_budgets = {
        name: value
        for name, value in budgets.items()
        if value is not None and int(value) < 2
    }
    if invalid_budgets:
        raise ValueError(
            'E3 binary stratified budgets must be at least 2: '
            f'{invalid_budgets}'
        )
    args.device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    if args.smoke:
        args.source_train_budget = 24
        args.source_val_budget = 12
        args.source_test_budget = 12
        args.target_test_budget = 12
        args.epochs = 1
        args.patience = 1
        args.num_workers = 0
        args.batch_size = min(args.batch_size, 6)
        args.eval_batch_size = min(args.eval_batch_size, 6)
    result_name = 'mvp' if args.backbone == 'sundial' else args.backbone
    output_root = (
        Path(args.output_dir)
        if args.output_dir is not None
        else Path('results')
        / 'SEIS-E3'
        / f'{args.source}_to_{args.target}'
        / result_name
    )
    print(
        f'[plan] E3 {args.source}->{args.target} backbone={args.backbone} '
        f'methods={args.methods} seeds={args.seeds} device={args.device}'
    )
    print(f'[plan] output={output_root}')
    start = time.time()
    completed = 0
    for method in args.methods:
        for seed in args.seeds:
            if _run_one(args, method, int(seed), output_root) is not None:
                completed += 1
    _aggregate(output_root)
    print(f'[summary] completed={completed} elapsed={time.time() - start:.1f}s')


if __name__ == '__main__':
    main()
