#!/usr/bin/env python3
"""Run Seis3C/concat E1 and E2 experiments on PNW.

Examples:
    .venv/bin/python scripts/run_e1_e2_seis3c.py --stage e1 --seeds 42
    .venv/bin/python scripts/run_e1_e2_seis3c.py --stage e2 --methods concat_robust seis3c_robust
    .venv/bin/python scripts/run_e1_e2_seis3c.py --stage e1 --smoke --device cpu
"""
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
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.pnw_lp import CLASS_NAMES, PNWLPDataset  # noqa: E402
from src.finetune.seismic_classify import (  # noqa: E402
    evaluate_seismic_classifier_checkpoint,
    train_seismic_classifier,
)
from src.models.chronos2_wrapper import Chronos2Wrapper  # noqa: E402
from src.models.mantis_v2_wrapper import MantisV2Wrapper  # noqa: E402
from src.models.seismic_baselines import (  # noqa: E402
    NativeMultivariateMLPWrapper,
    NativeMultivariateTSFMWrapper,
    ZHNormTSFMWrapper,
    ZOnlyTSFMWrapper,
)
from src.models.seis3c_adapter import Seis3CAdapter  # noqa: E402
from src.models.sundial_wrapper import SundialWrapper  # noqa: E402
from src.models.three_component_adapter import (  # noqa: E402
    ThreeComponentMLPWrapper,
    ThreeComponentTSFMWrapper,
)
from src.models.xresnet1d_floor import xresnet1d101  # noqa: E402
from src.utils.seed import set_seed  # noqa: E402


METHODS = {
    'z_only': {'architecture': 'z_only', 'training_mode': 'clean', 'lambda_js': 0.0},
    'zh_norm': {'architecture': 'zh_norm', 'training_mode': 'clean', 'lambda_js': 0.0},
    'concat': {'architecture': 'concat', 'training_mode': 'clean', 'lambda_js': 0.0},
    'concat_robust': {
        'architecture': 'concat',
        'training_mode': 'robust',
        'lambda_js': None,
    },
    'concat_matched': {
        'architecture': 'concat_matched',
        'training_mode': 'clean',
        'lambda_js': 0.0,
    },
    'concat_matched_robust': {
        'architecture': 'concat_matched',
        'training_mode': 'robust',
        'lambda_js': None,
    },
    'seis3c': {'architecture': 'seis3c', 'training_mode': 'clean', 'lambda_js': 0.0},
    'seis3c_rotation': {
        'architecture': 'seis3c',
        'training_mode': 'rotation',
        'lambda_js': 0.0,
    },
    'seis3c_robust': {
        'architecture': 'seis3c',
        'training_mode': 'robust',
        'lambda_js': None,
    },
    'seis3c_no_rotation_task_loss_robust': {
        'architecture': 'seis3c',
        'training_mode': 'robust',
        'lambda_js': None,
        'include_rotation_task_loss': False,
    },
    'seis3c_no_js_robust': {
        'architecture': 'seis3c',
        'training_mode': 'robust',
        'lambda_js': 0.0,
    },
    'seis3c_no_channel_mask_robust': {
        'architecture': 'seis3c',
        'training_mode': 'rotation',
        'lambda_js': None,
    },
    'seis3c_no_component_id_robust': {
        'architecture': 'seis3c',
        'training_mode': 'robust',
        'lambda_js': None,
        'use_component_embedding': False,
    },
    'seis3c_no_mask_aware_robust': {
        'architecture': 'seis3c',
        'training_mode': 'robust',
        'lambda_js': None,
        'use_mask_awareness': False,
    },
    'xresnet_sup': {
        'architecture': 'xresnet',
        'training_mode': 'clean',
        'lambda_js': 0.0,
    },
    'xresnet_robust': {
        'architecture': 'xresnet',
        'training_mode': 'robust',
        'lambda_js': None,
    },
    'native_multivariate': {
        'architecture': 'native_multivariate',
        'training_mode': 'clean',
        'lambda_js': 0.0,
    },
    'native_multivariate_matched': {
        'architecture': 'native_multivariate_matched',
        'training_mode': 'clean',
        'lambda_js': 0.0,
    },
}


def _subsample(dataset, maximum: int | None, seed: int):
    if maximum is None or len(dataset) <= maximum:
        return dataset
    labels = np.asarray([
        dataset._label_map[source_type]
        for source_type in dataset._entries['source_type']
    ])
    if int(maximum) < np.unique(labels).size:
        raise ValueError('subsample cap must be at least the number of classes')
    selected, _ = train_test_split(
        np.arange(len(dataset)),
        train_size=int(maximum),
        stratify=labels,
        random_state=int(seed),
    )
    return Subset(dataset, selected.tolist())


def _make_loader(
    dataset,
    *,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    seed: int,
    pin_memory: bool,
) -> DataLoader:
    generator = torch.Generator().manual_seed(int(seed))
    return DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=shuffle,
        num_workers=int(num_workers),
        pin_memory=pin_memory,
        # Workers must be recreated so PNWLPDataset.set_epoch reaches their
        # dataset copies when random-onset cropping is enabled.
        persistent_workers=False,
        generator=generator,
        drop_last=False,
    )


def _build_datasets(args, seed: int):
    window_anchor = args.window_anchor
    if window_anchor is None:
        window_anchor = 'random_onset' if args.task == 'classification' else 'p_arrival'

    common = {
        'task': args.task,
        'seed': int(seed),
        'window_anchor': window_anchor,
        'normalize': None,
    }
    train = PNWLPDataset(
        split='train',
        balance=args.balance_train,
        **common,
    )
    val = PNWLPDataset(split='val', balance=False, **common)
    test = PNWLPDataset(split='test', balance=False, **common)
    return (
        _subsample(train, args.max_train, seed + 11),
        _subsample(val, args.max_val, seed + 17),
        _subsample(test, args.max_test, seed + 23),
        window_anchor,
    )


def _build_backbone(args, num_classes: int):
    common = {
        'num_classes': num_classes,
        'freeze_backbone': True,
        'n_channels': 1,
    }
    if args.backbone == 'sundial':
        return SundialWrapper(
            **common,
            repo_id=args.sundial_repo,
            context_length=args.context_length,
        )
    if args.backbone == 'chronos2':
        return Chronos2Wrapper(
            **common,
            repo_id=args.chronos2_repo,
            dtype=args.backbone_dtype,
            device_map=args.device,
        )
    if args.backbone == 'mantis_v2':
        return MantisV2Wrapper(
            **common,
            repo_id=args.mantis_v2_repo,
            device=args.device,
        )
    raise ValueError(f'unsupported backbone: {args.backbone}')


def _build_model(args, method: str, num_classes: int):
    method_config = METHODS[method]
    architecture = method_config['architecture']
    if architecture == 'xresnet':
        return xresnet1d101(
            c_in=3,
            n_out=num_classes,
            p=args.xresnet_dropout,
        )

    base = _build_backbone(args, num_classes)

    def seis3c_trainable_params() -> int:
        target_model = Seis3CAdapter(
            base,
            num_classes=num_classes,
            adapter_dim=args.adapter_dim,
            num_heads=args.attention_heads,
            dropout=args.dropout,
        )
        target = target_model.num_params(trainable_only=True)
        del target_model
        return target

    if architecture == 'native_multivariate':
        if args.backbone != 'chronos2':
            raise ValueError('native_multivariate is only supported by Chronos-2')
        return NativeMultivariateTSFMWrapper(base, num_classes=num_classes)
    if architecture == 'native_multivariate_matched':
        if args.backbone != 'chronos2':
            raise ValueError(
                'native_multivariate_matched is only supported by Chronos-2'
            )
        return NativeMultivariateMLPWrapper(
            base,
            num_classes=num_classes,
            target_trainable_params=seis3c_trainable_params(),
            dropout=args.dropout,
        )
    if architecture == 'concat_matched':
        return ThreeComponentMLPWrapper(
            base,
            num_classes=num_classes,
            target_trainable_params=seis3c_trainable_params(),
            dropout=args.dropout,
        )
    if architecture == 'concat':
        return ThreeComponentTSFMWrapper(base, num_classes=num_classes)
    if architecture == 'z_only':
        return ZOnlyTSFMWrapper(base, num_classes=num_classes)
    if architecture == 'zh_norm':
        return ZHNormTSFMWrapper(base, num_classes=num_classes)
    return Seis3CAdapter(
        base,
        num_classes=num_classes,
        adapter_dim=args.adapter_dim,
        num_heads=args.attention_heads,
        dropout=args.dropout,
        use_component_embedding=method_config.get('use_component_embedding', True),
        use_mask_awareness=method_config.get('use_mask_awareness', True),
    )


def _run_one(args, method: str, seed: int, output_root: Path) -> dict | None:
    result_path = output_root / 'per_split' / f'{method}__seed{seed}.json'
    prediction_dir = output_root / 'predictions' / f'{method}__seed{seed}'
    expected_predictions = [prediction_dir / 'clean.npz']
    if args.stage == 'e2':
        expected_predictions.extend(
            prediction_dir / f'rotation_{degrees:03d}.npz'
            for degrees in range(0, 360, 30)
        )
        expected_predictions.extend(
            prediction_dir / f'{condition}.npz'
            for condition in ('drop_n', 'drop_e', 'drop_z', 'z_only')
        )
    run_complete = result_path.exists() and all(path.exists() for path in expected_predictions)
    if run_complete and not args.overwrite:
        print(f'[skip] existing result: {result_path}')
        return None
    if result_path.exists() and not args.overwrite:
        print(f'[rerun] result exists but prediction artifacts are incomplete: {result_path}')

    set_seed(seed)
    train_dataset, val_dataset, test_dataset, window_anchor = _build_datasets(args, seed)
    pin_memory = str(args.device).startswith('cuda')
    train_loader = _make_loader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        seed=seed,
        pin_memory=pin_memory,
    )
    val_loader = _make_loader(
        val_dataset,
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        seed=seed + 1,
        pin_memory=pin_memory,
    )
    test_loader = _make_loader(
        test_dataset,
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        seed=seed + 2,
        pin_memory=pin_memory,
    )

    method_config = METHODS[method]
    architecture = method_config['architecture']
    lambda_js = (
        args.lambda_js if method_config['lambda_js'] is None else method_config['lambda_js']
    )
    model = _build_model(args, method, num_classes=len(CLASS_NAMES[args.task]))
    checkpoint_path = output_root / 'checkpoints' / f'{method}__seed{seed}.pt'
    source_result = None
    if args.eval_only_checkpoint_root is not None:
        source_root = Path(args.eval_only_checkpoint_root)
        checkpoint_path = source_root / 'checkpoints' / f'{method}__seed{seed}.pt'
        source_result_path = source_root / 'per_split' / f'{method}__seed{seed}.json'
        if not checkpoint_path.exists() or not source_result_path.exists():
            raise FileNotFoundError(
                'eval-only requires both source artifacts: '
                f'{checkpoint_path} and {source_result_path}'
            )
        source_result = json.loads(source_result_path.read_text(encoding='utf-8'))
        expected_backbone = (
            'xresnet1d101' if architecture == 'xresnet' else args.backbone
        )
        expected_source = {
            'stage': 'e1',
            'method': method,
            'backbone': expected_backbone,
            'task': args.task,
            'seed': int(seed),
            'window_anchor': window_anchor,
            'normalization': 'shared_3c_rms_after_view_transform',
        }
        mismatches = {
            key: (source_result.get(key), expected)
            for key, expected in expected_source.items()
            if source_result.get(key) != expected
        }
        if mismatches:
            raise ValueError(
                f'eval-only source result does not match requested protocol: {mismatches}'
            )

    print(
        f"[{'eval' if source_result is not None else 'run'}] "
        f'stage={args.stage} method={method} seed={seed} task={args.task} '
        f'train/val/test={len(train_dataset)}/{len(val_dataset)}/{len(test_dataset)}'
    )
    use_bf16 = (
        not args.no_bf16
        and (architecture != 'xresnet' or args.xresnet_bf16)
    )
    if source_result is not None:
        result = evaluate_seismic_classifier_checkpoint(
            model,
            test_loader,
            checkpoint_path=checkpoint_path,
            device=args.device,
            use_bf16=use_bf16,
            evaluate_robustness=args.stage == 'e2',
            prediction_dir=prediction_dir,
        )
        if int(result['seed']) != int(seed):
            raise ValueError(
                f'checkpoint seed {result["seed"]} does not match requested seed {seed}'
            )
        result.update({
            'lambda_js': float(source_result['lambda_js']),
            'rotation_probability': float(source_result['rotation_probability']),
            'missing_patterns': list(source_result['missing_patterns']),
            'lr': float(source_result['lr']),
            'weight_decay': float(source_result['weight_decay']),
            'source_result': str(source_result_path),
        })
    else:
        result = train_seismic_classifier(
            model,
            train_loader,
            val_loader,
            test_loader,
            device=args.device,
            training_mode=method_config['training_mode'],
            lambda_js=lambda_js,
            rotation_probability=args.rotation_probability,
            include_rotation_task_loss=method_config.get(
                'include_rotation_task_loss', True
            ),
            lr=args.xresnet_lr if architecture == 'xresnet' else args.lr,
            weight_decay=args.weight_decay,
            epochs=args.epochs,
            patience=args.patience,
            warmup_steps=args.warmup_steps,
            grad_clip=args.grad_clip,
            use_bf16=use_bf16,
            seed=seed,
            evaluate_robustness=args.stage == 'e2',
            checkpoint_path=checkpoint_path,
            prediction_dir=prediction_dir,
            verbose=True,
        )
    result.update({
        'stage': args.stage,
        'method': method,
        'backbone': 'xresnet1d101' if architecture == 'xresnet' else args.backbone,
        'task': args.task,
        'class_names': list(CLASS_NAMES[args.task]),
        'window_anchor': window_anchor,
        'normalization': 'shared_3c_rms_after_view_transform',
        'balance_train': bool(args.balance_train),
        'n_train': len(train_dataset),
        'n_val': len(val_dataset),
        'n_test': len(test_dataset),
        'adapter_dim': int(args.adapter_dim) if method_config['architecture'] == 'seis3c' else None,
        'attention_heads': (
            int(args.attention_heads) if method_config['architecture'] == 'seis3c' else None
        ),
        'use_component_embedding': getattr(model, 'use_component_embedding', None),
        'use_mask_awareness': getattr(model, 'use_mask_awareness', None),
        'include_rotation_task_loss': method_config.get(
            'include_rotation_task_loss', True
        ),
        'parameter_match_target': getattr(model, 'target_trainable_params', None),
        'matched_mlp_hidden_dim': getattr(model, 'adapter_hidden_dim', None),
        'native_adapter_hidden_dim': (
            getattr(model, 'adapter_hidden_dim', None)
            if architecture == 'native_multivariate_matched'
            else None
        ),
        'checkpoint': str(checkpoint_path),
        'prediction_dir': str(prediction_dir),
    })

    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(
        f"[done] {method} seed={seed} clean_f1={result['test_clean']['macro_f1']:.4f} "
        f'-> {result_path}'
    )
    del model
    gc.collect()
    if str(args.device).startswith('cuda'):
        torch.cuda.empty_cache()
    return result


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('e1', 'e2'), default='e1')
    parser.add_argument(
        '--task',
        choices=('event_type', 'polarity', 'classification'),
        default='event_type',
    )
    parser.add_argument('--methods', nargs='+', choices=tuple(METHODS), default=None)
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
    parser.add_argument('--xresnet-lr', type=float, default=1e-3)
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
    parser.add_argument(
        '--balance-train',
        action=argparse.BooleanOptionalAction,
        default=True,
        help='undersample the training split only; val/test retain natural prevalence',
    )
    parser.add_argument(
        '--window-anchor',
        choices=('p_arrival', 'center', 'random_onset'),
        default=None,
    )
    parser.add_argument('--max-train', type=int, default=None)
    parser.add_argument('--max-val', type=int, default=None)
    parser.add_argument('--max-test', type=int, default=None)
    parser.add_argument('--output-dir', default=None)
    parser.add_argument(
        '--eval-only-checkpoint-root',
        default=None,
        help='reuse E1 checkpoints/results from this root and only run evaluation',
    )
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument(
        '--smoke',
        action='store_true',
        help='use 24/12/12 records and one epoch to verify the pipeline',
    )
    return parser.parse_args()


def _aggregate(output_root: Path, methods: list[str], seeds: list[int]) -> None:
    discovered_methods = set(methods)
    for path in (output_root / 'per_split').glob('*__seed*.json'):
        method, separator, seed_text = path.stem.rpartition('__seed')
        if separator and seed_text.isdigit():
            discovered_methods.add(method)
    methods = [method for method in METHODS if method in discovered_methods]
    methods.extend(sorted(discovered_methods.difference(methods)))

    records = []
    for method in methods:
        method_records = []
        paths = sorted(
            (output_root / 'per_split').glob(f'{method}__seed*.json'),
            key=lambda path: int(path.stem.rpartition('__seed')[2]),
        )
        for path in paths:
            method_records.append(json.loads(path.read_text(encoding='utf-8')))
        if not method_records:
            continue

        def mean_std(values):
            array = np.asarray(values, dtype=np.float64)
            return float(array.mean()), float(array.std())

        clean_f1 = mean_std([record['test_clean']['macro_f1'] for record in method_records])
        clean_auroc = mean_std([
            record['test_clean']['macro_auroc'] for record in method_records
        ])
        row = {
            'method': method,
            'n_seeds': len(method_records),
            'clean_macro_f1_mean': clean_f1[0],
            'clean_macro_f1_std': clean_f1[1],
            'clean_macro_auroc_mean': clean_auroc[0],
            'clean_macro_auroc_std': clean_auroc[1],
            'f1_robust_mean': None,
            'f1_robust_std': None,
            'absolute_drop_mean': None,
            'absolute_drop_std': None,
            'worst_condition_f1_mean': None,
            'worst_condition_f1_std': None,
            'n_trainable': method_records[0]['n_trainable'],
        }
        e2_records = [record for record in method_records if record.get('test_e2')]
        if e2_records:
            robust = mean_std([
                record['test_e2']['summary']['f1_robust'] for record in e2_records
            ])
            drop = mean_std([
                record['test_e2']['summary']['average_absolute_drop']
                for record in e2_records
            ])
            worst = mean_std([
                record['test_e2']['summary']['worst_condition_macro_f1']
                for record in e2_records
            ])
            row.update({
                'f1_robust_mean': robust[0],
                'f1_robust_std': robust[1],
                'absolute_drop_mean': drop[0],
                'absolute_drop_std': drop[1],
                'worst_condition_f1_mean': worst[0],
                'worst_condition_f1_std': worst[1],
            })
        records.append(row)

    if not records:
        return
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / 'summary.json').write_text(
        json.dumps(records, indent=2) + '\n',
        encoding='utf-8',
    )
    with (output_root / 'summary.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def main() -> None:
    args = _parse_args()
    if args.eval_only_checkpoint_root is not None and args.stage != 'e2':
        raise ValueError('--eval-only-checkpoint-root is only valid with --stage e2')
    args.device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    if args.methods is None:
        if args.stage == 'e1':
            args.methods = ['z_only', 'concat', 'concat_matched', 'zh_norm']
            if args.backbone == 'chronos2':
                args.methods.extend([
                    'native_multivariate',
                    'native_multivariate_matched',
                ])
            args.methods.append('seis3c')
            if args.backbone == 'sundial':
                args.methods.append('xresnet_sup')
        else:
            args.methods = [
                'concat',
                'concat_robust',
                'zh_norm',
                'seis3c',
                'seis3c_rotation',
                'seis3c_robust',
            ]
            if args.backbone in ('sundial', 'chronos2'):
                args.methods.insert(2, 'concat_matched_robust')
            if args.backbone == 'chronos2':
                native_index = args.methods.index('seis3c')
                args.methods[native_index:native_index] = [
                    'native_multivariate',
                    'native_multivariate_matched',
                ]
            if args.backbone == 'sundial':
                args.methods.extend(['xresnet_sup', 'xresnet_robust'])
    if args.smoke:
        args.max_train = 24
        args.max_val = 12
        args.max_test = 12
        args.epochs = 1
        args.patience = 1
        args.num_workers = 0
        args.batch_size = min(args.batch_size, 6)
        args.eval_batch_size = min(args.eval_batch_size, 6)

    output_root = (
        Path(args.output_dir)
        if args.output_dir
        else Path('results')
        / f'SEIS-{args.stage.upper()}'
        / 'pnw'
        / args.task
        / ('mvp' if args.backbone == 'sundial' else args.backbone)
    )
    print(
        f'[plan] backbone={args.backbone} methods={args.methods} '
        f'seeds={args.seeds} device={args.device}'
    )
    print(f'[plan] output={output_root}')

    start = time.time()
    completed = 0
    for method in args.methods:
        for seed in args.seeds:
            result = _run_one(args, method, int(seed), output_root)
            completed += int(result is not None)
    _aggregate(output_root, list(args.methods), [int(seed) for seed in args.seeds])
    print(f'[summary] completed={completed} elapsed={time.time() - start:.1f}s')


if __name__ == '__main__':
    main()
