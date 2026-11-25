#!/usr/bin/env python3
"""Benchmark E1/E2 feature extraction and inference on the PNW test split.

The benchmark restores the trained checkpoints used by the paper and measures
GPU compute time only. Data loading and host-to-device transfer are excluded;
shared-3C RMS normalization is included because it is part of inference.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_e1_e2_seis3c import _build_model  # noqa: E402
from src.data.pnw_lp import CLASS_NAMES, PNWLPDataset  # noqa: E402
from src.data.seismic_views import prepare_seismic_view  # noqa: E402
from src.utils.seed import set_seed  # noqa: E402


BENCHMARKS = {
    'concat_matched': {
        'stage': 'e1',
        'checkpoint_method': 'concat_matched',
        'supports_feature_extraction': True,
    },
    'token_concat_matched': {
        'stage': 'e1',
        'checkpoint_method': 'token_concat_matched',
        'supports_feature_extraction': True,
        'root': 'SEIS-REV/E1-token-concat/event_type/{backbone}',
    },
    'concat': {
        'stage': 'e1',
        'checkpoint_method': 'concat',
        'supports_feature_extraction': True,
    },
    'concat_robust': {
        'stage': 'e2',
        'checkpoint_method': 'concat_robust',
        'supports_feature_extraction': True,
    },
    'seis3c': {
        'stage': 'e1',
        'checkpoint_method': 'seis3c',
        'supports_feature_extraction': True,
    },
    'seis3c_robust': {
        'stage': 'e2',
        'checkpoint_method': 'seis3c_robust',
        'supports_feature_extraction': True,
    },
    'xresnet_robust': {
        'stage': 'e2',
        'checkpoint_method': 'xresnet_robust',
        'supports_feature_extraction': False,
    },
}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--methods', nargs='+', choices=tuple(BENCHMARKS), default=None)
    parser.add_argument('--backbone', choices=('sundial', 'chronos2', 'mantis_v2'), default='sundial')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', default=None)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--warmup-batches', type=int, default=5)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--max-test', type=int, default=None)
    parser.add_argument('--no-bf16', action='store_true')
    parser.add_argument(
        '--output',
        default=None,
        help='default: results/SEIS-EFFICIENCY/pnw/event_type/<mvp|chronos2|mantis_v2>/efficiency.json',
    )
    return parser.parse_args()


def _experiment_args(args: argparse.Namespace) -> argparse.Namespace:
    """Provide the model-construction settings frozen in the E1/E2 protocol."""
    return argparse.Namespace(
        backbone=args.backbone,
        sundial_repo='thuml/sundial-base-128m',
        chronos2_repo='amazon/chronos-2',
        mantis_v2_repo='paris-noah/MantisV2',
        backbone_dtype='bfloat16',
        device=args.device,
        context_length=960,
        adapter_dim=256,
        attention_heads=4,
        dropout=0.1,
        xresnet_dropout=0.0,
    )


SUBDIR = {'sundial': 'mvp', 'chronos2': 'chronos2', 'mantis_v2': 'mantis_v2'}


def _checkpoint_path(method: str, seed: int, backbone: str = 'sundial') -> Path:
    config = BENCHMARKS[method]
    if 'root' in config:
        root = ROOT / 'results' / config['root'].format(backbone=backbone)
    else:
        root = (ROOT / 'results' / f"SEIS-{config['stage'].upper()}" / 'pnw' / 'event_type'
                / SUBDIR[backbone])
    return root / 'checkpoints' / f"{config['checkpoint_method']}__seed{seed}.pt"


def _restore_checkpoint(model: torch.nn.Module, path: Path) -> dict:
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    expected_parameters = {
        name for name, parameter in model.named_parameters() if parameter.requires_grad
    }
    actual_parameters = set(checkpoint['trainable_state_dict'])
    if actual_parameters != expected_parameters:
        raise ValueError(
            f'checkpoint parameter mismatch for {path}: '
            f'missing={sorted(expected_parameters - actual_parameters)}, '
            f'unexpected={sorted(actual_parameters - expected_parameters)}'
        )
    parameters = dict(model.named_parameters())
    buffers = dict(model.named_buffers())
    with torch.no_grad():
        for name, value in checkpoint['trainable_state_dict'].items():
            parameters[name].copy_(value.to(dtype=parameters[name].dtype))
        for name, value in (checkpoint.get('buffer_state_dict') or {}).items():
            if name not in buffers:
                raise ValueError(f'unexpected checkpoint buffer {name!r} in {path}')
            buffers[name].copy_(value.to(dtype=buffers[name].dtype))
    return checkpoint


def _forward(
    model: torch.nn.Module,
    signal: torch.Tensor,
    component_mask: torch.Tensor,
    *,
    feature_only: bool,
) -> torch.Tensor:
    if not feature_only:
        if getattr(model, 'supports_component_mask', False):
            return model(signal, component_mask)
        return model(signal)
    if getattr(model, 'supports_component_mask', False):
        return model.extract_features(signal, component_mask)
    return model.extract_features(signal)


def _timed_batch(
    model: torch.nn.Module,
    raw_signal: torch.Tensor,
    *,
    feature_only: bool,
    use_bf16: bool,
) -> float:
    is_cuda = raw_signal.device.type == 'cuda'
    if is_cuda:
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
    else:
        started = time.perf_counter()
    signal, component_mask = prepare_seismic_view(raw_signal)
    with torch.amp.autocast(
        device_type='cuda',
        dtype=torch.bfloat16,
        enabled=bool(use_bf16 and is_cuda),
    ):
        output = _forward(
            model,
            signal,
            component_mask,
            feature_only=feature_only,
        )
    if is_cuda:
        end.record()
        end.synchronize()
        elapsed_ms = float(start.elapsed_time(end))
    else:
        elapsed_ms = float((time.perf_counter() - started) * 1000.0)
    del output
    return elapsed_ms


@torch.inference_mode()
def _warm_up(
    model: torch.nn.Module,
    loader: DataLoader,
    *,
    device: str,
    batches: int,
    use_bf16: bool,
) -> None:
    if batches <= 0:
        return
    for index, batch in enumerate(loader):
        raw_signal = batch['signal'].to(device, non_blocking=True)
        _timed_batch(model, raw_signal, feature_only=False, use_bf16=use_bf16)
        if index + 1 >= batches:
            break


@torch.inference_mode()
def _measure_pass(
    model: torch.nn.Module,
    loader: DataLoader,
    *,
    device: str,
    feature_only: bool,
    use_bf16: bool,
) -> dict:
    elapsed_ms = 0.0
    n_records = 0
    n_batches = 0
    for batch in loader:
        raw_signal = batch['signal'].to(device, non_blocking=True)
        elapsed_ms += _timed_batch(
            model,
            raw_signal,
            feature_only=feature_only,
            use_bf16=use_bf16,
        )
        n_records += len(raw_signal)
        n_batches += 1
    if n_records == 0:
        raise ValueError('test loader produced no records')
    return {
        'seconds': elapsed_ms / 1000.0,
        'milliseconds_per_record': elapsed_ms / n_records,
        'records_per_second': n_records / (elapsed_ms / 1000.0),
        'n_records': n_records,
        'n_batches': n_batches,
    }


def _summary(records: list[dict]) -> dict:
    output = {'n_repeats': len(records)}
    for key in ('seconds', 'milliseconds_per_record', 'records_per_second'):
        values = np.asarray([record[key] for record in records], dtype=np.float64)
        output[f'{key}_mean'] = float(values.mean())
        output[f'{key}_std'] = float(values.std())
    output['n_records'] = int(records[0]['n_records'])
    output['n_batches'] = int(records[0]['n_batches'])
    return output


def _write_output(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(payload, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


def main() -> None:
    args = _parse_args()
    args.device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    if args.batch_size <= 0 or args.repeats <= 0 or args.warmup_batches < 0:
        raise ValueError('batch size and repeats must be positive; warmup must be nonnegative')
    if args.backbone != 'sundial' and args.methods is None:
        args.methods = ['concat_matched', 'token_concat_matched', 'seis3c', 'seis3c_robust']
    methods = args.methods or list(BENCHMARKS)
    if args.output is None:
        args.output = f'results/SEIS-EFFICIENCY/pnw/event_type/{SUBDIR[args.backbone]}/efficiency.json'
    set_seed(args.seed)

    test_dataset = PNWLPDataset(
        task='event_type',
        split='test',
        seed=args.seed,
        window_anchor='p_arrival',
        normalize=None,
        balance=False,
    )
    if args.max_test is not None:
        test_dataset = torch.utils.data.Subset(
            test_dataset,
            range(min(len(test_dataset), int(args.max_test))),
        )
    loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=str(args.device).startswith('cuda'),
        persistent_workers=args.num_workers > 0,
        drop_last=False,
    )
    use_bf16 = not args.no_bf16
    payload = {
        'protocol': {
            'backbone': args.backbone,
            'dataset': 'PNW',
            'task': 'event_type',
            'split': 'test',
            'seed': args.seed,
            'window_anchor': 'p_arrival',
            'normalization': 'shared_3c_rms',
            'class_prevalence': 'natural',
            'device': args.device,
            'device_name': (
                torch.cuda.get_device_name(args.device)
                if str(args.device).startswith('cuda') and torch.cuda.is_available()
                else 'CPU'
            ),
            'batch_size': args.batch_size,
            'num_workers': args.num_workers,
            'warmup_batches': args.warmup_batches,
            'repeats': args.repeats,
            'bf16': use_bf16,
            'timing_scope': 'device normalization and model compute; excludes data loading and H2D',
        },
        'methods': {},
    }
    output_path = Path(args.output)
    experiment_args = _experiment_args(args)
    for method in methods:
        checkpoint_path = _checkpoint_path(method, args.seed, args.backbone)
        if not checkpoint_path.exists():
            raise FileNotFoundError(checkpoint_path)
        model = _build_model(
            experiment_args,
            BENCHMARKS[method]['checkpoint_method'],
            num_classes=len(CLASS_NAMES['event_type']),
        )
        checkpoint = _restore_checkpoint(model, checkpoint_path)
        model.to(args.device).eval()
        _warm_up(
            model,
            loader,
            device=args.device,
            batches=args.warmup_batches,
            use_bf16=use_bf16,
        )

        feature_records = []
        if BENCHMARKS[method]['supports_feature_extraction']:
            for repeat in range(args.repeats):
                record = _measure_pass(
                    model,
                    loader,
                    device=args.device,
                    feature_only=True,
                    use_bf16=use_bf16,
                )
                feature_records.append(record)
                print(f'[{method}] feature repeat={repeat + 1} seconds={record["seconds"]:.3f}')
        inference_records = []
        if str(args.device).startswith('cuda'):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(args.device)
        for repeat in range(args.repeats):
            record = _measure_pass(
                model,
                loader,
                device=args.device,
                feature_only=False,
                use_bf16=use_bf16,
            )
            inference_records.append(record)
            print(
                f'[{method}] inference repeat={repeat + 1} '
                f'ms/record={record["milliseconds_per_record"]:.4f}'
            )
        payload['methods'][method] = {
            'checkpoint': str(checkpoint_path),
            'checkpoint_seed': int(checkpoint['seed']),
            'n_trainable': sum(
                parameter.numel() for parameter in model.parameters() if parameter.requires_grad
            ),
            'feature_extraction': _summary(feature_records) if feature_records else None,
            'inference': _summary(inference_records),
            'n_total_parameters': sum(parameter.numel() for parameter in model.parameters()),
            'inference_peak_gpu_gb': (
                torch.cuda.max_memory_allocated(args.device) / 1e9
                if str(args.device).startswith('cuda') else None
            ),
            'feature_extraction_repeats': feature_records,
            'inference_repeats': inference_records,
        }
        _write_output(output_path, payload)
        del model
        if str(args.device).startswith('cuda'):
            torch.cuda.empty_cache()
    print(f'[done] efficiency benchmark -> {output_path}')


if __name__ == '__main__':
    main()
