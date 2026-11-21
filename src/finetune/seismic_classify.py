"""Single-label training and E2 evaluation for three-component seismic models."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from src.data.seismic_views import (
    MISSING_COMPONENT_PATTERNS,
    fixed_condition_mask,
    prepare_seismic_view,
    sample_missing_component_masks,
    sample_rotation_angles,
)


TRAINING_MODES = ('clean', 'rotation', 'robust')
E2_ROTATION_DEGREES = tuple(range(0, 360, 30))


@dataclass(frozen=True)
class PredictionOutput:
    """Aligned per-record predictions with optional audit identifiers."""

    logits: np.ndarray
    labels: np.ndarray
    sample_ids: Optional[np.ndarray] = None
    group_keys: Optional[np.ndarray] = None


def save_prediction_artifact(
    output: PredictionOutput,
    path: str | Path,
    *,
    condition: str,
) -> Path:
    """Persist non-pickle prediction arrays for paired statistical tests."""
    if output.sample_ids is None or output.group_keys is None:
        raise ValueError('prediction artifact requires sample_ids and group_keys')
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        logits=np.asarray(output.logits, dtype=np.float32),
        labels=np.asarray(output.labels, dtype=np.int64),
        sample_ids=np.asarray(output.sample_ids, dtype=str),
        group_keys=np.asarray(output.group_keys, dtype=str),
        condition=np.asarray(str(condition)),
    )
    return path


def jensen_shannon_divergence(
    logits_a: torch.Tensor,
    logits_b: torch.Tensor,
) -> torch.Tensor:
    """Mean Jensen-Shannon divergence between two categorical predictions."""
    if logits_a.shape != logits_b.shape:
        raise ValueError(
            f'logit shapes must match, got {tuple(logits_a.shape)} and {tuple(logits_b.shape)}'
        )
    log_p = F.log_softmax(logits_a.float(), dim=-1)
    log_q = F.log_softmax(logits_b.float(), dim=-1)
    log_m = torch.logaddexp(log_p, log_q) - math.log(2.0)
    p = log_p.exp()
    q = log_q.exp()
    kl_p_m = (p * (log_p - log_m)).sum(dim=-1)
    kl_q_m = (q * (log_q - log_m)).sum(dim=-1)
    return 0.5 * (kl_p_m + kl_q_m).mean()


def _forward_model(
    model: nn.Module,
    x: torch.Tensor,
    component_mask: torch.Tensor,
) -> torch.Tensor:
    if getattr(model, 'supports_component_mask', False):
        return model(x, component_mask)
    return model(x)


def robust_training_loss(
    model: nn.Module,
    raw_x: torch.Tensor,
    labels: torch.Tensor,
    *,
    training_mode: str,
    generator: torch.Generator,
    lambda_js: float = 0.5,
    rotation_probability: float = 0.5,
    missing_patterns: Sequence[str] = tuple(MISSING_COMPONENT_PATTERNS),
    include_rotation_task_loss: bool = True,
) -> tuple[torch.Tensor, dict]:
    """Compute clean, rotation-only, or matched rotation/missing-view loss."""
    if training_mode not in TRAINING_MODES:
        raise ValueError(f'training_mode must be one of {TRAINING_MODES}, got {training_mode!r}')
    if float(lambda_js) < 0:
        raise ValueError(f'lambda_js must be nonnegative, got {lambda_js}')
    if not 0 <= float(rotation_probability) <= 1:
        raise ValueError('rotation_probability must be in [0, 1]')

    clean_x, clean_mask = prepare_seismic_view(raw_x)
    clean_logits = _forward_model(model, clean_x, clean_mask)
    clean_ce = F.cross_entropy(clean_logits, labels)
    zero = clean_ce.new_zeros(())
    if training_mode == 'clean':
        return clean_ce, {
            'view_kind': 'clean',
            'clean_ce': clean_ce.detach(),
            'augmented_ce': zero,
            'js': zero,
        }

    use_rotation = training_mode == 'rotation'
    if training_mode == 'robust':
        use_rotation = bool(torch.rand((), generator=generator).item() < rotation_probability)

    if use_rotation:
        angles = sample_rotation_angles(
            len(raw_x),
            generator=generator,
            device=raw_x.device,
            dtype=raw_x.dtype,
        )
        augmented_x, augmented_mask = prepare_seismic_view(
            raw_x,
            angles_radians=angles,
        )
        augmented_logits = _forward_model(model, augmented_x, augmented_mask)
        augmented_ce = F.cross_entropy(augmented_logits, labels)
        js = jensen_shannon_divergence(clean_logits, augmented_logits)
        loss = clean_ce + float(lambda_js) * js
        if include_rotation_task_loss:
            loss = loss + augmented_ce
        view_kind = 'rotation'
    else:
        augmented_mask, _ = sample_missing_component_masks(
            len(raw_x),
            generator=generator,
            patterns=missing_patterns,
            device=raw_x.device,
        )
        augmented_x, augmented_mask = prepare_seismic_view(
            raw_x,
            component_mask=augmented_mask,
        )
        augmented_logits = _forward_model(model, augmented_x, augmented_mask)
        augmented_ce = F.cross_entropy(augmented_logits, labels)
        js = zero
        loss = clean_ce + augmented_ce
        view_kind = 'missing'

    return loss, {
        'view_kind': view_kind,
        'clean_ce': clean_ce.detach(),
        'augmented_ce': augmented_ce.detach(),
        'js': js.detach(),
    }


def classification_metrics(logits: np.ndarray, labels: np.ndarray) -> dict:
    """Compute the fixed E1/E2 single-label classification metrics."""
    logits = np.asarray(logits, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    if logits.ndim != 2 or labels.ndim != 1 or len(logits) != len(labels):
        raise ValueError(
            f'expected logits (N, K) and labels (N,), got {logits.shape} and {labels.shape}'
        )
    if not len(labels):
        raise ValueError('cannot compute metrics for an empty split')
    if labels.min() < 0 or labels.max() >= logits.shape[1]:
        raise ValueError('labels must be valid class indices for the logit columns')

    shifted = logits - logits.max(axis=1, keepdims=True)
    probabilities = np.exp(shifted)
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    predictions = probabilities.argmax(axis=1)
    class_indices = np.arange(logits.shape[1])
    per_class_f1 = f1_score(
        labels,
        predictions,
        labels=class_indices,
        average=None,
        zero_division=0,
    )

    one_hot = np.eye(logits.shape[1], dtype=np.int64)[labels]
    per_class_auroc = []
    for class_index in class_indices:
        binary_labels = one_hot[:, class_index]
        if np.unique(binary_labels).size < 2:
            per_class_auroc.append(float('nan'))
        else:
            per_class_auroc.append(float(
                roc_auc_score(binary_labels, probabilities[:, class_index])
            ))
    valid_aurocs = [value for value in per_class_auroc if np.isfinite(value)]

    return {
        'n': int(len(labels)),
        'accuracy': float(accuracy_score(labels, predictions)),
        'balanced_accuracy': float(balanced_accuracy_score(labels, predictions)),
        'macro_f1': float(f1_score(
            labels,
            predictions,
            labels=class_indices,
            average='macro',
            zero_division=0,
        )),
        'per_class_f1': [float(value) for value in per_class_f1],
        'macro_auroc': float(np.mean(valid_aurocs)) if valid_aurocs else float('nan'),
        'per_class_auroc': per_class_auroc,
    }


def _binary_positive_probabilities(logits: np.ndarray, labels: np.ndarray) -> np.ndarray:
    logits = np.asarray(logits, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    if logits.ndim != 2 or logits.shape[1] != 2:
        raise ValueError(f'binary threshold metrics require logits (N, 2), got {logits.shape}')
    if labels.ndim != 1 or len(labels) != len(logits):
        raise ValueError(f'expected labels (N,), got {labels.shape}')
    if set(np.unique(labels).tolist()).difference({0, 1}):
        raise ValueError('binary threshold metrics require labels in {0, 1}')
    shifted = logits - logits.max(axis=1, keepdims=True)
    probabilities = np.exp(shifted)
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    return probabilities[:, 1]


def binary_threshold_metrics(
    logits: np.ndarray,
    labels: np.ndarray,
    *,
    threshold: float,
) -> dict:
    """Compute binary metrics using a caller-supplied positive-class threshold."""
    labels = np.asarray(labels, dtype=np.int64)
    scores = _binary_positive_probabilities(logits, labels)
    if not np.isfinite(float(threshold)):
        raise ValueError(f'threshold must be finite, got {threshold}')
    predictions = (scores >= float(threshold)).astype(np.int64)
    base = classification_metrics(logits, labels)
    per_class_f1 = f1_score(
        labels,
        predictions,
        labels=np.asarray([0, 1]),
        average=None,
        zero_division=0,
    )
    base.update({
        'threshold': float(threshold),
        'accuracy': float(accuracy_score(labels, predictions)),
        'balanced_accuracy': float(balanced_accuracy_score(labels, predictions)),
        'macro_f1': float(np.mean(per_class_f1)),
        'per_class_f1': [float(value) for value in per_class_f1],
    })
    return base


def select_binary_macro_f1_threshold(
    logits: np.ndarray,
    labels: np.ndarray,
) -> dict:
    """Select a deterministic Macro-F1 threshold using source validation only."""
    labels = np.asarray(labels, dtype=np.int64)
    scores = _binary_positive_probabilities(logits, labels)
    if np.unique(labels).size != 2:
        raise ValueError('threshold selection requires both binary classes')

    order = np.argsort(-scores, kind='mergesort')
    sorted_scores = scores[order]
    sorted_labels = labels[order]
    cumulative_positive = np.concatenate([
        np.asarray([0], dtype=np.int64),
        np.cumsum(sorted_labels == 1, dtype=np.int64),
    ])
    boundaries = [0]
    boundaries.extend(
        index
        for index in range(1, len(scores))
        if sorted_scores[index - 1] > sorted_scores[index]
    )
    boundaries.append(len(scores))
    total_positive = int((labels == 1).sum())
    total_negative = int((labels == 0).sum())

    candidates = []
    for predicted_positive in boundaries:
        true_positive = int(cumulative_positive[predicted_positive])
        false_positive = int(predicted_positive - true_positive)
        false_negative = int(total_positive - true_positive)
        true_negative = int(total_negative - false_positive)
        positive_denominator = 2 * true_positive + false_positive + false_negative
        negative_denominator = 2 * true_negative + false_positive + false_negative
        positive_f1 = (
            2 * true_positive / positive_denominator if positive_denominator else 0.0
        )
        negative_f1 = (
            2 * true_negative / negative_denominator if negative_denominator else 0.0
        )
        macro_f1 = 0.5 * (positive_f1 + negative_f1)
        if predicted_positive == 0:
            threshold = float(np.nextafter(sorted_scores[0], np.inf))
        elif predicted_positive == len(scores):
            threshold = float(sorted_scores[-1])
        else:
            threshold = float(
                0.5 * (
                    sorted_scores[predicted_positive - 1]
                    + sorted_scores[predicted_positive]
                )
            )
        candidates.append((macro_f1, threshold))

    best_macro_f1, best_threshold = min(
        candidates,
        key=lambda item: (-item[0], abs(item[1] - 0.5), item[1]),
    )
    return {
        'threshold': float(best_threshold),
        'validation_macro_f1': float(best_macro_f1),
        'n_candidates': int(len(candidates)),
    }


def _metadata_strings(batch: dict, key: str, batch_size: int) -> list[str]:
    metadata = batch.get('meta')
    if not isinstance(metadata, dict) or key not in metadata:
        raise KeyError(f'batch metadata must contain {key!r} to save predictions')
    values = metadata[key]
    if torch.is_tensor(values):
        values = values.detach().cpu().tolist()
    elif isinstance(values, np.ndarray):
        values = values.tolist()
    elif isinstance(values, str):
        values = [values]
    else:
        values = list(values)
    if len(values) != batch_size:
        raise ValueError(
            f'metadata field {key!r} has {len(values)} values for batch size {batch_size}'
        )
    return [str(value) for value in values]


@torch.inference_mode()
def _predict_condition_output(
    model: nn.Module,
    loader: DataLoader,
    *,
    device: str,
    condition: str = 'clean',
    rotation_degrees: Optional[float] = None,
    use_bf16: bool = True,
    collect_metadata: bool = False,
) -> PredictionOutput:
    """Collect logits and labels for one clean, rotated, or missing condition."""
    if rotation_degrees is not None and condition != 'clean':
        raise ValueError('rotation_degrees and a missing condition cannot be combined')
    model.eval()
    all_logits = []
    all_labels = []
    all_sample_ids = []
    all_group_keys = []
    autocast_enabled = bool(use_bf16 and str(device).startswith('cuda'))

    for batch in loader:
        raw_x = batch['signal'].to(device, non_blocking=True)
        labels = batch['label'].to(device, non_blocking=True).long()
        if rotation_degrees is not None:
            angle = math.radians(float(rotation_degrees))
            view_x, component_mask = prepare_seismic_view(raw_x, angles_radians=angle)
        else:
            component_mask = fixed_condition_mask(
                condition,
                len(raw_x),
                device=raw_x.device,
            )
            view_x, component_mask = prepare_seismic_view(
                raw_x,
                component_mask=component_mask,
            )
        with torch.amp.autocast(
            device_type='cuda',
            dtype=torch.bfloat16,
            enabled=autocast_enabled,
        ):
            logits = _forward_model(model, view_x, component_mask)
        all_logits.append(logits.float().cpu().numpy())
        all_labels.append(labels.cpu().numpy())
        if collect_metadata:
            all_sample_ids.extend(_metadata_strings(batch, 'sample_id', len(raw_x)))
            all_group_keys.extend(_metadata_strings(batch, 'group_key', len(raw_x)))

    if not all_logits:
        raise ValueError('loader produced no batches')
    return PredictionOutput(
        logits=np.concatenate(all_logits),
        labels=np.concatenate(all_labels),
        sample_ids=np.asarray(all_sample_ids, dtype=str) if collect_metadata else None,
        group_keys=np.asarray(all_group_keys, dtype=str) if collect_metadata else None,
    )


def predict_condition(
    model: nn.Module,
    loader: DataLoader,
    **kwargs,
) -> tuple[np.ndarray, np.ndarray]:
    """Collect logits and labels while preserving the historical tuple API."""
    output = _predict_condition_output(model, loader, **kwargs)
    return output.logits, output.labels


def predict_condition_records(
    model: nn.Module,
    loader: DataLoader,
    **kwargs,
) -> PredictionOutput:
    """Collect predictions plus stable sample and event-group identifiers."""
    return _predict_condition_output(model, loader, collect_metadata=True, **kwargs)


def evaluate_condition(
    model: nn.Module,
    loader: DataLoader,
    **kwargs,
) -> dict:
    logits, labels = predict_condition(model, loader, **kwargs)
    return classification_metrics(logits, labels)


def _prediction_js(logits_a: np.ndarray, logits_b: np.ndarray) -> float:
    a = torch.from_numpy(np.asarray(logits_a))
    b = torch.from_numpy(np.asarray(logits_b))
    return float(jensen_shannon_divergence(a, b))


def evaluate_e2_matrix(
    model: nn.Module,
    loader: DataLoader,
    *,
    device: str,
    rotation_degrees: Sequence[int] = E2_ROTATION_DEGREES,
    use_bf16: bool = True,
    prediction_dir: Optional[str | Path] = None,
    clean_output: Optional[PredictionOutput] = None,
) -> dict:
    """Evaluate the sealed clean/rotation/missing-channel E2 matrix."""
    rotation_degrees = tuple(int(value) for value in rotation_degrees)
    if 0 not in rotation_degrees:
        raise ValueError('rotation_degrees must include 0 degrees as an audit condition')
    if not any(value != 0 for value in rotation_degrees):
        raise ValueError('rotation_degrees must include at least one nonzero angle')

    collect_metadata = prediction_dir is not None
    if clean_output is None:
        clean_output = _predict_condition_output(
            model,
            loader,
            device=device,
            condition='clean',
            use_bf16=use_bf16,
            collect_metadata=collect_metadata,
        )
    clean_logits = clean_output.logits
    clean_labels = clean_output.labels
    clean_metrics = classification_metrics(clean_logits, clean_labels)
    if prediction_dir is not None:
        save_prediction_artifact(
            clean_output,
            Path(prediction_dir) / 'clean.npz',
            condition='clean',
        )

    rotation_results = {}
    for degrees in rotation_degrees:
        output = _predict_condition_output(
            model,
            loader,
            device=device,
            rotation_degrees=degrees,
            use_bf16=use_bf16,
            collect_metadata=collect_metadata,
        )
        logits, labels = output.logits, output.labels
        if not np.array_equal(labels, clean_labels):
            raise RuntimeError('loader order changed between E2 condition passes')
        if collect_metadata and not np.array_equal(output.sample_ids, clean_output.sample_ids):
            raise RuntimeError('sample order changed between E2 condition passes')
        metrics = classification_metrics(logits, labels)
        metrics['prediction_js_from_clean'] = _prediction_js(clean_logits, logits)
        rotation_results[str(degrees)] = metrics
        if prediction_dir is not None:
            save_prediction_artifact(
                output,
                Path(prediction_dir) / f'rotation_{degrees:03d}.npz',
                condition=f'rotation_{degrees:03d}',
            )

    missing_results = {}
    for condition in MISSING_COMPONENT_PATTERNS:
        output = _predict_condition_output(
            model,
            loader,
            device=device,
            condition=condition,
            use_bf16=use_bf16,
            collect_metadata=collect_metadata,
        )
        logits, labels = output.logits, output.labels
        if not np.array_equal(labels, clean_labels):
            raise RuntimeError('loader order changed between E2 condition passes')
        if collect_metadata and not np.array_equal(output.sample_ids, clean_output.sample_ids):
            raise RuntimeError('sample order changed between E2 condition passes')
        missing_results[condition] = classification_metrics(logits, labels)
        if prediction_dir is not None:
            save_prediction_artifact(
                output,
                Path(prediction_dir) / f'{condition}.npz',
                condition=condition,
            )

    nonzero_rotations = [
        result['macro_f1']
        for degrees, result in rotation_results.items()
        if int(degrees) != 0
    ]
    rotation_mean = float(np.mean(nonzero_rotations))
    rotation_worst = float(np.min(nonzero_rotations))
    missing_1h_values = [
        missing_results['drop_n']['macro_f1'],
        missing_results['drop_e']['macro_f1'],
    ]
    missing_1h_mean = float(np.mean(missing_1h_values))
    missing_1h_worst = float(np.min(missing_1h_values))
    robust_f1 = float(np.mean([
        rotation_mean,
        missing_1h_mean,
        missing_results['drop_z']['macro_f1'],
        missing_results['z_only']['macro_f1'],
    ]))
    worst_condition_f1 = float(np.min([
        rotation_worst,
        missing_1h_worst,
        missing_results['drop_z']['macro_f1'],
        missing_results['z_only']['macro_f1'],
    ]))

    return {
        'clean': clean_metrics,
        'rotated_h': {
            'by_angle': rotation_results,
            'nonzero_mean_macro_f1': rotation_mean,
            'nonzero_worst_macro_f1': rotation_worst,
            'nonzero_angle_std_macro_f1': float(np.std(nonzero_rotations)),
        },
        'missing': missing_results,
        'summary': {
            'f1_robust': robust_f1,
            'average_absolute_drop': float(clean_metrics['macro_f1'] - robust_f1),
            'worst_condition_macro_f1': worst_condition_f1,
            'missing_1h_mean_macro_f1': missing_1h_mean,
            'missing_1h_worst_macro_f1': missing_1h_worst,
        },
    }


def _set_dataset_epoch(dataset, epoch: int) -> None:
    if isinstance(dataset, Subset):
        _set_dataset_epoch(dataset.dataset, epoch)
    elif hasattr(dataset, 'set_epoch'):
        dataset.set_epoch(epoch)


def _restore_trainable_state(
    model: nn.Module,
    state: dict[str, torch.Tensor],
    buffer_state: Optional[dict[str, torch.Tensor]] = None,
) -> None:
    parameters = dict(model.named_parameters())
    buffers = dict(model.named_buffers())
    with torch.no_grad():
        for name, value in state.items():
            parameters[name].copy_(value.to(
                device=parameters[name].device,
                dtype=parameters[name].dtype,
            ))
        for name, value in (buffer_state or {}).items():
            buffers[name].copy_(value.to(
                device=buffers[name].device,
                dtype=buffers[name].dtype,
            ))


def evaluate_seismic_classifier_checkpoint(
    model: nn.Module,
    test_loader: DataLoader,
    *,
    checkpoint_path: str | Path,
    device: str = 'cuda',
    use_bf16: bool = True,
    evaluate_robustness: bool = True,
    prediction_dir: Optional[str | Path] = None,
) -> dict:
    """Restore a training checkpoint and evaluate it without refitting."""
    checkpoint_path = Path(checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    required = {
        'trainable_state_dict',
        'training_mode',
        'seed',
        'best_epoch',
        'best_val_macro_f1',
    }
    missing_fields = required.difference(checkpoint)
    if missing_fields:
        raise ValueError(
            f'checkpoint {checkpoint_path} is missing fields: {sorted(missing_fields)}'
        )

    expected_parameters = {
        name for name, parameter in model.named_parameters() if parameter.requires_grad
    }
    checkpoint_parameters = set(checkpoint['trainable_state_dict'])
    if checkpoint_parameters != expected_parameters:
        raise ValueError(
            'checkpoint trainable parameter keys do not match the model: '
            f'missing={sorted(expected_parameters - checkpoint_parameters)}, '
            f'unexpected={sorted(checkpoint_parameters - expected_parameters)}'
        )
    expected_buffers = {name for name, _ in model.named_buffers()}
    buffer_state = checkpoint.get('buffer_state_dict')
    legacy_checkpoint_without_buffers = buffer_state is None
    if legacy_checkpoint_without_buffers:
        non_backbone_buffers = {
            name for name in expected_buffers if not name.startswith('base.')
        }
        if non_backbone_buffers:
            raise ValueError(
                'legacy checkpoint has no buffer state, but the evaluated head has '
                f'non-backbone buffers: {sorted(non_backbone_buffers)}'
            )
        buffer_state = {}
    else:
        checkpoint_buffers = set(buffer_state)
        missing = expected_buffers - checkpoint_buffers
        unexpected = checkpoint_buffers - expected_buffers
        # Released adapter checkpoints omit buffers of the frozen backbone
        # (``base.*``, e.g. rotary caches), which are rebuilt when the public
        # pretrained backbone is loaded. Any other mismatch is an error.
        if unexpected or any(not name.startswith('base.') for name in missing):
            raise ValueError(
                'checkpoint buffer keys do not match the model: '
                f'missing={sorted(expected_buffers - checkpoint_buffers)}, '
                f'unexpected={sorted(checkpoint_buffers - expected_buffers)}'
            )

    model.to(device)
    _restore_trainable_state(
        model,
        checkpoint['trainable_state_dict'],
        buffer_state,
    )
    n_trainable = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    n_total = sum(parameter.numel() for parameter in model.parameters())
    if str(device).startswith('cuda') and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    start_time = time.time()

    clean_output = _predict_condition_output(
        model,
        test_loader,
        device=device,
        condition='clean',
        use_bf16=use_bf16,
        collect_metadata=prediction_dir is not None,
    )
    clean_test = classification_metrics(clean_output.logits, clean_output.labels)
    e2_metrics = None
    if evaluate_robustness:
        e2_metrics = evaluate_e2_matrix(
            model,
            test_loader,
            device=device,
            use_bf16=use_bf16,
            prediction_dir=prediction_dir,
            clean_output=clean_output,
        )
    elif prediction_dir is not None:
        save_prediction_artifact(
            clean_output,
            Path(prediction_dir) / 'clean.npz',
            condition='clean',
        )

    peak_gpu_gb = None
    if str(device).startswith('cuda') and torch.cuda.is_available():
        peak_gpu_gb = float(torch.cuda.max_memory_allocated() / 1e9)
    return {
        'evaluation_only': True,
        'legacy_checkpoint_without_buffers': legacy_checkpoint_without_buffers,
        'source_checkpoint': str(checkpoint_path),
        'training_mode': str(checkpoint['training_mode']),
        'seed': int(checkpoint['seed']),
        'best_epoch': int(checkpoint['best_epoch']),
        'best_val_macro_f1': float(checkpoint['best_val_macro_f1']),
        'epochs_used': 0,
        'history': [],
        'test_clean': clean_test,
        'test_e2': e2_metrics,
        'n_trainable': int(n_trainable),
        'n_total': int(n_total),
        'train_seconds': 0.0,
        'evaluation_seconds': float(time.time() - start_time),
        'peak_gpu_gb': peak_gpu_gb,
        'prediction_dir': str(prediction_dir) if prediction_dir is not None else None,
    }


def train_seismic_classifier(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    *,
    device: str = 'cuda',
    training_mode: str = 'clean',
    lambda_js: float = 0.5,
    rotation_probability: float = 0.5,
    missing_patterns: Sequence[str] = tuple(MISSING_COMPONENT_PATTERNS),
    include_rotation_task_loss: bool = True,
    lr: float = 3e-4,
    weight_decay: float = 1e-4,
    epochs: int = 30,
    patience: int = 5,
    warmup_steps: int = 100,
    grad_clip: float = 1.0,
    use_bf16: bool = True,
    seed: int = 42,
    evaluate_robustness: bool = False,
    checkpoint_path: Optional[str | Path] = None,
    prediction_dir: Optional[str | Path] = None,
    verbose: bool = True,
) -> dict:
    """Train with source-validation clean Macro-F1 checkpoint selection."""
    if training_mode not in TRAINING_MODES:
        raise ValueError(f'training_mode must be one of {TRAINING_MODES}, got {training_mode!r}')
    if int(epochs) <= 0 or int(patience) <= 0:
        raise ValueError('epochs and patience must be positive')
    if len(train_loader) == 0:
        raise ValueError('train_loader must contain at least one batch')
    if float(lr) <= 0 or float(weight_decay) < 0:
        raise ValueError('lr must be positive and weight_decay must be nonnegative')
    if int(warmup_steps) < 0 or float(grad_clip) <= 0:
        raise ValueError('warmup_steps must be nonnegative and grad_clip must be positive')

    model.to(device)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not trainable:
        raise ValueError('model has no trainable parameters')
    trainable_names = {
        name for name, parameter in model.named_parameters() if parameter.requires_grad
    }
    n_trainable = sum(parameter.numel() for parameter in trainable)
    n_total = sum(parameter.numel() for parameter in model.parameters())
    optimizer = torch.optim.AdamW(trainable, lr=float(lr), weight_decay=float(weight_decay))
    total_steps = max(1, int(epochs) * len(train_loader))

    def lr_multiplier(step: int) -> float:
        if step < int(warmup_steps):
            return float(step + 1) / max(1, int(warmup_steps))
        progress = (step - int(warmup_steps)) / max(1, total_steps - int(warmup_steps))
        return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_multiplier)
    generator = torch.Generator().manual_seed(int(seed))
    autocast_enabled = bool(use_bf16 and str(device).startswith('cuda'))

    best_val_f1 = -float('inf')
    best_epoch = -1
    best_state = None
    best_buffer_state = None
    no_improvement = 0
    history = []
    if str(device).startswith('cuda') and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    start_time = time.time()

    for epoch in range(int(epochs)):
        _set_dataset_epoch(train_loader.dataset, epoch)
        model.train()
        totals = {'loss': 0.0, 'clean_ce': 0.0, 'augmented_ce': 0.0, 'js': 0.0}
        view_counts = {'clean': 0, 'rotation': 0, 'missing': 0}

        progress = tqdm(
            train_loader,
            desc=f'e{epoch + 1} train',
            leave=False,
            disable=not verbose,
        )
        for batch in progress:
            raw_x = batch['signal'].to(device, non_blocking=True)
            labels = batch['label'].to(device, non_blocking=True).long()
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(
                device_type='cuda',
                dtype=torch.bfloat16,
                enabled=autocast_enabled,
            ):
                loss, parts = robust_training_loss(
                    model,
                    raw_x,
                    labels,
                    training_mode=training_mode,
                    generator=generator,
                    lambda_js=lambda_js,
                    rotation_probability=rotation_probability,
                    missing_patterns=missing_patterns,
                    include_rotation_task_loss=include_rotation_task_loss,
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, float(grad_clip))
            optimizer.step()
            scheduler.step()

            totals['loss'] += float(loss.detach())
            for key in ('clean_ce', 'augmented_ce', 'js'):
                totals[key] += float(parts[key])
            view_counts[parts['view_kind']] += 1

        val_metrics = evaluate_condition(
            model,
            val_loader,
            device=device,
            condition='clean',
            use_bf16=use_bf16,
        )
        denominator = max(1, len(train_loader))
        epoch_record = {
            'epoch': epoch + 1,
            **{key: value / denominator for key, value in totals.items()},
            'view_counts': view_counts,
            'val_macro_f1': val_metrics['macro_f1'],
            'val_macro_auroc': val_metrics['macro_auroc'],
        }
        history.append(epoch_record)
        if verbose:
            print(
                f"[e{epoch + 1}] loss={epoch_record['loss']:.4f} "
                f"val_f1={val_metrics['macro_f1']:.4f} "
                f"val_auroc={val_metrics['macro_auroc']:.4f}"
            )

        if val_metrics['macro_f1'] > best_val_f1:
            best_val_f1 = val_metrics['macro_f1']
            best_epoch = epoch + 1
            best_state = {
                name: parameter.detach().cpu().clone()
                for name, parameter in model.named_parameters()
                if name in trainable_names
            }
            best_buffer_state = {
                name: buffer.detach().cpu().clone()
                for name, buffer in model.named_buffers()
            }
            no_improvement = 0
        else:
            no_improvement += 1
            if no_improvement >= int(patience):
                break

    if best_state is None:
        raise RuntimeError('training completed without a validation checkpoint')
    _restore_trainable_state(model, best_state, best_buffer_state)

    clean_output = _predict_condition_output(
        model,
        test_loader,
        device=device,
        condition='clean',
        use_bf16=use_bf16,
        collect_metadata=prediction_dir is not None,
    )
    clean_test = classification_metrics(clean_output.logits, clean_output.labels)
    e2_metrics = None
    if evaluate_robustness:
        e2_metrics = evaluate_e2_matrix(
            model,
            test_loader,
            device=device,
            use_bf16=use_bf16,
            prediction_dir=prediction_dir,
            clean_output=clean_output,
        )
    elif prediction_dir is not None:
        save_prediction_artifact(
            clean_output,
            Path(prediction_dir) / 'clean.npz',
            condition='clean',
        )

    elapsed = time.time() - start_time
    peak_gpu_gb = None
    if str(device).startswith('cuda') and torch.cuda.is_available():
        peak_gpu_gb = float(torch.cuda.max_memory_allocated() / 1e9)

    if checkpoint_path is not None:
        checkpoint_path = Path(checkpoint_path)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            'trainable_state_dict': best_state,
            'buffer_state_dict': best_buffer_state,
            'training_mode': training_mode,
            'seed': int(seed),
            'best_epoch': int(best_epoch),
            'best_val_macro_f1': float(best_val_f1),
            'include_rotation_task_loss': bool(include_rotation_task_loss),
        }, checkpoint_path)

    return {
        'training_mode': training_mode,
        'seed': int(seed),
        'best_epoch': int(best_epoch),
        'best_val_macro_f1': float(best_val_f1),
        'epochs_used': int(len(history)),
        'history': history,
        'test_clean': clean_test,
        'test_e2': e2_metrics,
        'n_trainable': int(n_trainable),
        'n_total': int(n_total),
        'train_seconds': float(elapsed),
        'peak_gpu_gb': peak_gpu_gb,
        'lambda_js': float(lambda_js),
        'rotation_probability': float(rotation_probability),
        'missing_patterns': list(missing_patterns),
        'include_rotation_task_loss': bool(include_rotation_task_loss),
        'lr': float(lr),
        'weight_decay': float(weight_decay),
        'prediction_dir': str(prediction_dir) if prediction_dir is not None else None,
    }
