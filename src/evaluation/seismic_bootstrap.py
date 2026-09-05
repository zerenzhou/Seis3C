"""Paired event-cluster bootstrap for E1/E2 seismic comparisons."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Optional

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score


SUPPORTED_METRICS = ('macro_f1', 'macro_auroc', 'balanced_accuracy', 'accuracy')
E2_NONZERO_ROTATIONS = tuple(f'rotation_{degrees:03d}' for degrees in range(30, 360, 30))
E2_MISSING_CONDITIONS = ('drop_n', 'drop_e', 'drop_z', 'z_only')
E2_REQUIRED_CONDITIONS = ('clean', *E2_NONZERO_ROTATIONS, *E2_MISSING_CONDITIONS)


@dataclass(frozen=True)
class PredictionArtifact:
    logits: np.ndarray
    labels: np.ndarray
    sample_ids: np.ndarray
    group_keys: np.ndarray
    condition: str

    @property
    def n_samples(self) -> int:
        return int(len(self.labels))


def _validate_artifact(artifact: PredictionArtifact, *, source: str) -> None:
    n_samples = len(artifact.labels)
    if n_samples == 0:
        raise ValueError(f'{source}: prediction artifact must not be empty')
    if artifact.logits.ndim != 2:
        raise ValueError(f'{source}: logits must have shape (N, K), got {artifact.logits.shape}')
    if artifact.labels.shape != (n_samples,):
        raise ValueError(f'{source}: labels must have shape (N,), got {artifact.labels.shape}')
    if artifact.logits.shape[0] != n_samples:
        raise ValueError(f'{source}: logits and labels have different sample counts')
    if artifact.sample_ids.shape != (n_samples,) or artifact.group_keys.shape != (n_samples,):
        raise ValueError(f'{source}: sample_ids/group_keys must each have shape (N,)')
    if np.unique(artifact.sample_ids).size != n_samples:
        raise ValueError(f'{source}: sample_ids must be unique')
    if not np.isfinite(artifact.logits).all():
        raise ValueError(f'{source}: logits contain non-finite values')


def load_prediction_artifact(path: str | Path) -> PredictionArtifact:
    """Load and validate one artifact produced by the E1/E2 runner."""
    path = Path(path)
    with np.load(path, allow_pickle=False) as arrays:
        required = {'logits', 'labels', 'sample_ids', 'group_keys', 'condition'}
        missing = required.difference(arrays.files)
        if missing:
            raise KeyError(f'{path}: missing prediction arrays {sorted(missing)}')
        artifact = PredictionArtifact(
            logits=np.asarray(arrays['logits'], dtype=np.float64),
            labels=np.asarray(arrays['labels'], dtype=np.int64),
            sample_ids=np.asarray(arrays['sample_ids'], dtype=str),
            group_keys=np.asarray(arrays['group_keys'], dtype=str),
            condition=str(np.asarray(arrays['condition']).item()),
        )
    _validate_artifact(artifact, source=str(path))
    return artifact


def _reorder_artifact(artifact: PredictionArtifact, indices: np.ndarray) -> PredictionArtifact:
    return PredictionArtifact(
        logits=artifact.logits[indices],
        labels=artifact.labels[indices],
        sample_ids=artifact.sample_ids[indices],
        group_keys=artifact.group_keys[indices],
        condition=artifact.condition,
    )


def align_prediction_artifacts(
    reference: PredictionArtifact,
    candidate: PredictionArtifact,
) -> tuple[PredictionArtifact, PredictionArtifact]:
    """Align candidate rows to reference IDs and verify paired labels/groups."""
    _validate_artifact(reference, source='reference')
    _validate_artifact(candidate, source='candidate')
    if reference.logits.shape[1] != candidate.logits.shape[1]:
        raise ValueError('reference and candidate have different class counts')

    candidate_index = {sample_id: index for index, sample_id in enumerate(candidate.sample_ids)}
    if set(reference.sample_ids) != set(candidate.sample_ids):
        missing = sorted(set(reference.sample_ids).difference(candidate_index))[:5]
        extra = sorted(set(candidate.sample_ids).difference(reference.sample_ids))[:5]
        raise ValueError(f'prediction sample sets differ; missing={missing}, extra={extra}')
    order = np.asarray([candidate_index[sample_id] for sample_id in reference.sample_ids])
    candidate = _reorder_artifact(candidate, order)

    if not np.array_equal(reference.labels, candidate.labels):
        raise ValueError('paired prediction labels differ after sample alignment')
    if not np.array_equal(reference.group_keys, candidate.group_keys):
        raise ValueError('paired prediction group keys differ after sample alignment')
    return reference, candidate


def _probabilities(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    probabilities = np.exp(shifted)
    return probabilities / probabilities.sum(axis=1, keepdims=True)


def _macro_f1(
    labels: np.ndarray,
    predictions: np.ndarray,
    n_classes: int,
    sample_weight: Optional[np.ndarray] = None,
) -> float:
    weights = (
        np.ones(len(labels), dtype=np.float64)
        if sample_weight is None
        else np.asarray(sample_weight, dtype=np.float64)
    )
    scores = []
    for class_index in range(int(n_classes)):
        true_class = labels == class_index
        predicted_class = predictions == class_index
        true_positive = weights[true_class & predicted_class].sum()
        false_positive = weights[~true_class & predicted_class].sum()
        false_negative = weights[true_class & ~predicted_class].sum()
        denominator = 2 * true_positive + false_positive + false_negative
        scores.append(0.0 if denominator == 0 else 2 * true_positive / denominator)
    return float(np.mean(scores))


def _score(
    artifact: PredictionArtifact,
    metric: str,
    sample_weight: Optional[np.ndarray] = None,
) -> float:
    if metric not in SUPPORTED_METRICS:
        raise ValueError(f'metric must be one of {SUPPORTED_METRICS}, got {metric!r}')
    predictions = artifact.logits.argmax(axis=1)
    if metric == 'macro_f1':
        return _macro_f1(
            artifact.labels,
            predictions,
            artifact.logits.shape[1],
            sample_weight,
        )
    if metric == 'accuracy':
        return float(accuracy_score(
            artifact.labels,
            predictions,
            sample_weight=sample_weight,
        ))
    if metric == 'balanced_accuracy':
        return float(balanced_accuracy_score(
            artifact.labels,
            predictions,
            sample_weight=sample_weight,
        ))

    probabilities = _probabilities(artifact.logits)
    one_hot = np.eye(artifact.logits.shape[1], dtype=np.int64)[artifact.labels]
    per_class = []
    for class_index in range(artifact.logits.shape[1]):
        binary_labels = one_hot[:, class_index]
        positive_weight = (
            binary_labels.sum()
            if sample_weight is None
            else np.asarray(sample_weight)[binary_labels == 1].sum()
        )
        negative_weight = (
            (1 - binary_labels).sum()
            if sample_weight is None
            else np.asarray(sample_weight)[binary_labels == 0].sum()
        )
        if positive_weight == 0 or negative_weight == 0:
            return float('nan')
        per_class.append(roc_auc_score(
            binary_labels,
            probabilities[:, class_index],
            sample_weight=sample_weight,
        ))
    return float(np.mean(per_class))


def _cluster_structure(group_keys: np.ndarray) -> tuple[np.ndarray, int]:
    _, inverse = np.unique(group_keys, return_inverse=True)
    return inverse, int(inverse.max() + 1)


def _effect_summary(
    samples: np.ndarray,
    *,
    point_effect: float,
    confidence: float,
) -> dict:
    samples = np.asarray(samples, dtype=np.float64)
    samples = samples[np.isfinite(samples)]
    if not len(samples):
        raise RuntimeError('no finite bootstrap effects were produced')
    alpha = 1.0 - float(confidence)
    ci_low, ci_high = np.quantile(samples, [alpha / 2, 1 - alpha / 2])
    return {
        'point_effect': float(point_effect),
        'ci_low': float(ci_low),
        'ci_high': float(ci_high),
        'confidence': float(confidence),
        'n_valid_resamples': int(len(samples)),
        'probability_effect_gt_zero': float(np.mean(samples > 0)),
        'ci_excludes_zero': bool(ci_low > 0 or ci_high < 0),
    }


def paired_event_cluster_bootstrap(
    reference: PredictionArtifact,
    candidate: PredictionArtifact,
    *,
    metric: str = 'macro_f1',
    n_resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 42,
    return_effect_samples: bool = False,
) -> dict:
    """Bootstrap candidate-minus-reference effects using paired group weights."""
    if int(n_resamples) <= 0:
        raise ValueError('n_resamples must be positive')
    if not 0 < float(confidence) < 1:
        raise ValueError('confidence must be in (0, 1)')
    if reference.condition != candidate.condition:
        raise ValueError(
            f'paired conditions differ: {reference.condition!r} vs {candidate.condition!r}'
        )
    reference, candidate = align_prediction_artifacts(reference, candidate)
    group_index, n_groups = _cluster_structure(reference.group_keys)
    rng = np.random.default_rng(int(seed))

    reference_score = _score(reference, metric)
    candidate_score = _score(candidate, metric)
    effects = np.empty(int(n_resamples), dtype=np.float64)
    probabilities = np.full(n_groups, 1.0 / n_groups)
    for index in range(int(n_resamples)):
        group_counts = rng.multinomial(n_groups, probabilities)
        sample_weight = group_counts[group_index]
        effects[index] = (
            _score(candidate, metric, sample_weight)
            - _score(reference, metric, sample_weight)
        )

    result = {
        'metric': metric,
        'effect_direction': 'candidate_minus_reference',
        'reference_score': float(reference_score),
        'candidate_score': float(candidate_score),
        'n_samples': reference.n_samples,
        'n_groups': n_groups,
        'n_resamples': int(n_resamples),
        'seed': int(seed),
        **_effect_summary(
            effects,
            point_effect=candidate_score - reference_score,
            confidence=confidence,
        ),
    }
    if return_effect_samples:
        result['_effect_samples'] = effects
    return result


def event_cluster_bootstrap(
    artifact: PredictionArtifact,
    *,
    metric: str = 'macro_f1',
    n_resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 42,
) -> dict:
    """Estimate one model score interval by resampling event/group keys."""
    if int(n_resamples) <= 0:
        raise ValueError('n_resamples must be positive')
    if not 0 < float(confidence) < 1:
        raise ValueError('confidence must be in (0, 1)')
    _validate_artifact(artifact, source='artifact')
    group_index, n_groups = _cluster_structure(artifact.group_keys)
    rng = np.random.default_rng(int(seed))
    probabilities = np.full(n_groups, 1.0 / n_groups)
    scores = np.empty(int(n_resamples), dtype=np.float64)
    for index in range(int(n_resamples)):
        group_counts = rng.multinomial(n_groups, probabilities)
        scores[index] = _score(artifact, metric, group_counts[group_index])
    scores = scores[np.isfinite(scores)]
    if not len(scores):
        raise RuntimeError('no finite bootstrap scores were produced')
    alpha = 1.0 - float(confidence)
    ci_low, ci_high = np.quantile(scores, [alpha / 2, 1 - alpha / 2])
    return {
        'metric': metric,
        'point_score': float(_score(artifact, metric)),
        'ci_low': float(ci_low),
        'ci_high': float(ci_high),
        'confidence': float(confidence),
        'n_samples': artifact.n_samples,
        'n_groups': n_groups,
        'n_resamples': int(n_resamples),
        'n_valid_resamples': int(len(scores)),
        'seed': int(seed),
    }


def _load_aligned_condition_pairs(
    reference_dir: str | Path,
    candidate_dir: str | Path,
) -> tuple[PredictionArtifact, dict[str, PredictionArtifact], dict[str, PredictionArtifact]]:
    reference_dir = Path(reference_dir)
    candidate_dir = Path(candidate_dir)
    canonical = load_prediction_artifact(reference_dir / 'clean.npz')
    references = {}
    candidates = {}
    for condition in E2_REQUIRED_CONDITIONS:
        reference = load_prediction_artifact(reference_dir / f'{condition}.npz')
        candidate = load_prediction_artifact(candidate_dir / f'{condition}.npz')
        if reference.condition != condition or candidate.condition != condition:
            raise ValueError(
                f'condition metadata mismatch for {condition!r}: '
                f'{reference.condition!r}, {candidate.condition!r}'
            )
        _, reference = align_prediction_artifacts(canonical, reference)
        reference, candidate = align_prediction_artifacts(reference, candidate)
        references[condition] = reference
        candidates[condition] = candidate
    return canonical, references, candidates


def _group_confusion_stack(
    artifacts: Mapping[str, PredictionArtifact],
    group_index: np.ndarray,
    n_groups: int,
) -> np.ndarray:
    """Return ``(condition, group, true_class, predicted_class)`` counts."""
    n_classes = artifacts['clean'].logits.shape[1]
    stacks = []
    for condition in E2_REQUIRED_CONDITIONS:
        artifact = artifacts[condition]
        predictions = artifact.logits.argmax(axis=1)
        encoded = (
            group_index * n_classes * n_classes
            + artifact.labels * n_classes
            + predictions
        )
        confusion = np.bincount(
            encoded,
            minlength=n_groups * n_classes * n_classes,
        ).reshape(n_groups, n_classes, n_classes)
        stacks.append(confusion)
    return np.stack(stacks).astype(np.float32, copy=False)


def _macro_f1_from_confusions(confusions: np.ndarray) -> np.ndarray:
    """Compute Macro-F1 over the final true/predicted class dimensions."""
    true_positive = np.diagonal(confusions, axis1=-2, axis2=-1)
    false_positive = confusions.sum(axis=-2) - true_positive
    false_negative = confusions.sum(axis=-1) - true_positive
    denominator = 2 * true_positive + false_positive + false_negative
    per_class = np.divide(
        2 * true_positive,
        denominator,
        out=np.zeros_like(true_positive, dtype=np.float64),
        where=denominator != 0,
    )
    return per_class.mean(axis=-1)


def _batched_e2_scores(
    confusion_stack: np.ndarray,
    group_counts: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute all E2 summaries for one or many group-weight vectors."""
    if group_counts.ndim == 1:
        group_counts = group_counts[None, :]
    n_conditions, _, n_classes, _ = confusion_stack.shape
    flattened = confusion_stack.transpose(0, 2, 3, 1).reshape(
        n_conditions * n_classes * n_classes,
        -1,
    )
    aggregated = group_counts.astype(np.float32, copy=False) @ flattened.T
    aggregated = aggregated.reshape(-1, n_conditions, n_classes, n_classes)
    condition_f1 = _macro_f1_from_confusions(aggregated)
    condition_index = {
        condition: index for index, condition in enumerate(E2_REQUIRED_CONDITIONS)
    }
    rotation_mean = condition_f1[:, [
        condition_index[condition] for condition in E2_NONZERO_ROTATIONS
    ]].mean(axis=1)
    missing_1h_mean = condition_f1[:, [
        condition_index['drop_n'],
        condition_index['drop_e'],
    ]].mean(axis=1)
    robust_f1 = np.stack([
        rotation_mean,
        missing_1h_mean,
        condition_f1[:, condition_index['drop_z']],
        condition_f1[:, condition_index['z_only']],
    ], axis=1).mean(axis=1)
    clean_f1 = condition_f1[:, condition_index['clean']]
    return {
        'clean_macro_f1': clean_f1,
        'f1_robust': robust_f1,
        'average_absolute_drop': clean_f1 - robust_f1,
    }


def paired_e2_cluster_bootstrap(
    reference_dir: str | Path,
    candidate_dir: str | Path,
    *,
    n_resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 42,
) -> dict:
    """Paired cluster bootstrap for E2 robust F1 and drop reduction."""
    if int(n_resamples) <= 0:
        raise ValueError('n_resamples must be positive')
    if not 0 < float(confidence) < 1:
        raise ValueError('confidence must be in (0, 1)')
    canonical, references, candidates = _load_aligned_condition_pairs(
        reference_dir,
        candidate_dir,
    )
    group_index, n_groups = _cluster_structure(canonical.group_keys)
    reference_confusions = _group_confusion_stack(references, group_index, n_groups)
    candidate_confusions = _group_confusion_stack(candidates, group_index, n_groups)
    point_group_counts = np.ones(n_groups, dtype=np.float32)
    reference_point_arrays = _batched_e2_scores(
        reference_confusions,
        point_group_counts,
    )
    candidate_point_arrays = _batched_e2_scores(
        candidate_confusions,
        point_group_counts,
    )
    reference_point = {
        key: float(values[0]) for key, values in reference_point_arrays.items()
    }
    candidate_point = {
        key: float(values[0]) for key, values in candidate_point_arrays.items()
    }
    rng = np.random.default_rng(int(seed))
    probabilities = np.full(n_groups, 1.0 / n_groups)
    bootstrap_group_counts = rng.multinomial(
        n_groups,
        probabilities,
        size=int(n_resamples),
    )
    reference_bootstrap = _batched_e2_scores(
        reference_confusions,
        bootstrap_group_counts,
    )
    candidate_bootstrap = _batched_e2_scores(
        candidate_confusions,
        bootstrap_group_counts,
    )
    robust_effects = (
        candidate_bootstrap['f1_robust'] - reference_bootstrap['f1_robust']
    )
    drop_reductions = (
        reference_bootstrap['average_absolute_drop']
        - candidate_bootstrap['average_absolute_drop']
    )
    clean_effects = (
        candidate_bootstrap['clean_macro_f1']
        - reference_bootstrap['clean_macro_f1']
    )

    return {
        'effect_directions': {
            'f1_robust': 'candidate_minus_reference',
            'drop_reduction': 'reference_drop_minus_candidate_drop',
            'clean_macro_f1': 'candidate_minus_reference',
        },
        'reference': reference_point,
        'candidate': candidate_point,
        'n_samples': canonical.n_samples,
        'n_groups': n_groups,
        'n_resamples': int(n_resamples),
        'seed': int(seed),
        'effects': {
            'f1_robust': _effect_summary(
                robust_effects,
                point_effect=(
                    candidate_point['f1_robust'] - reference_point['f1_robust']
                ),
                confidence=confidence,
            ),
            'drop_reduction': _effect_summary(
                drop_reductions,
                point_effect=(
                    reference_point['average_absolute_drop']
                    - candidate_point['average_absolute_drop']
                ),
                confidence=confidence,
            ),
            'clean_macro_f1': _effect_summary(
                clean_effects,
                point_effect=(
                    candidate_point['clean_macro_f1'] - reference_point['clean_macro_f1']
                ),
                confidence=confidence,
            ),
        },
    }
