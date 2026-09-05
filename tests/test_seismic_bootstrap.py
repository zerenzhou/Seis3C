from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from src.evaluation.seismic_bootstrap import (
    E2_REQUIRED_CONDITIONS,
    PredictionArtifact,
    align_prediction_artifacts,
    event_cluster_bootstrap,
    load_prediction_artifact,
    paired_e2_cluster_bootstrap,
    paired_event_cluster_bootstrap,
)
from src.finetune.seismic_classify import PredictionOutput, save_prediction_artifact


def make_artifact(logits, labels, *, condition='clean', order=None):
    labels = np.asarray(labels, dtype=np.int64)
    sample_ids = np.asarray([f'sample:{index}' for index in range(len(labels))])
    group_keys = np.asarray([f'event:{index // 2}' for index in range(len(labels))])
    logits = np.asarray(logits, dtype=np.float64)
    if order is not None:
        logits = logits[order]
        labels = labels[order]
        sample_ids = sample_ids[order]
        group_keys = group_keys[order]
    return PredictionArtifact(logits, labels, sample_ids, group_keys, condition)


class ArtifactTests(unittest.TestCase):
    def test_alignment_reorders_candidate_by_sample_id(self):
        labels = np.arange(12) % 2
        logits = np.stack([1 - labels, labels], axis=1) * 4
        order = np.asarray([5, 2, 11, 0, 8, 1, 9, 3, 10, 4, 7, 6])
        reference = make_artifact(logits, labels)
        candidate = make_artifact(logits, labels, order=order)

        aligned_reference, aligned_candidate = align_prediction_artifacts(
            reference,
            candidate,
        )

        np.testing.assert_array_equal(aligned_reference.sample_ids, aligned_candidate.sample_ids)
        np.testing.assert_array_equal(aligned_reference.logits, aligned_candidate.logits)

    def test_saved_artifact_round_trip_disables_pickle(self):
        labels = np.arange(8) % 2
        logits = np.stack([1 - labels, labels], axis=1) * 3
        artifact = make_artifact(logits, labels)
        output = PredictionOutput(
            artifact.logits,
            artifact.labels,
            artifact.sample_ids,
            artifact.group_keys,
        )

        with TemporaryDirectory() as directory:
            path = save_prediction_artifact(
                output,
                Path(directory) / 'clean.npz',
                condition='clean',
            )
            loaded = load_prediction_artifact(path)

        np.testing.assert_array_equal(loaded.logits, artifact.logits)
        np.testing.assert_array_equal(loaded.sample_ids, artifact.sample_ids)
        self.assertEqual(loaded.condition, 'clean')


class PairedBootstrapTests(unittest.TestCase):
    def setUp(self):
        self.labels = np.repeat(np.arange(2), 20)
        self.perfect_logits = np.stack([1 - self.labels, self.labels], axis=1) * 6
        self.constant_logits = np.tile(np.asarray([[2.0, -1.0]]), (len(self.labels), 1))

    def test_paired_cluster_bootstrap_detects_positive_macro_f1_effect(self):
        reference = make_artifact(self.constant_logits, self.labels)
        candidate = make_artifact(self.perfect_logits, self.labels)

        result = paired_event_cluster_bootstrap(
            reference,
            candidate,
            n_resamples=300,
            seed=77,
        )

        self.assertGreater(result['point_effect'], 0)
        self.assertGreater(result['ci_low'], 0)
        self.assertTrue(result['ci_excludes_zero'])
        self.assertEqual(result['n_groups'], 20)

    def test_bootstrap_is_reproducible(self):
        reference = make_artifact(self.constant_logits, self.labels)
        candidate = make_artifact(self.perfect_logits, self.labels)
        kwargs = dict(n_resamples=100, seed=9)

        result_a = paired_event_cluster_bootstrap(reference, candidate, **kwargs)
        result_b = paired_event_cluster_bootstrap(reference, candidate, **kwargs)

        self.assertEqual(result_a, result_b)

    def test_bootstrap_can_return_effect_samples_for_split_aggregation(self):
        reference = make_artifact(self.constant_logits, self.labels)
        candidate = make_artifact(self.perfect_logits, self.labels)

        result = paired_event_cluster_bootstrap(
            reference,
            candidate,
            n_resamples=100,
            seed=9,
            return_effect_samples=True,
        )

        self.assertEqual(result['_effect_samples'].shape, (100,))
        self.assertGreater(result['_effect_samples'].min(), 0)

    def test_single_model_event_cluster_interval(self):
        artifact = make_artifact(self.perfect_logits, self.labels)

        result = event_cluster_bootstrap(
            artifact,
            n_resamples=100,
            seed=11,
        )

        self.assertEqual(result['point_score'], 1.0)
        self.assertGreater(result['ci_low'], 0.9)
        self.assertEqual(result['n_groups'], 20)

    def test_e2_composite_uses_shared_cluster_resamples(self):
        labels = self.labels
        reference_clean = self.perfect_logits
        reference_degraded = self.constant_logits
        candidate_logits = self.perfect_logits

        with TemporaryDirectory() as directory:
            reference_dir = Path(directory) / 'reference'
            candidate_dir = Path(directory) / 'candidate'
            for condition in E2_REQUIRED_CONDITIONS:
                reference_logits = (
                    reference_clean if condition == 'clean' else reference_degraded
                )
                for path, logits in (
                    (reference_dir / f'{condition}.npz', reference_logits),
                    (candidate_dir / f'{condition}.npz', candidate_logits),
                ):
                    artifact = make_artifact(logits, labels, condition=condition)
                    save_prediction_artifact(
                        PredictionOutput(
                            artifact.logits,
                            artifact.labels,
                            artifact.sample_ids,
                            artifact.group_keys,
                        ),
                        path,
                        condition=condition,
                    )

            result = paired_e2_cluster_bootstrap(
                reference_dir,
                candidate_dir,
                n_resamples=200,
                seed=5,
            )

        self.assertGreater(result['effects']['f1_robust']['ci_low'], 0)
        self.assertGreater(result['effects']['drop_reduction']['ci_low'], 0)
        self.assertEqual(result['effects']['clean_macro_f1']['point_effect'], 0)


if __name__ == '__main__':
    unittest.main()
