from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from scripts.audit_polarity_protocol import (
    audit_prediction_alignment,
    audit_split_entries,
)
from src.evaluation.seismic_bootstrap import PredictionArtifact


def _entries(split: str, groups: list[str]) -> pd.DataFrame:
    offset = {'train': 0, 'val': 100, 'test': 200}[split]
    return pd.DataFrame({
        'source': 'pnw',
        'sb_idx': np.arange(offset, offset + len(groups)),
        'source_type': np.where(np.arange(len(groups)) % 2, 'positive', 'negative'),
        'group_key': groups,
        'split': split,
    })


def _artifact(sample_ids, group_keys, labels) -> PredictionArtifact:
    logits = np.stack([1 - labels, labels], axis=1).astype(float)
    return PredictionArtifact(
        logits=logits,
        labels=labels.copy(),
        sample_ids=sample_ids.copy(),
        group_keys=group_keys.copy(),
        condition='clean',
    )


class SplitAuditTests(unittest.TestCase):
    def test_disjoint_event_splits_pass(self):
        report = audit_split_entries({
            'train': _entries('train', ['event:a', 'event:b']),
            'val': _entries('val', ['event:c', 'event:d']),
            'test': _entries('test', ['event:e', 'event:f']),
        })

        self.assertTrue(all(report['checks'].values()))

    def test_reused_event_fails_overlap_check(self):
        report = audit_split_entries({
            'train': _entries('train', ['event:a', 'event:b']),
            'val': _entries('val', ['event:b', 'event:c']),
            'test': _entries('test', ['event:d', 'event:e']),
        })

        self.assertFalse(report['checks']['event_groups_disjoint_across_splits'])
        self.assertEqual(report['event_group_overlaps']['train__val']['count'], 1)


class PredictionAuditTests(unittest.TestCase):
    def setUp(self):
        self.sample_ids = np.asarray(['pnw:1', 'pnw:2', 'pnw:3'])
        self.group_keys = np.asarray(['event:a', 'event:b', 'event:c'])
        self.labels = np.asarray([0, 1, 0], dtype=np.int64)

    def test_exact_registry_alignment_passes(self):
        artifact = _artifact(self.sample_ids, self.group_keys, self.labels)
        report = audit_prediction_alignment(
            self.sample_ids,
            self.group_keys,
            self.labels,
            {'seis3c': artifact, 'concat_matched': artifact},
        )

        self.assertTrue(all(report['checks'].values()))

    def test_permuted_predictions_fail_exact_order(self):
        order = np.asarray([2, 0, 1])
        artifact = _artifact(
            self.sample_ids[order],
            self.group_keys[order],
            self.labels[order],
        )
        report = audit_prediction_alignment(
            self.sample_ids,
            self.group_keys,
            self.labels,
            {'seis3c': artifact},
        )

        self.assertFalse(report['checks']['all_methods_match_test_registry'])
        self.assertFalse(report['per_method']['seis3c']['sample_ids_exact'])


if __name__ == '__main__':
    unittest.main()
