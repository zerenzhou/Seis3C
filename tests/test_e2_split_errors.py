import unittest

import numpy as np
import pandas as pd

from scripts.analyze_e2_split_errors import (
    align_pnw_metadata, describe_pair, family_effects, FAMILIES,
)
from src.evaluation.seismic_bootstrap import PredictionArtifact


def artifact(predictions, order=None):
    labels = np.array([0, 0, 1, 1])
    logits = np.eye(2)[predictions]
    order = np.arange(4) if order is None else np.asarray(order)
    return PredictionArtifact(logits[order], labels[order],
                              np.array(['a', 'b', 'c', 'd'])[order],
                              np.array(['e1', 'e1', 'e2', 'e2'])[order], 'clean')


class SplitErrorTests(unittest.TestCase):
    def test_alignment_and_paired_error_counts(self):
        result = describe_pair(artifact([0, 1, 1, 0]), artifact([0, 0, 0, 0], [3, 1, 0, 2]))
        self.assertEqual(result['reference']['confusion_matrix'], [[1, 1], [1, 1]])
        self.assertEqual(result['candidate']['confusion_matrix'], [[2, 0], [2, 0]])
        self.assertEqual(result['paired_changes']['earthquake']['corrected'], 1)
        self.assertEqual(result['paired_changes']['explosion']['new_errors'], 1)
        self.assertAlmostEqual(result['candidate']['macro_f1'], 1 / 3)

    def test_changed_labels_are_rejected(self):
        ref = artifact([0, 1, 1, 0])
        cand = artifact([0, 1, 1, 0])
        cand.labels[0] = 1
        with self.assertRaisesRegex(ValueError, 'labels differ'):
            describe_pair(ref, cand)

    def test_robust_average_weights_families_not_views(self):
        conditions = {}
        for name, members in FAMILIES.items():
            for condition in members:
                conditions[condition] = {
                    'reference': {'macro_f1': 0.5},
                    'candidate': {'macro_f1': 0.9 if name == 'rotation' else 0.5},
                }
        effects = family_effects(conditions)
        self.assertAlmostEqual(effects['robust_average']['candidate'], 0.6)
        self.assertAlmostEqual(effects['robust_average']['delta'], 0.1)

    def test_metadata_join_validates_events_and_classes(self):
        prediction = PredictionArtifact(np.eye(2), np.array([0, 1]),
                                        np.array(['pnw:1', 'pnw:0']),
                                        np.array(['event:eq', 'event:ex']), 'clean')
        metadata = pd.DataFrame({'event_id': ['ex', 'eq'],
                                 'source_type': ['explosion', 'earthquake']})
        aligned = align_pnw_metadata(prediction, metadata)
        self.assertEqual(aligned.event_id.tolist(), ['eq', 'ex'])
        metadata.loc[0, 'event_id'] = 'wrong'
        with self.assertRaisesRegex(ValueError, 'event IDs'):
            align_pnw_metadata(prediction, metadata)


if __name__ == '__main__':
    unittest.main()
