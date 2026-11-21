import unittest

import numpy as np
import pandas as pd

from scripts.analyze_e1_polarity_errors import CLASSES, check_metadata, check_records
from scripts.analyze_e2_split_errors import describe_pair
from src.evaluation.seismic_bootstrap import PredictionArtifact


class PolarityErrorTests(unittest.TestCase):
    def artifact(self):
        return PredictionArtifact(np.eye(2), np.array([0, 1]),
                                  np.array(['pnw:1', 'pnw:0']),
                                  np.array(['event:b', 'event:a']), 'clean')

    def test_class_names_and_confusion(self):
        pair = describe_pair(self.artifact(), self.artifact(), class_names=CLASSES)
        self.assertEqual(pair['reference']['confusion_matrix'], [[1, 0], [0, 1]])
        self.assertEqual(pair['candidate']['classes']['positive']['f1'], 1)
        self.assertEqual(set(pair['paired_changes']), set(CLASSES))
        with self.assertRaises(ValueError):
            describe_pair(self.artifact(), self.artifact(), class_names=('positive', 'positive'))

    def test_catalog_join_and_label_order(self):
        metadata = pd.DataFrame({'event_id': ['a', 'b'],
                                 'trace_P_polarity': ['positive', 'negative']})
        check_metadata(self.artifact(), metadata)
        metadata.loc[0, 'trace_P_polarity'] = 'negative'
        with self.assertRaisesRegex(ValueError, 'polarity labels'):
            check_metadata(self.artifact(), metadata)
        metadata.loc[0, 'trace_P_polarity'] = 'positive'
        metadata.loc[0, 'event_id'] = 'wrong'
        with self.assertRaisesRegex(ValueError, 'event groups'):
            check_metadata(self.artifact(), metadata)

    def test_protocol_and_validation_selection(self):
        common = dict(stage='e1', task='polarity', backbone='sundial', seed=42,
                      class_names=list(CLASSES), window_anchor='p_arrival',
                      normalization='shared_3c_rms_after_view_transform',
                      balance_train=True, training_mode='clean', lambda_js=0.0,
                      n_train=10, n_val=2, n_test=2, lr=0.0003, weight_decay=0.0001,
                      epochs_used=1, best_epoch=1, best_val_macro_f1=0.8,
                      history=[dict(epoch=1, val_macro_f1=0.8,
                                    view_counts=dict(clean=1, rotation=0, missing=0))])
        records = [dict(common, method='concat_matched', n_trainable=999,
                        parameter_match_target=1000),
                   dict(common, method='seis3c', n_trainable=1000)]
        kwargs = dict(seed=42, backbone='sundial', counts=dict(train_balanced=10, val=2, test=2))
        self.assertAlmostEqual(check_records(records, **kwargs)['parameter_gap_percent'], -0.1)
        records[1]['best_epoch'] = 2
        with self.assertRaisesRegex(ValueError, 'Checkpoint'):
            check_records(records, **kwargs)
        records[1]['best_epoch'] = 1
        records[1]['normalization'] = 'zscore'
        with self.assertRaisesRegex(ValueError, 'normalization'):
            check_records(records, **kwargs)


if __name__ == '__main__':
    unittest.main()
