from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from scripts.run_e1_e2_seis3c import METHODS, _aggregate


class AblationMethodConfigTests(unittest.TestCase):
    def test_ablation_variants_keep_robust_training_and_change_one_mechanism(self):
        no_component_id = METHODS['seis3c_no_component_id_robust']
        no_mask_aware = METHODS['seis3c_no_mask_aware_robust']

        self.assertEqual(no_component_id['training_mode'], 'robust')
        self.assertFalse(no_component_id['use_component_embedding'])
        self.assertNotIn('use_mask_awareness', no_component_id)
        self.assertEqual(no_mask_aware['training_mode'], 'robust')
        self.assertFalse(no_mask_aware['use_mask_awareness'])
        self.assertNotIn('use_component_embedding', no_mask_aware)

    def test_objective_ablation_variants_change_exactly_one_training_term(self):
        no_rotation_task = METHODS['seis3c_no_rotation_task_loss_robust']
        no_js = METHODS['seis3c_no_js_robust']
        no_channel_mask = METHODS['seis3c_no_channel_mask_robust']

        self.assertEqual(no_rotation_task['training_mode'], 'robust')
        self.assertFalse(no_rotation_task['include_rotation_task_loss'])
        self.assertIsNone(no_rotation_task['lambda_js'])

        self.assertEqual(no_js['training_mode'], 'robust')
        self.assertEqual(no_js['lambda_js'], 0.0)
        self.assertNotIn('include_rotation_task_loss', no_js)

        self.assertEqual(no_channel_mask['training_mode'], 'rotation')
        self.assertIsNone(no_channel_mask['lambda_js'])
        self.assertNotIn('include_rotation_task_loss', no_channel_mask)


class AggregateIncrementalResultsTests(unittest.TestCase):
    def test_incremental_run_preserves_existing_methods_in_summary(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_root = Path(temporary_directory)
            per_split = output_root / 'per_split'
            per_split.mkdir()
            for method, macro_f1 in [('concat', 0.7), ('seis3c', 0.8)]:
                result = {
                    'method': method,
                    'test_clean': {'macro_f1': macro_f1, 'macro_auroc': 0.9},
                    'test_e2': None,
                    'n_trainable': 10,
                }
                (per_split / f'{method}__seed42.json').write_text(
                    json.dumps(result),
                    encoding='utf-8',
                )

            _aggregate(output_root, methods=['seis3c'], seeds=[42])

            summary = json.loads(
                (output_root / 'summary.json').read_text(encoding='utf-8')
            )
            self.assertEqual(
                [record['method'] for record in summary],
                ['concat', 'seis3c'],
            )

    def test_incremental_run_aggregates_existing_unrequested_seeds(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_root = Path(temporary_directory)
            per_split = output_root / 'per_split'
            per_split.mkdir()
            for seed, macro_f1 in [(42, 0.7), (123, 0.9)]:
                result = {
                    'method': 'seis3c',
                    'test_clean': {'macro_f1': macro_f1, 'macro_auroc': 0.9},
                    'test_e2': None,
                    'n_trainable': 10,
                }
                (per_split / f'seis3c__seed{seed}.json').write_text(
                    json.dumps(result),
                    encoding='utf-8',
                )

            _aggregate(output_root, methods=['seis3c'], seeds=[42])

            summary = json.loads(
                (output_root / 'summary.json').read_text(encoding='utf-8')
            )
            self.assertEqual(summary[0]['n_seeds'], 2)
            self.assertAlmostEqual(summary[0]['clean_macro_f1_mean'], 0.8)


if __name__ == '__main__':
    unittest.main()
