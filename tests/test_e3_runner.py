from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from scripts.run_e3_cross_dataset import _aggregate


def _result(method: str, seed: int, target_auroc: float) -> dict:
    return {
        'direction': 'stead_to_pnw',
        'backbone': 'sundial',
        'method': method,
        'seed': seed,
        'source_test': {'macro_auroc': 0.9},
        'target_test': {
            'macro_auroc': target_auroc,
            'macro_f1': target_auroc - 0.1,
        },
        'transfer': {'auroc_absolute_drop': 0.9 - target_auroc},
        'n_trainable': 10,
    }


class E3AggregateTests(unittest.TestCase):
    def test_aggregate_discovers_all_existing_seeds_and_methods(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_root = Path(temporary_directory)
            per_split = output_root / 'per_split'
            per_split.mkdir()
            records = [
                _result('concat_matched_robust', 42, 0.7),
                _result('concat_matched_robust', 123, 0.9),
                _result('seis3c_robust', 42, 0.95),
            ]
            for record in records:
                path = per_split / f"{record['method']}__seed{record['seed']}.json"
                path.write_text(json.dumps(record), encoding='utf-8')

            _aggregate(output_root)

            summary = json.loads(
                (output_root / 'summary.json').read_text(encoding='utf-8')
            )
            self.assertEqual(
                [record['method'] for record in summary],
                ['concat_matched_robust', 'seis3c_robust'],
            )
            self.assertEqual(summary[0]['n_seeds'], 2)
            self.assertAlmostEqual(summary[0]['target_test_auroc_mean'], 0.8)

    def test_aggregate_rejects_mixed_directions(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_root = Path(temporary_directory)
            per_split = output_root / 'per_split'
            per_split.mkdir()
            first = _result('seis3c_robust', 42, 0.8)
            second = _result('seis3c_robust', 123, 0.9)
            second['direction'] = 'pnw_to_stead'
            for record in (first, second):
                path = per_split / f"{record['method']}__seed{record['seed']}.json"
                path.write_text(json.dumps(record), encoding='utf-8')

            with self.assertRaisesRegex(RuntimeError, 'mixes experiment protocols'):
                _aggregate(output_root)


if __name__ == '__main__':
    unittest.main()
