import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.data import ROOT, write_csv, write_json
from verify_outputs import archive_verified_results, main, read_csv


class ArchivingTests(unittest.TestCase):
    def fixture(self, root, profile='full'):
        base = root / 'outputs' / profile
        rows = []
        for dataset in ['food', 'imagenette']:
            run_id = f'{dataset}-run'
            write_json(base / dataset / run_id / 'config.json',
                       {'dataset': dataset, 'config': {'profile': profile, 'seed': 42}})
            for feature in ['hsv', 'bow']:
                for classifier in ['knn', 'svm']:
                    for stage in ['validate', 'final']:
                        rows.append(dict(dataset=dataset, profile=profile, run_id=run_id,
                                         feature=feature, classifier=classifier, stage=stage,
                                         accuracy=0.5, macro_f1=0.4))
        write_csv(base / 'latest_summary.csv', rows)
        return base, rows

    def test_archive_contains_eight_test_rows_and_preserves_history(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as temp:
            root = Path(temp)
            base, rows = self.fixture(root)
            first = archive_verified_results(base, rows, root / 'results')
            self.assertEqual(len(read_csv(first / 'test_metrics.csv')), 8)
            self.assertEqual(len(read_csv(first / 'all_metrics.csv')), 16)
            self.assertTrue(all(r['stage'] == 'final' for r in read_csv(first / 'test_metrics.csv')))
            self.assertEqual(json.loads((first / 'food_config.json').read_text())['config']['seed'], 42)
            second = archive_verified_results(base, rows, root / 'results')
            self.assertNotEqual(first, second)
            self.assertTrue(first.exists())
            pointer = json.loads((root / 'results/full/latest.json').read_text())
            self.assertEqual(pointer['archive'], second.name)
            smoke_base, smoke_rows = self.fixture(root, 'smoke')
            smoke = archive_verified_results(smoke_base, smoke_rows, root / 'results')
            self.assertEqual(smoke.parent, root / 'results/smoke')
            self.assertEqual(json.loads((root / 'results/full/latest.json').read_text()), pointer)

    def test_failed_verification_does_not_create_results(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as temp:
            root = Path(temp)
            base, rows = self.fixture(root)
            write_csv(base / 'latest_summary.csv', rows[:1])
            with patch('sys.argv', ['verify_outputs.py', '--profile', 'full',
                       '--output-dir', str(root / 'outputs'), '--results-dir', str(root / 'results')]):
                with self.assertRaises(AssertionError):
                    main()
            self.assertFalse((root / 'results').exists())

    def test_mixed_run_ids_are_rejected_before_archive_creation(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as temp:
            root = Path(temp)
            base, rows = self.fixture(root)
            rows[0]['run_id'] = 'another-run'
            with self.assertRaisesRegex(ValueError, 'Multiple run IDs'):
                archive_verified_results(base, rows, root / 'results')
            self.assertFalse((root / 'results').exists())


if __name__ == '__main__':
    unittest.main()
