import io
import json
import tarfile
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.data import ROOT, make_splits, safe_extract, prepare
from src.features import fit_vocabulary, hsv_histogram, normalize, sift_descriptors


class PipelineTests(unittest.TestCase):
    def test_missing_archive_and_lfs_pointer_have_actionable_errors(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as temp:
            with self.assertRaisesRegex(FileNotFoundError, 'Download'):
                prepare('food', temp, temp)
            archive = Path(temp) / 'PJ2--food_101_dataset.tgz'
            archive.write_text('version https://git-lfs.github.com/spec/v1\noid sha256:abc\nsize 42\n')
            with self.assertRaisesRegex(ValueError, 'git lfs pull'):
                prepare('food', temp, temp)

    def test_split_is_reproducible_stratified_and_disjoint(self):
        rows = [{'image_id': f'{split}/{label}/{i}', 'label': label, 'official_split': split}
                for split in ['train', 'test'] for label in range(3) for i in range(20)]
        a = make_splits(rows, seed=42)
        self.assertEqual(a, make_splits(rows, seed=42))
        ids = {k: {r['image_id'] for r in v} for k, v in a.items()}
        self.assertFalse(ids['fit'] & ids['val'])
        self.assertFalse(ids['train'] & ids['test'])
        self.assertEqual(ids['fit'] | ids['val'], ids['train'])
        self.assertEqual(len(a['val']), 12)
        self.assertEqual({r['label'] for r in a['val']}, {0, 1, 2})

    def test_histogram_and_empty_sift(self):
        image = np.zeros((64, 80, 3), dtype=np.uint8)
        image[:, :, 2] = 255
        vector = hsv_histogram(image, [8, 8, 8])
        self.assertEqual(vector.shape, (512,))
        self.assertAlmostEqual(float(vector.sum()), 1)
        self.assertEqual(np.count_nonzero(vector), 1)
        np.testing.assert_equal(normalize(np.zeros(8)), np.zeros(8))
        self.assertEqual(sift_descriptors(image, 50).shape, (0, 128))

    def test_tar_rejects_traversal_and_links(self):
        for name, link in [('dataset/../../escape.txt', False), ('dataset/link', True)]:
            with self.subTest(name=name), tempfile.TemporaryDirectory(dir=ROOT) as temp:
                archive = Path(temp) / 'bad.tgz'
                with tarfile.open(archive, 'w:gz') as handle:
                    member = tarfile.TarInfo(name)
                    if link:
                        member.type = tarfile.SYMTYPE
                        member.linkname = '../escape'
                        handle.addfile(member)
                    else:
                        member.size = 1
                        handle.addfile(member, io.BytesIO(b'x'))
                with self.assertRaises(ValueError):
                    safe_extract(archive, Path(temp) / 'out', 'dataset')
                self.assertFalse((Path(temp) / 'escape.txt').exists())

    def test_vocabulary_reads_only_fit_rows_and_respects_budget(self):
        class RecordingStore:
            def __init__(self):
                self.seen = []

            def get(self, row, kind):
                self.seen.append(row['image_id'])
                return np.random.default_rng(row['label'] + 1).normal(size=(30, 128)).astype('float32')

        store = RecordingStore()
        rows = [{'image_id': f'fit/{i}', 'sha256': str(i), 'label': i % 2} for i in range(6)]
        config = {'seed': 42, 'vocab_size': 4, 'descriptor_budget': 25}
        with tempfile.TemporaryDirectory(dir=ROOT) as temp:
            path = Path(temp) / 'vocabulary.joblib'
            model, stats = fit_vocabulary(store, rows, config, path)
            meta = json.loads(path.with_suffix('.json').read_text())
            self.assertEqual(set(store.seen), {r['image_id'] for r in rows})
            self.assertEqual(meta['descriptor_count'], 25)
            self.assertEqual(meta['fit_image_ids'], [r['image_id'] for r in rows])
            self.assertEqual(model.n_clusters, 4)
            _, stats = fit_vocabulary(store, rows, config, path)
            self.assertTrue(stats['cache_hit'])
            self.assertEqual(len(store.seen), 6)


if __name__ == '__main__':
    unittest.main()
