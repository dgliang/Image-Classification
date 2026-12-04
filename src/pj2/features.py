"""Per-image immutable caches and train-only visual vocabulary fitting."""
import time
from pathlib import Path

import cv2
import joblib
import numpy as np
from sklearn.cluster import MiniBatchKMeans
from tqdm import tqdm

from ..data import fingerprint, read_image, write_json

FEATURE_VERSION = 1


def normalize(hist):
    hist = np.asarray(hist, dtype=np.float32)
    total = hist.sum()
    return hist / total if total else hist


def hsv_histogram(image, bins):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    return normalize(cv2.calcHist([hsv], [0, 1, 2], None, bins,
                                  [0, 180, 0, 256, 0, 256]).reshape(-1))


def sift_descriptors(image, max_keypoints):
    detector = cv2.SIFT_create(nfeatures=max_keypoints)
    keypoints, descriptors = detector.detectAndCompute(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), None)
    if descriptors is None:
        return np.empty((0, 128), dtype=np.float32)
    # OpenCV can return >nfeatures for equal responses; enforce our memory bound.
    order = sorted(range(len(keypoints)), key=lambda i: -keypoints[i].response)[:max_keypoints]
    return np.ascontiguousarray(descriptors[order], dtype=np.float32)


class FeatureStore:
    def __init__(self, data_dir, cache_dir, config):
        self.data_dir = Path(data_dir)
        self.cache_dir = Path(cache_dir)
        self.config = config
        self.signature = fingerprint({'version': FEATURE_VERSION, 'opencv': cv2.__version__,
                                      'max_side': config['max_side'], 'bins': config['bins'],
                                      'max_keypoints': config['max_keypoints']})[:16]
        self.stats = {'cache_hits': 0, 'cache_misses': 0, 'zero_sift_images': 0,
                      'original_extraction_seconds': 0.0}

    def get(self, row, kind):
        key = fingerprint([row['image_id'], row['sha256']])
        path = self.cache_dir / self.signature / kind / f'{key}.npz'
        if path.exists():
            with np.load(path, allow_pickle=False) as data:
                result, seconds = data['values'], float(data['seconds'])
            self.stats['cache_hits'] += 1
        else:
            start = time.perf_counter()
            image = read_image(self.data_dir / row['path'], self.config['max_side'])
            result = (hsv_histogram(image, self.config['bins']) if kind == 'hsv'
                      else sift_descriptors(image, self.config['max_keypoints']))
            seconds = time.perf_counter() - start
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix('.tmp')
            with temporary.open('wb') as handle:
                np.savez_compressed(handle, values=result, seconds=seconds)
            temporary.replace(path)
            self.stats['cache_misses'] += 1
        self.stats['original_extraction_seconds'] += seconds
        if kind == 'sift' and len(result) == 0:
            self.stats['zero_sift_images'] += 1
        return result

    def matrix(self, rows, feature, vocabulary=None):
        values = []
        for row in tqdm(rows, desc=f'encode {feature}'):
            if feature == 'hsv':
                value = self.get(row, 'hsv')
            else:
                descriptors = self.get(row, 'sift')
                size = vocabulary.n_clusters
                value = (normalize(np.bincount(vocabulary.predict(descriptors), minlength=size))
                         if len(descriptors) else np.zeros(size, dtype=np.float32))
            values.append(value)
        return np.asarray(values, dtype=np.float32)


def fit_vocabulary(store, fit_rows, config, path):
    """Only callers' fitting rows enter the vocabulary. Persist provenance for auditing."""
    path = Path(path)
    meta_path = path.with_suffix('.json')
    identity = fingerprint({'samples': [(r['image_id'], r['sha256']) for r in fit_rows],
                            'config': config, 'feature_version': FEATURE_VERSION})
    if path.exists() and meta_path.exists():
        import json
        meta = json.loads(meta_path.read_text(encoding='utf-8'))
        if meta['identity'] == identity:
            return joblib.load(path), {'cache_hit': True, 'wall_seconds': 0.0,
                                      'original_fit_seconds': meta['fit_seconds']}
    start = time.perf_counter()
    rng = np.random.default_rng(config['seed'])
    labels = sorted({r['label'] for r in fit_rows})
    groups = [[r for r in fit_rows if r['label'] == label] for label in labels]
    budget = config['descriptor_budget']
    samples = []
    # Exact upper budget, approximately equal allocation per class then per image.
    for class_index, group in enumerate(groups):
        class_budget = budget // len(groups) + (class_index < budget % len(groups))
        order = rng.permutation(len(group))
        for position, index in enumerate(tqdm(order, desc=f'vocabulary class {labels[class_index]}')):
            quota = class_budget // len(group) + (position < class_budget % len(group))
            descriptors = store.get(group[index], 'sift')
            count = min(quota, len(descriptors))
            if count:
                samples.append(descriptors[rng.choice(len(descriptors), count, replace=False)])
    if not samples or sum(len(s) for s in samples) < config['vocab_size']:
        raise ValueError('Too few SIFT descriptors for vocabulary; reduce vocab_size or increase sampling.')
    descriptors = np.vstack(samples)
    model = MiniBatchKMeans(n_clusters=config['vocab_size'], random_state=config['seed'],
                            batch_size=2048, n_init=3, max_iter=100)
    model.fit(descriptors)
    elapsed = time.perf_counter() - start
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    write_json(meta_path, {'identity': identity, 'fit_seconds': elapsed,
                          'descriptor_count': len(descriptors),
                          'fit_image_ids': [r['image_id'] for r in fit_rows]})
    return model, {'cache_hit': False, 'wall_seconds': elapsed, 'original_fit_seconds': elapsed}
