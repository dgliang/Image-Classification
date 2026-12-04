import hashlib
import importlib.metadata
import json
import platform
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import accuracy_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC

from ..data import ROOT, fingerprint, make_splits, write_csv, write_json
from ..evaluate import evaluate
from .features import FeatureStore, fit_vocabulary


def classifier(kind, value, seed):
    if kind == 'knn':
        return KNeighborsClassifier(n_neighbors=int(value), metric='euclidean',
                                    algorithm='brute', weights='uniform', n_jobs=1)
    return LinearSVC(C=float(value), dual='auto', random_state=seed, max_iter=20000)


def source_hash():
    package = Path(__file__).resolve().parent
    files = [package / name for name in ('cli.py', 'experiment.py', 'features.py')]
    files.extend(ROOT / 'src' / name for name in ('data.py', 'evaluate.py'))
    return fingerprint({p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in files})


def run_dataset(name, config, data_dir, cache_dir, output_dir, features, stage):
    manifest = Path(data_dir) / f'{name}_manifest.json'
    if not manifest.exists():
        raise FileNotFoundError(f'{manifest} missing. Run prepare first.')
    rows = json.loads(manifest.read_text(encoding='utf-8'))
    versions = {pkg: importlib.metadata.version(pkg) for pkg in
                ['numpy', 'opencv-python-headless', 'scikit-learn', 'scipy', 'joblib', 'matplotlib']}
    identity = {'dataset': name, 'config': config, 'manifest_hash': fingerprint(rows),
                'source_hash': source_hash(), 'versions': versions}
    run_id = fingerprint(identity)[:12]
    output = Path(output_dir) / config['profile'] / name / run_id
    output.mkdir(parents=True, exist_ok=True)
    print(f'[{name}] output: {output}', flush=True)
    write_json(output / 'config.json', identity)
    write_json(output / 'environment.json', {'python': sys.version, 'executable': sys.executable,
               'platform': platform.platform(), 'processor': platform.processor(),
               'versions': versions, 'utc': datetime.now(timezone.utc).isoformat()})
    splits = make_splits(rows, config['seed'], config['val_fraction'], config['limit_per_class'])
    fit_ids = {r['image_id'] for r in splits['fit']}
    val_ids = {r['image_id'] for r in splits['val']}
    test_ids = {r['image_id'] for r in splits['test']}
    assert not (fit_ids & val_ids or fit_ids & test_ids or val_ids & test_ids)
    split_rows = [dict(r, dev_split=('test' if r['image_id'] in test_ids else
                                    'val' if r['image_id'] in val_ids else 'fit'))
                  for r in splits['train'] + splits['test']]
    write_csv(output / 'split_manifest.csv', split_rows)
    class_names = [next(r['class_name'] for r in rows if r['label'] == label)
                   for label in sorted({r['label'] for r in rows})]
    stages = ['validate', 'final'] if stage == 'all' else [stage]
    warnings.filterwarnings('error', category=ConvergenceWarning)
    for feature in features:
        feature_dir = output / feature
        feature_dir.mkdir(exist_ok=True)
        for current in stages:
            selection_path = feature_dir / 'selection.json'
            if current == 'final' and not selection_path.exists():
                raise ValueError(f'Run validate first with the same configuration: {selection_path}')
            train = splits['fit'] if current == 'validate' else splits['train']
            evaluation = splits['val'] if current == 'validate' else splits['test']
            store = FeatureStore(data_dir, cache_dir, config)
            vocabulary = None
            vocabulary_timing = {}
            stage_dir = feature_dir / current
            stage_dir.mkdir(parents=True, exist_ok=True)
            if feature == 'bow':
                vocabulary, vocabulary_timing = fit_vocabulary(
                    store, train, config, stage_dir / 'vocabulary.joblib')
            # Reset counters after dictionary sampling, so matrix stats count images once.
            store.stats = dict(cache_hits=0, cache_misses=0, zero_sift_images=0,
                               original_extraction_seconds=0.0)
            start = time.perf_counter()
            x_train = store.matrix(train, feature, vocabulary)
            train_feature_seconds = time.perf_counter() - start
            train_stats = dict(store.stats)
            store.stats = dict(cache_hits=0, cache_misses=0, zero_sift_images=0,
                               original_extraction_seconds=0.0)
            start = time.perf_counter()
            x_eval = store.matrix(evaluation, feature, vocabulary)
            eval_feature_seconds = time.perf_counter() - start
            write_json(stage_dir / 'feature_timing.json', {
                'vocabulary': vocabulary_timing, 'train_matrix_wall_seconds': train_feature_seconds,
                'eval_matrix_wall_seconds': eval_feature_seconds,
                'train': train_stats, 'evaluation': store.stats,
                'note': 'Wall time includes cache IO/BoW encoding; original extraction time is stored per image.'})
            np.savez_compressed(stage_dir / 'features.npz', X_train=x_train, X_eval=x_eval,
                                train_ids=np.array([r['image_id'] for r in train]),
                                eval_ids=np.array([r['image_id'] for r in evaluation]),
                                y_train=np.array([r['label'] for r in train]),
                                y_eval=np.array([r['label'] for r in evaluation]))
            y_train = np.array([r['label'] for r in train])
            y_eval = np.array([r['label'] for r in evaluation])
            if current == 'validate':
                trials, chosen = [], {}
                for kind, candidates in [('knn', config['knn_k']), ('svm', config['svm_c'])]:
                    best_score = -1.0
                    for value in sorted(candidates):
                        if kind == 'knn' and value > len(train):
                            continue
                        model = classifier(kind, value, config['seed'])
                        start = time.perf_counter()
                        model.fit(x_train, y_train)
                        fit_seconds = time.perf_counter() - start
                        start = time.perf_counter()
                        pred = model.predict(x_eval)
                        predict_seconds = time.perf_counter() - start
                        score = float(accuracy_score(y_eval, pred))
                        trials.append({'classifier': kind, 'parameter': value, 'accuracy': score,
                                       'fit_seconds': fit_seconds, 'predict_seconds': predict_seconds})
                        if score > best_score:
                            best_score, chosen[kind] = score, value
                    if kind not in chosen:
                        raise ValueError('No valid classifier candidates')
                write_csv(feature_dir / 'search.csv', trials)
                write_json(selection_path, {'selected': chosen, 'criterion': 'validation accuracy',
                           'tie_break': 'smallest candidate value', 'identity': fingerprint(identity)})
            else:
                selection = json.loads(selection_path.read_text(encoding='utf-8'))
                if selection['identity'] != fingerprint(identity):
                    raise ValueError('Selection does not match current experiment')
                chosen = selection['selected']
            for kind, value in chosen.items():
                model = classifier(kind, value, config['seed'])
                start = time.perf_counter()
                model.fit(x_train, y_train)
                fit_seconds = time.perf_counter() - start
                start = time.perf_counter()
                prediction = model.predict(x_eval)
                predict_seconds = time.perf_counter() - start
                destination = stage_dir / kind
                metrics = evaluate(evaluation, prediction, class_names, destination)
                metrics.update(dataset=name, feature=feature, classifier=kind, parameter=value,
                               stage=current, profile=config['profile'], run_id=run_id,
                               feature_dim=int(x_train.shape[1]), train_count=len(train),
                               fit_seconds=fit_seconds, predict_seconds=predict_seconds,
                               train_feature_wall_seconds=train_feature_seconds,
                               eval_feature_wall_seconds=eval_feature_seconds)
                write_json(destination / 'metrics.json', metrics)
                joblib.dump({'model': model, 'vocabulary': vocabulary, 'feature': feature,
                             'config': config, 'class_names': class_names}, destination / 'model.joblib')
                print(f"{name}/{feature}/{kind}/{current}: accuracy={metrics['accuracy']:.4f}", flush=True)
    summary = [json.loads(p.read_text(encoding='utf-8'))
               for p in sorted(output.glob('*/*/*/metrics.json'))]
    if summary:
        write_csv(output / 'summary.csv', summary)
    return output


def predict_image(model_path, image_path):
    from ..data import read_image
    from .features import hsv_histogram, sift_descriptors, normalize
    bundle = joblib.load(model_path)  # Only load your own trusted joblib files.
    cfg = bundle['config']
    image = read_image(image_path, cfg['max_side'])
    if bundle['feature'] == 'hsv':
        vector = hsv_histogram(image, cfg['bins'])
    else:
        descriptors = sift_descriptors(image, cfg['max_keypoints'])
        vocabulary = bundle['vocabulary']
        vector = (normalize(np.bincount(vocabulary.predict(descriptors), minlength=vocabulary.n_clusters))
                  if len(descriptors) else np.zeros(vocabulary.n_clusters, dtype=np.float32))
    label = int(bundle['model'].predict(vector.reshape(1, -1))[0])
    return {'label': label, 'class_name': bundle['class_names'][label]}
