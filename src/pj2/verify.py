"""Verify smoke/full runs and archive their metrics/configs after all checks pass."""
import argparse
import hashlib
import os
import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from src.data import ROOT, write_csv, write_json
from .experiment import predict_image


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def archive_verified_results(base, summary, results_root):
    """Called only after verification. Snapshot metrics/configs without copying large models."""
    profiles = {r['profile'] for r in summary}
    if len(profiles) != 1 or profiles - {'full', 'smoke'}:
        raise ValueError('Archive must contain a single full/smoke profile')
    profile = profiles.pop()
    configs, run_ids = {}, {}
    for dataset in sorted({r['dataset'] for r in summary}):
        ids = {r['run_id'] for r in summary if r['dataset'] == dataset}
        if len(ids) != 1:
            raise ValueError(f'Multiple run IDs for {dataset}; refusing a mixed archive')
        run_id = ids.pop()
        config = json.loads((base / dataset / run_id / 'config.json').read_text(encoding='utf-8'))
        if config['dataset'] != dataset or config['config']['profile'] != profile:
            raise ValueError('Config does not match result dataset/profile')
        configs[dataset], run_ids[dataset] = config, run_id
    now = datetime.now(timezone.utc)
    destination = Path(results_root) / profile / now.strftime('%Y%m%dT%H%M%S%fZ')
    destination.mkdir(parents=True, exist_ok=False)
    write_csv(destination / 'all_metrics.csv', summary)
    final = [r for r in summary if r['stage'] == 'final']
    write_csv(destination / 'test_metrics.csv', final)
    for dataset, config in configs.items():
        write_json(destination / f'{dataset}_config.json', config)
    write_json(destination / 'run_info.json', {
        'profile': profile, 'verified_at_utc': now.isoformat(),
        'verification_passed': True, 'verified_result_sets': len(summary),
        'final_test_combinations': len(final), 'run_ids': run_ids,
        'source_summary_sha256': hashlib.sha256((base / 'latest_summary.csv').read_bytes()).hexdigest(),
        'note': 'Timestamp is verification/archive time, not experiment start time. '
                'Models and per-image predictions remain in outputs.'})
    # Publish the pointer only after the snapshot has been written successfully.
    write_json(Path(results_root) / profile / 'latest.json', {
        'archive': destination.name, 'profile': profile, 'run_ids': run_ids,
        'verified_at_utc': now.isoformat()})
    return destination


def main():
    if not __debug__:
        raise RuntimeError('Verification requires assertions; run without python -O.')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', choices=['smoke', 'full'], default='smoke')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'outputs' / 'pj2')
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data')
    parser.add_argument('--results-dir', type=Path, default=ROOT / 'results' / 'pj2')
    args = parser.parse_args()
    os.environ.setdefault('LOKY_MAX_CPU_COUNT', '4')
    base = args.output_dir / args.profile
    summary = read_csv(base / 'latest_summary.csv')
    assert len(summary) == 16, f'Expected 2 datasets x 2 features x 2 classifiers x 2 stages; got {len(summary)}'
    assert {(r['dataset'], r['feature'], r['classifier'], r['stage']) for r in summary} == {
        (d, f, c, s) for d in ['food', 'imagenette'] for f in ['hsv', 'bow']
        for c in ['knn', 'svm'] for s in ['validate', 'final']}
    checked_vocabularies = set()
    for item in summary:
        assert item['profile'] == args.profile
        run = base / item['dataset'] / item['run_id']
        split = read_csv(run / 'split_manifest.csv')
        stage = run / item['feature'] / item['stage']
        output = stage / item['classifier']
        predictions = read_csv(output / 'predictions.csv')
        assert len({r['image_id'] for r in predictions}) == len(predictions)
        labels_by_id = {r['image_id']: int(r['label']) for r in split}
        assert all(int(r['y_true']) == labels_by_id[r['image_id']] for r in predictions)
        if args.profile == 'full' and item['stage'] == 'final':
            expected_train, expected_test = (4500, 1500) if item['dataset'] == 'food' else (9469, 3925)
            assert int(item['train_count']) == expected_train
            assert len(predictions) == expected_test
        truth = [int(r['y_true']) for r in predictions]
        pred = [int(r['y_pred']) for r in predictions]
        np.testing.assert_allclose(accuracy_score(truth, pred), float(item['accuracy']))
        np.testing.assert_allclose(f1_score(truth, pred, average='macro', zero_division=0), float(item['macro_f1']))
        expected_split = 'val' if item['stage'] == 'validate' else 'test'
        expected = {r['image_id'] for r in split if r['dev_split'] == expected_split}
        assert {r['image_id'] for r in predictions} == expected
        if item['feature'] == 'bow' and stage not in checked_vocabularies:
            meta = json.loads((stage / 'vocabulary.json').read_text(encoding='utf-8'))
            allowed = {r['image_id'] for r in split
                       if r['dev_split'] == 'fit' or (item['stage'] == 'final' and r['dev_split'] == 'val')}
            assert set(meta['fit_image_ids']) == allowed
            assert not (allowed & expected)
            checked_vocabularies.add(stage)
        first = predictions[0]
        result = predict_image(output / 'model.joblib', args.data_dir / first['image_id'])
        assert result['label'] == int(first['y_pred'])
    print('PASS: 16 result sets; metrics, split isolation, vocabulary provenance and reloaded model predictions.')
    destination = archive_verified_results(base, summary, args.results_dir)
    print(f'Archived verified results: {destination}')


if __name__ == '__main__':
    main()
