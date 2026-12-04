"""CLI entry point. All default paths are relative to this project, not the shell cwd."""
import argparse
import json
import os

import cv2
from threadpoolctl import threadpool_limits

from src.data import ROOT, DATASETS, prepare, write_csv
from .experiment import predict_image, run_dataset


def main():
    parser = argparse.ArgumentParser(description='HSV / SIFT-BoW + kNN / linear SVM')
    sub = parser.add_subparsers(dest='command', required=True)
    prep = sub.add_parser('prepare', help='Extract, decode/audit all images and save official manifests')
    prep.add_argument('--archives', type=str, default=str(ROOT / 'data'),
                      help='Archive directory (default: project data/)')
    prep.add_argument('--data-dir', default=str(ROOT / 'data'))
    prep.add_argument('--dataset', choices=['all', *DATASETS], default='all')
    run = sub.add_parser('run', help='Select on validation, then optionally refit and test')
    run.add_argument('--dataset', choices=['all', *DATASETS], default='all')
    run.add_argument('--features', nargs='+', choices=['hsv', 'bow'], default=['hsv', 'bow'])
    run.add_argument('--profile', choices=['full', 'smoke'], default='full')
    run.add_argument('--stage', choices=['validate', 'final', 'all'], default='validate')
    run.add_argument('--data-dir', default=str(ROOT / 'data'))
    run.add_argument('--cache-dir', default=str(ROOT / 'cache' / 'pj2'))
    run.add_argument('--output-dir', default=str(ROOT / 'outputs' / 'pj2'))
    run.add_argument('--seed', type=int, default=42)
    run.add_argument('--val-fraction', type=float, default=0.2)
    run.add_argument('--max-side', type=int, default=320)
    run.add_argument('--bins', type=int, nargs=3, default=[8, 8, 8])
    run.add_argument('--max-keypoints', type=int, default=500)
    run.add_argument('--vocab-size', type=int)
    run.add_argument('--descriptor-budget', type=int)
    run.add_argument('--knn-k', type=int, nargs='+', default=[1, 3, 5, 7])
    run.add_argument('--svm-c', type=float, nargs='+', default=[0.1, 1, 10])
    run.add_argument('--threads', type=int, default=4)
    infer = sub.add_parser('predict', help='Predict one image using a trusted saved model')
    infer.add_argument('--model', required=True)
    infer.add_argument('--image', required=True)
    args = parser.parse_args()
    if args.command == 'prepare':
        for name in DATASETS if args.dataset == 'all' else [args.dataset]:
            prepare(name, args.archives, args.data_dir)
    elif args.command == 'predict':
        print(json.dumps(predict_image(args.model, args.image), ensure_ascii=False))
    else:
        config = {k: getattr(args, k) for k in ['profile', 'seed', 'val_fraction', 'max_side',
                  'bins', 'max_keypoints', 'knn_k', 'svm_c', 'threads']}
        config.update(limit_per_class=20 if args.profile == 'smoke' else 0,
                      vocab_size=args.vocab_size if args.vocab_size is not None else
                                 (32 if args.profile == 'smoke' else 256),
                      descriptor_budget=args.descriptor_budget if args.descriptor_budget is not None else
                                        (5000 if args.profile == 'smoke' else 100000))
        positive = [args.max_side, args.max_keypoints, args.threads, *args.bins, *args.knn_k,
                    *args.svm_c, config['vocab_size'], config['descriptor_budget']]
        if min(positive) <= 0 or not 0 < args.val_fraction < 1 or args.seed < 0:
            parser.error('Sizes, candidates and threads must be positive; seed >= 0; 0 < val-fraction < 1')
        cv2.setNumThreads(args.threads)
        os.environ.setdefault('LOKY_MAX_CPU_COUNT', str(args.threads))
        paths = []
        with threadpool_limits(limits=args.threads):
            for name in DATASETS if args.dataset == 'all' else [args.dataset]:
                paths.append(run_dataset(name, config, args.data_dir, args.cache_dir,
                                         args.output_dir, args.features, args.stage))
        from pathlib import Path
        rows = [json.loads(p.read_text(encoding='utf-8')) for folder in paths
                for p in sorted(folder.glob('*/*/*/metrics.json'))]
        if rows:
            target = Path(args.output_dir) / args.profile / 'latest_summary.csv'
            write_csv(target, rows)
            print(f'Summary for datasets in this invocation: {target}')


if __name__ == '__main__':
    main()
