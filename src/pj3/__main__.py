"""Run with python -m src.pj3 from the repository root."""
import argparse
import math
from pathlib import Path

import torch

from ..data import ROOT
from .data import BASELINES
from .experiment import test_checkpoint, train


def main():
    parser = argparse.ArgumentParser(description="PJ3 ResNet-18 image classification")
    sub = parser.add_subparsers(dest="command", required=True)
    fit = sub.add_parser("train", help="Fine-tune on fit and select by validation accuracy")
    fit.add_argument("--dataset", required=True, choices=BASELINES)
    fit.add_argument("--epochs", type=int, default=100)
    fit.add_argument("--lr", type=float, default=1e-4)
    fit.add_argument("--weights", default="imagenet", help="imagenet, none, or a torchvision state_dict file")
    fit.add_argument("--refit", action="store_true", help="Retrain from initialization on fit+val for the selected epoch count")
    fit.add_argument("--seed", type=int, default=42)
    fit.add_argument("--limit-per-class", type=int, default=0, help="Smoke test cap per class per split (0 uses all)")
    test = sub.add_parser("evaluate", help="Evaluate a saved checkpoint on its matching test split")
    test.add_argument("--checkpoint", required=True, type=Path)
    for command in (fit, test):
        command.add_argument("--output", required=True, type=Path, help="New directory for this invocation")
        command.add_argument("--data-dir", default=ROOT / "data", type=Path)
        command.add_argument("--batch-size", type=int, default=32)
        command.add_argument("--workers", type=int, default=2)
        command.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if args.batch_size < 1 or args.workers < 0:
        parser.error("batch-size must be positive and workers nonnegative")
    if args.command == "train" and (args.epochs < 1 or args.limit_per_class < 0
                                     or not math.isfinite(args.lr) or args.lr <= 0
                                     or not 0 <= args.seed < 2**32):
        parser.error("Check epochs, limit-per-class, lr and seed")
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    args.device = torch.device(device)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.command == "train":
        train(args)
    else:
        test_checkpoint(args)


if __name__ == "__main__":
    main()
