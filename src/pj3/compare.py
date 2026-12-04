"""Compare PJ2 and PJ3 predictions on the archived, identical test images."""
import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
from sklearn.metrics import precision_recall_fscore_support

from ..data import ROOT, write_csv

RESULTS = ROOT / "results"

PJ2_METHODS = {
    "HSV + kNN": ("hsv", "knn"),
    "HSV + SVM": ("hsv", "svm"),
    "SIFT-BoW + kNN": ("bow", "knn"),
    "SIFT-BoW + SVM": ("bow", "svm"),
}
REFERENCE = "SIFT-BoW + SVM"
RESNET = "ResNet-18"
TITLES = {"food": "Food-101 (6 classes)", "imagenette": "Imagenette"}


def results_path(value):
    """Resolve comparison inputs against the repository's archive boundary."""
    path = Path(value).resolve()
    if not path.is_relative_to(RESULTS):
        raise ValueError(f"Comparison inputs must be inside {RESULTS}: {path}")
    return path


def read_csv(path):
    with results_path(path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def aligned_predictions(folder, expected, names):
    predictions = {}
    for r in read_csv(folder / "predictions.csv"):
        key = r["image_id"]
        actual, pred = int(r["y_true"]), int(r["y_pred"])
        if (key in predictions or expected.get(key) != actual or pred not in names
                or r["true_name"] != names[actual] or r["predicted_name"] != names[pred]):
            raise ValueError(f"{folder}: duplicate image or inconsistent label for {key}")
        predictions[key] = pred
    if predictions.keys() != expected.keys():
        raise ValueError(f"{folder}: test image IDs differ from the PJ2 manifest")
    return np.array([predictions[key] for key in expected])


def compare_dataset(dataset, run, pj3_test):
    rows = [r for r in read_csv(run / "split_manifest.csv") if r["dev_split"] == "test"]
    expected = {r["image_id"]: int(r["label"]) for r in rows}
    if len(expected) != len(rows) or not expected:
        raise ValueError(f"{dataset}: invalid PJ2 test manifest")
    names = {int(r["label"]): r["class_name"] for r in rows}
    labels = sorted(names)
    truth = np.array(list(expected.values()))
    folders = {method: run / feature / "final" / classifier
               for method, (feature, classifier) in PJ2_METHODS.items()}
    folders[RESNET] = pj3_test
    overall, per_class, correct = [], [], {}
    for method, folder in folders.items():
        pred = aligned_predictions(folder, expected, names)
        precision, recall, f1, support = precision_recall_fscore_support(
            truth, pred, labels=labels, zero_division=0)
        correct[method] = pred == truth
        accuracy = correct[method].mean()
        archived = json.loads(results_path(folder / "metrics.json").read_text(encoding="utf-8-sig"))
        if (archived["dataset"] != dataset or archived["sample_count"] != len(truth)
                or not np.allclose([accuracy, f1.mean()], [archived["accuracy"], archived["macro_f1"]])):
            raise ValueError(f"{folder}: predictions disagree with saved metrics")
        overall.append(dict(dataset=dataset, method=method, correct=int(correct[method].sum()),
                            n_test=len(truth), accuracy=accuracy, macro_f1=f1.mean()))
        for i, label in enumerate(labels):
            per_class.append(dict(dataset=dataset, method=method, class_name=names[label],
                                  support=support[i], precision=precision[i], recall=recall[i], f1=f1[i]))
    paired = []
    new = correct[RESNET]
    for method in PJ2_METHODS:
        old = correct[method]
        paired.append(dict(dataset=dataset, pj2_method=method, pj3_method=RESNET,
                           both_correct=int((old & new).sum()), pj3_only=int((~old & new).sum()),
                           pj2_only=int((old & ~new).sum()), both_wrong=int((~old & ~new).sum()),
                           accuracy_gain_pp=100 * (new.mean() - old.mean())))
    return overall, per_class, paired


def plot_overall(rows, output):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    for ax, (dataset, title) in zip(axes, TITLES.items()):
        subset = [r for r in rows if r["dataset"] == dataset]
        y = np.arange(len(subset))
        for offset, field, label, color in [
            (-0.18, "accuracy", "Accuracy", "#22678C"),
            (0.18, "macro_f1", "Macro-F1", "#D87A36"),
        ]:
            bars = ax.barh(y + offset, [r[field] for r in subset], 0.33, label=label, color=color)
            ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=8)
        ax.set_yticks(y, [r["method"] for r in subset])
        ax.invert_yaxis()
        ax.set(xlim=(0, 1.12), xticks=np.linspace(0, 1, 6), xlabel="Test score", title=title)
    axes[0].legend(loc="lower center", bbox_to_anchor=(1, -0.32), ncol=2)
    fig.savefig(output / "overall.png", dpi=160)
    plt.close(fig)


def plot_class_f1(rows, output):
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), layout="constrained")
    for ax, (dataset, title) in zip(axes, TITLES.items()):
        scores = {method: {r["class_name"]: r["f1"] for r in rows
                           if r["dataset"] == dataset and r["method"] == method}
                  for method in (REFERENCE, RESNET)}
        classes = list(scores[REFERENCE])
        y = np.arange(len(classes))
        left, right = ([scores[m][name] for name in classes] for m in (REFERENCE, RESNET))
        ax.hlines(y, left, right, color="#B8BFC2", linewidth=2)
        ax.scatter(left, y, label=REFERENCE, color="#22678C", s=40)
        ax.scatter(right, y, label=RESNET, color="#D87A36", marker="D", s=40)
        ax.set_yticks(y, [name.replace("_", " ") for name in classes])
        ax.invert_yaxis()
        ax.set(xlim=(0, 1.04), xlabel="Test F1", title=title)
        ax.margins(y=0.12)
    axes[0].legend(loc="lower center", bbox_to_anchor=(1, -0.29), ncol=2)
    fig.savefig(output / "class_f1.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pj2-root", type=Path, default=RESULTS / "pj2",
                        help="PJ2 archive directory inside results/")
    parser.add_argument("--pj3-root", type=Path, default=RESULTS / "pj3",
                        help="PJ3 archive directory inside results/")
    parser.add_argument("--output", type=Path, default=ROOT / "results/pj2-pj3-comparison")
    args = parser.parse_args()
    try:
        pj2_root = results_path(args.pj2_root)
        pj3_root = results_path(args.pj3_root)
    except ValueError as exc:
        parser.error(str(exc))
    if args.output.exists():
        parser.error(f"Choose a new output directory: {args.output}")
    overall, classes, paired = [], [], []
    for dataset in TITLES:
        summary, by_class, pairs = compare_dataset(
            dataset, pj2_root / dataset, pj3_root / dataset / "test")
        overall.extend(summary)
        classes.extend(by_class)
        paired.extend(pairs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temp:
        report = Path(temp) / "comparison"
        report.mkdir()
        write_csv(report / "overall.csv", overall)
        write_csv(report / "per_class.csv", classes)
        write_csv(report / "paired_predictions.csv", paired)
        plot_overall(overall, report)
        plot_class_f1(classes, report)
        report.rename(args.output)
    print(f"Comparison saved to {args.output}")


if __name__ == "__main__":
    main()
