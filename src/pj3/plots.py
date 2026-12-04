"""Figures derived from the same CSV records used to report PJ3 results."""
import csv
from pathlib import Path
from random import Random

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter
from PIL import Image
from torchvision.models import ResNet18_Weights
from torchvision.transforms import functional as TF


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def training_plot(output):
    rows = records(output / "history.csv")
    epochs = [int(r["epoch"]) for r in rows]
    loss = [float(r["train_loss"]) for r in rows]
    accuracy = [float(r["val_accuracy"]) for r in rows]
    best = accuracy.index(max(accuracy))

    fig, (left, right) = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
    left.plot(epochs, loss, "o-", color="#1f6085")
    left.set(ylabel="Cross-entropy", title="Training loss")
    right.plot(epochs, accuracy, "o-", color="#367553")
    right.scatter(epochs[best], accuracy[best], color="#9f392c", zorder=3,
                  label=f"Selected: epoch {epochs[best]} ({accuracy[best]:.2%})")
    right.legend(loc="best")
    right.yaxis.set_major_formatter(PercentFormatter(1))
    right.set(ylabel="Accuracy", title="Validation accuracy")
    for ax in (left, right):
        ax.set_xlabel("Epoch")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        if len(epochs) == 1:
            ax.set_xticks(epochs)
        ax.grid(axis="y", alpha=0.25)
    fig.savefig(output / "training_curves.png", dpi=150)
    plt.close(fig)


def prediction_plot(output, data_dir):
    rows = records(output / "predictions.csv")
    Random(42).shuffle(rows)
    preset = ResNet18_Weights.IMAGENET1K_V1.transforms()
    fig, axes = plt.subplots(2, 3, figsize=(9, 6.4), layout="constrained")
    for panels, correct in zip(axes, (True, False)):
        matches = [r for r in rows if (r["y_true"] == r["y_pred"]) == correct]
        # Prefer distinct true classes within each row of the figure.
        first = {}
        for r in matches:
            first.setdefault(r["y_true"], r)
        selected = list(first.values())[:3]
        if len(selected) < 3:
            selected += [r for r in matches if r not in selected][:3-len(selected)]
        for ax in panels:
            ax.axis("off")
        heading = "Correct" if correct else "Incorrect"
        if not selected:
            panels[1].text(0.5, 0.5, f"No {heading.lower()} predictions",
                           ha="center", va="center", transform=panels[1].transAxes)
        for ax, row in zip(panels, selected):
            with Image.open(Path(data_dir) / row["image_id"]) as img:
                resized = TF.resize(img.convert("RGB"), preset.resize_size, preset.interpolation)
                ax.imshow(TF.center_crop(resized, preset.crop_size))
            ax.set_title(f"{heading} | True: {row['true_name']}\nPredicted: {row['predicted_name']}",
                         fontsize=10)
            ax.set_axis_on()
            ax.set(xlabel=Path(row["image_id"]).name, xticks=[], yticks=[])
            for spine in ax.spines.values():
                spine.set_visible(False)
    fig.savefig(output / "test_examples.png", dpi=150)
    plt.close(fig)
