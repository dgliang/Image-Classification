"""Saved per-image predictions are the source of all report metrics."""
import os
from pathlib import Path

# Keep plotting cache in the project, including on restricted Windows accounts.
os.environ.setdefault('MPLCONFIGDIR', str(Path(__file__).resolve().parents[1] / 'cache' / 'matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, ConfusionMatrixDisplay)

from .data import write_csv, write_json


def evaluate(rows, prediction, class_names, output):
    output.mkdir(parents=True, exist_ok=True)
    truth = np.array([r['label'] for r in rows])
    labels = list(range(len(class_names)))
    write_csv(output / 'predictions.csv', [
        {'image_id': r['image_id'], 'y_true': int(y), 'y_pred': int(p),
         'true_name': class_names[y], 'predicted_name': class_names[p], 'correct': int(y == p)}
        for r, y, p in zip(rows, truth, prediction)])
    report = classification_report(truth, prediction, labels=labels, target_names=class_names,
                                    output_dict=True, zero_division=0)
    write_json(output / 'classification_report.json', report)
    write_csv(output / 'per_class_metrics.csv', [dict(class_name=name, **report[name]) for name in class_names])
    matrix = confusion_matrix(truth, prediction, labels=labels)
    write_csv(output / 'confusion_matrix.csv', [
        dict(true_class=name, **dict(zip(class_names, map(int, matrix[i]))))
        for i, name in enumerate(class_names)])
    for normalized in [False, True]:
        shown = matrix.astype(float)
        if normalized:
            shown = np.divide(shown, shown.sum(axis=1, keepdims=True),
                              out=np.zeros_like(shown), where=shown.sum(axis=1, keepdims=True) != 0)
        fig, ax = plt.subplots(figsize=(11, 9))
        ConfusionMatrixDisplay(shown, display_labels=class_names).plot(
            ax=ax, cmap='Blues', values_format='.2f' if normalized else '.0f', colorbar=False)
        ax.tick_params(axis='x', rotation=45)
        plt.setp(ax.get_xticklabels(), ha='right')
        fig.tight_layout()
        fig.savefig(output / ('confusion_normalized.png' if normalized else 'confusion_matrix.png'), dpi=160)
        plt.close(fig)
    return {'accuracy': float(accuracy_score(truth, prediction)),
            'macro_f1': float(f1_score(truth, prediction, labels=labels, average='macro', zero_division=0)),
            'sample_count': len(rows)}
