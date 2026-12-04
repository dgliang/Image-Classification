"""Read the exact sample assignments used for the archived PJ2 experiments."""
import csv
import hashlib
from collections import Counter
from pathlib import Path

from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import ResNet18_Weights

from ..data import ROOT

BASELINES = {"food": "bb2809800987", "imagenette": "3d87e7f9da49"}


def read_split(dataset, limit):
    manifest = (ROOT / "results/pj2/full/original_outputs/full" / dataset
                / BASELINES[dataset] / "split_manifest.csv")
    groups = {"fit": [], "val": [], "test": []}
    labels = {}
    counts = Counter()
    seen = set()
    with manifest.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            split, key = row["dev_split"], row["image_id"]
            label = int(row["label"])
            expected = "test" if split == "test" else "train"
            if key in seen or row["official_split"] != expected or split not in groups:
                raise ValueError(f"Inconsistent split for {key}")
            seen.add(key)
            if labels.setdefault(label, row["class_name"]) != row["class_name"]:
                raise ValueError(f"Inconsistent class name for label {label}")
            counts[split, label] += 1
            if not limit or counts[split, label] <= limit:
                groups[split].append({"image_id": key, "label": label})
    classes = [labels[i] for i in range(len(labels))]
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    return groups, classes, digest


class ManifestImages(Dataset):
    def __init__(self, rows, directory, training):
        self.rows = rows
        self.directory = Path(directory)
        preset = ResNet18_Weights.IMAGENET1K_V1.transforms()
        self.transform = transforms.Compose([
            transforms.RandomResizedCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(preset.mean, preset.std),
        ]) if training else preset

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(self.directory / row["image_id"]) as image:
            return self.transform(image.convert("RGB")), row["label"]


def batches(rows, args, training=False):
    return DataLoader(ManifestImages(rows, args.data_dir, training),
                      batch_size=args.batch_size, shuffle=training, num_workers=args.workers,
                      pin_memory=args.device.type == "cuda")
