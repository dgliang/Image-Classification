"""End-to-end fine-tuning, validation selection and checkpoint evaluation."""
import random

import numpy as np
import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from ..data import write_csv, write_json
from ..evaluate import evaluate
from .data import batches, read_split
from .plots import prediction_plot, training_plot


class Classifier(nn.Module):
    def __init__(self, classes, weights):
        super().__init__()
        preset = ResNet18_Weights.IMAGENET1K_V1 if weights == "imagenet" else None
        self.backbone = resnet18(weights=preset)
        if weights not in {"none", "imagenet"}:
            self.backbone.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        self.head = nn.Linear(self.backbone.fc.in_features, classes)
        self.backbone.fc = nn.Identity()

    def forward(self, images):
        features = self.backbone(images)
        return self.head(features), features


def initialize(args, classes):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    model = Classifier(len(classes), args.weights).to(args.device)
    return model, torch.optim.AdamW(model.parameters(), lr=args.lr)


def train_epoch(model, loader, optimizer, device):
    model.train()
    total = 0.
    for images, labels in loader:
        optimizer.zero_grad(set_to_none=True)
        logits, _ = model(images.to(device))
        loss = nn.functional.cross_entropy(logits, labels.to(device))
        loss.backward()
        optimizer.step()
        total += loss.item() * len(labels)
    return total / len(loader.dataset)


@torch.inference_mode()
def infer(model, loader, device, keep_features=False):
    model.eval()
    predictions, features = [], []
    for images, _ in loader:
        logits, pooled = model(images.to(device))
        predictions.extend(logits.argmax(1).cpu().tolist())
        if keep_features:
            features.append(pooled.cpu().numpy())
    return predictions, features


def checkpoint(path, model, metadata, epoch, split):
    temp = path.with_suffix(".tmp")
    torch.save(dict(metadata, epoch=epoch, trained_on=split, state=model.state_dict()), temp)
    temp.replace(path)


def train(args):
    groups, classes, digest = read_split(args.dataset, args.limit_per_class)
    model, optimizer = initialize(args, classes)
    args.output.mkdir(exist_ok=True, parents=True)
    metadata = dict(dataset=args.dataset, classes=classes, manifest_sha256=digest,
                    limit_per_class=args.limit_per_class, seed=args.seed, weights=args.weights,
                    lr=args.lr, batch_size=args.batch_size)
    fit = batches(groups["fit"], args, training=True)
    val = batches(groups["val"], args)
    truth = [r["label"] for r in groups["val"]]
    best, best_epoch, history = -1, 0, []
    for epoch in range(1, args.epochs + 1):
        loss = train_epoch(model, fit, optimizer, args.device)
        predictions, _ = infer(model, val, args.device)
        accuracy = float(np.mean(np.equal(predictions, truth)))
        history.append(dict(epoch=epoch, train_loss=loss, val_accuracy=accuracy))
        write_csv(args.output / "history.csv", history)
        print(f"epoch {epoch}: loss={loss:.4f} val_accuracy={accuracy:.4f}", flush=True)
        if accuracy > best:
            best, best_epoch = accuracy, epoch
            checkpoint(args.output / "best.pt", model, metadata, epoch, "fit")
    training_plot(args.output)
    if args.refit:
        model, optimizer = initialize(args, classes)
        full = batches(groups["fit"] + groups["val"], args, training=True)
        for epoch in range(1, best_epoch + 1):
            loss = train_epoch(model, full, optimizer, args.device)
            print(f"refit {epoch}/{best_epoch}: loss={loss:.4f}", flush=True)
        checkpoint(args.output / "final.pt", model, metadata, best_epoch, "fit+val")


def test_checkpoint(args):
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    groups, classes, digest = read_split(saved["dataset"], saved["limit_per_class"])
    if classes != saved["classes"] or digest != saved["manifest_sha256"]:
        raise ValueError("PJ2 manifest differs from the training checkpoint")
    model = Classifier(len(classes), "none")
    model.load_state_dict(saved.pop("state"))
    rows = groups["test"]
    args.output.mkdir(parents=True, exist_ok=True)
    pred, features = infer(model.to(args.device), batches(rows, args), args.device, keep_features=True)
    metrics = evaluate(rows, pred, classes, args.output)
    np.savez_compressed(args.output / "features.npz", features=np.concatenate(features),
                        image_id=[r["image_id"] for r in rows], label=[r["label"] for r in rows])
    write_json(args.output / "metrics.json", dict(metrics, **saved))
    prediction_plot(args.output, args.data_dir)
    print(metrics)
