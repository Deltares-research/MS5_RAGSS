"""
Train + test an image classifier with PyTorch using a directory-per-class layout.

Expected dataset layout (example):

root/
  boreholes/
    img001.jpg
    ...
  geological_sections/
  maps/
  other/
  seismic_sections/

Usage (from terminal):
  python train_classifier.py \
    --data_dir /path/to/root \
    --epochs 15 \
    --batch_size 32 \
    --val_ratio 0.2 \
    --lr 3e-4 \
    --model resnet18 \
    --out_dir runs/geology_cls

This script:
- Builds datasets with torchvision.datasets.ImageFolder
- Makes a stratified train/val split based on ImageFolder targets
- Uses transfer learning (ResNet18 by default) with ImageNet weights
- Trains with mixed precision (if CUDA) + saves best checkpoint
- Evaluates on the validation split with accuracy, per-class accuracy, and a confusion matrix
- Optionally exports the model to TorchScript
"""

from __future__ import annotations

import argparse
import itertools
import os
import random
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Subset
import torchvision
from torchvision import transforms


# ----------------------------
# Utils
# ----------------------------


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def available_device() -> torch.device:
    return torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available() else "cpu"
    )


@dataclass
class Config:
    data_dir: str
    out_dir: str
    epochs: int = 15
    batch_size: int = 32
    lr: float = 3e-4
    weight_decay: float = 1e-4
    val_ratio: float = 0.2
    num_workers: int = 4
    model_name: str = "resnet18"  # resnet18 | resnet50 | efficientnet_b0
    freeze_backbone: bool = True
    patience: int = 5  # early stopping
    img_size: int = 224
    export_torchscript: bool = False


# ----------------------------
# Data
# ----------------------------


class WithTransform(torch.utils.data.Dataset):
    """A picklable wrapper that applies a transform to a Subset.
    Defined at module scope so DataLoader workers (num_workers>0)
    can pickle it without errors.
    """

    def __init__(self, subset: Subset, transform):
        self.subset = subset
        self.transform = transform
        self.classes = subset.dataset.classes
        self.class_to_idx = subset.dataset.class_to_idx
        self.loader = subset.dataset.loader
        # Cache the (path, target) pairs corresponding to indices
        self.samples = [subset.dataset.samples[i] for i in subset.indices]

    def __len__(self):
        return len(self.subset)

    def __getitem__(self, i):
        path, target = self.samples[i]
        img = self.loader(path)
        if self.transform is not None:
            img = self.transform(img)
        return img, target


def build_transforms(img_size: int = 224):
    # ImageNet normalization
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]

    train_tfms = transforms.Compose(
        [
            transforms.RandomResizedCrop(img_size, scale=(0.7, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(
                brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )

    eval_tfms = transforms.Compose(
        [
            transforms.Resize(int(img_size * 1.14)),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )
    return train_tfms, eval_tfms


def stratified_split_indices(
    targets: List[int], val_ratio: float, seed: int = 42
) -> Tuple[List[int], List[int]]:
    rng = np.random.default_rng(seed)
    targets = np.array(targets)
    train_idx, val_idx = [], []
    classes = np.unique(targets)
    for c in classes:
        idx_c = np.where(targets == c)[0]
        rng.shuffle(idx_c)
        n_val = max(1, int(round(len(idx_c) * val_ratio))) if len(idx_c) > 1 else 1
        val_idx.extend(idx_c[:n_val].tolist())
        train_idx.extend(idx_c[n_val:].tolist())
    # Shuffle final lists for good measure
    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    return train_idx, val_idx


def make_dataloaders(cfg: Config):
    train_tfms, eval_tfms = build_transforms(cfg.img_size)

    # Load full dataset with ImageFolder; augmentations only applied in DataLoader via transform argument
    full_ds = torchvision.datasets.ImageFolder(root=cfg.data_dir, transform=None)
    # Create stratified split using the targets from ImageFolder
    train_indices, val_indices = stratified_split_indices(
        full_ds.targets, cfg.val_ratio, seed=42
    )

    # Wrap subsets with different transforms (module-level class so it's picklable)
    train_ds = WithTransform(Subset(full_ds, train_indices), train_tfms)
    val_ds = WithTransform(Subset(full_ds, val_indices), eval_tfms)

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=True,
    )

    return train_loader, val_loader, full_ds.classes


# ----------------------------
# Model
# ----------------------------


def build_model(model_name: str, num_classes: int) -> nn.Module:
    name = model_name.lower()
    if name == "resnet18":
        try:
            weights = torchvision.models.ResNet18_Weights.DEFAULT
            model = torchvision.models.resnet18(weights=weights)
        except AttributeError:
            model = torchvision.models.resnet18(pretrained=True)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
        return model
    elif name == "resnet50":
        try:
            weights = torchvision.models.ResNet50_Weights.DEFAULT
            model = torchvision.models.resnet50(weights=weights)
        except AttributeError:
            model = torchvision.models.resnet50(pretrained=True)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
        return model
    elif name == "efficientnet_b0":
        try:
            weights = torchvision.models.EfficientNet_B0_Weights.DEFAULT
            model = torchvision.models.efficientnet_b0(weights=weights)
        except AttributeError:
            model = torchvision.models.efficientnet_b0(pretrained=True)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
        return model
    else:
        raise ValueError(f"Unknown model: {model_name}")


def freeze_backbone_layers(model: nn.Module):
    for name, p in model.named_parameters():
        # Keep final classifier trainable
        if any(k in name for k in ["fc", "classifier"]):
            p.requires_grad = True
        else:
            p.requires_grad = False


# ----------------------------
# Training
# ----------------------------


def train_one_epoch(model, loader, criterion, optimizer, device, scaler=None):
    model.train()
    epoch_loss = 0.0
    correct = 0
    total = 0

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        if scaler is not None:
            with torch.amp.autocast(device_type=device.type):
                outputs = model(images)
                loss = criterion(outputs, targets)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(images)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

        epoch_loss += loss.item() * images.size(0)
        _, preds = outputs.max(1)
        correct += preds.eq(targets).sum().item()
        total += targets.size(0)

    return epoch_loss / total, correct / total


def evaluate(model, loader, criterion, device, num_classes: int):
    model.eval()
    epoch_loss = 0.0
    correct = 0
    total = 0

    cm = np.zeros((num_classes, num_classes), dtype=np.int64)  # [true, pred]

    with torch.no_grad():
        for images, targets in loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            outputs = model(images)
            loss = criterion(outputs, targets)

            epoch_loss += loss.item() * images.size(0)
            _, preds = outputs.max(1)
            correct += preds.eq(targets).sum().item()
            total += targets.size(0)

            for t, p in zip(targets.cpu().numpy(), preds.cpu().numpy()):
                cm[t, p] += 1

    acc = correct / total if total else 0.0
    return epoch_loss / max(total, 1), acc, cm


def per_class_accuracy(cm: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        accs = np.diag(cm) / cm.sum(axis=1)
        accs[np.isnan(accs)] = 0.0
    return accs


# ----------------------------
# Orchestration
# ----------------------------


def fit(cfg: Config):
    device = available_device()
    print(f"Using device: {device}")
    set_seed(42)

    os.makedirs(cfg.out_dir, exist_ok=True)

    train_loader, val_loader, classes = make_dataloaders(cfg)
    num_classes = len(classes)

    model = build_model(cfg.model_name, num_classes)
    if cfg.freeze_backbone:
        freeze_backbone_layers(model)

    model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=cfg.epochs)
    scaler = torch.amp.GradScaler(enabled=(device.type == "cuda"))

    best_val_acc = 0.0
    best_path = os.path.join(cfg.out_dir, "best.pt")
    no_improve = 0

    for epoch in range(1, cfg.epochs + 1):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device, scaler
        )
        val_loss, val_acc, cm = evaluate(
            model, val_loader, criterion, device, num_classes
        )
        scheduler.step()

        print(
            f"Epoch {epoch:02d}/{cfg.epochs} | Train loss {train_loss:.4f} acc {train_acc:.4f} | Val loss {val_loss:.4f} acc {val_acc:.4f}"
        )

        # Save last
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "classes": classes,
                "config": vars(cfg),
            },
            os.path.join(cfg.out_dir, "last.pt"),
        )

        # Save best
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            no_improve = 0
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "classes": classes,
                    "config": vars(cfg),
                },
                best_path,
            )
        else:
            no_improve += 1

        # Early stopping
        if no_improve >= cfg.patience:
            print(
                f"Early stopping at epoch {epoch} (no improvement for {cfg.patience} epochs)"
            )
            break

    # Final eval with the best checkpoint
    print("\nLoading best checkpoint for final evaluation...")
    ckpt = torch.load(best_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    _, final_val_acc, final_cm = evaluate(
        model, val_loader, criterion, device, num_classes
    )

    print("\nClasses:")
    for i, cname in enumerate(classes):
        print(f"  {i}: {cname}")

    print(f"\nValidation accuracy: {final_val_acc:.4f}")
    cls_accs = per_class_accuracy(final_cm)
    print("Per-class accuracy:")
    for cname, a in zip(classes, cls_accs):
        print(f"  {cname:22s}: {a:.3f}")

    # Pretty print confusion matrix
    print("\nConfusion matrix [true x pred]:")
    header = "       " + " ".join([f"{c[:6]:>7s}" for c in classes])
    print(header)
    for i, row in enumerate(final_cm):
        row_str = " ".join([f"{n:7d}" for n in row])
        print(f"{classes[i][:6]:>6s} {row_str}")

    # Optional export
    if cfg.export_torchscript:
        example = torch.randn(1, 3, cfg.img_size, cfg.img_size).to(device)
        model.eval()
        traced = torch.jit.trace(model, example)
        ts_path = os.path.join(cfg.out_dir, "model_traced.pt")
        traced.save(ts_path)
        print(f"Saved TorchScript to: {ts_path}")

    print(f"\nBest checkpoint saved to: {best_path}")


# ----------------------------
# Entry point
# ----------------------------


def parse_args() -> Config:
    p = argparse.ArgumentParser(
        description="Train an image classifier from a directory-per-class dataset"
    )
    p.add_argument(
        "--data_dir", type=str, required=True, help="Root folder with class subfolders"
    )
    p.add_argument(
        "--out_dir",
        type=str,
        default="runs/geology_cls",
        help="Output folder for checkpoints",
    )
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--val_ratio", type=float, default=0.2)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument(
        "--model",
        type=str,
        default="resnet18",
        choices=["resnet18", "resnet50", "efficientnet_b0"],
    )
    p.add_argument(
        "--unfreeze",
        action="store_true",
        help="Unfreeze backbone (fine-tune full network)",
    )
    p.add_argument("--img_size", type=int, default=224)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--export_torchscript", action="store_true")

    args = p.parse_args()

    return Config(
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        val_ratio=args.val_ratio,
        num_workers=args.num_workers,
        model_name=args.model,
        freeze_backbone=(not args.unfreeze),
        patience=args.patience,
        img_size=args.img_size,
        export_torchscript=args.export_torchscript,
    )


if __name__ == "__main__":
    cfg = Config(
        data_dir=r"P:\11210295-003-data-mining\Documents Mitchel\Deltares\Main documents\Redesign and implementation docs\Image classifier documents",
        out_dir="runs/geology_cls_retry",
        epochs=30,
        batch_size=32,
        lr=3e-4,
        weight_decay=1e-4,
        val_ratio=0.2,
        num_workers=4,
        model_name="efficientnet_b0",
        freeze_backbone=True,
        patience=5,
        img_size=224,
        export_torchscript=False,
    )
    fit(cfg)
