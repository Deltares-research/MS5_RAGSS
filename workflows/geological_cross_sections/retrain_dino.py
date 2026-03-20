"""
DINOv2 Fine-tuning for Geological Figure Classification
Classes: boreholes, geological_sections, maps, other, seismic_sections

Expected directory structure:
    training_images/
        boreholes/
        geological_sections/
        maps/
        other/
        seismic_sections/
    test_images/
        boreholes/
        geological_sections/
        maps/
        other/
        seismic_sections/
"""

import copy
import os
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, transforms

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
CONFIG = {
    "train_dir":       r"P:\11212711-ragsms5\dino_classifier\classifier_dataset\training_images",
    "test_dir":        r"P:\11212711-ragsms5\dino_classifier\classifier_dataset\test_images",
    "model_name":      "dinov2_vitb14",   # or dinov2_vitl14 for more capacity
    "num_classes":     5,
    "image_size":      224,
    "batch_size":      16,
    "num_epochs":      30,
    "unfreeze_blocks": 4,                 # how many transformer blocks to unfreeze (0 = head only)
    "lr_backbone":     1e-5,
    "lr_head":         1e-3,
    "weight_decay":    0.01,
    "early_stopping_patience": 7,
    "checkpoint_path": r"P:\11212711-ragsms5\dino_classifier\trained_dino_classifier\best_dino_geo.pth",
    "device":          "cuda" if torch.cuda.is_available() else "cpu",
}

CLASS_NAMES = ["boreholes", "geological_sections", "maps", "other", "seismic_sections"]

# ─────────────────────────────────────────────
# TRANSFORMS
# ─────────────────────────────────────────────
# NOTE: Avoid vertical flips and aggressive crops —
# geological figures have meaningful vertical orientation.
train_transform = transforms.Compose([
    transforms.Resize((CONFIG["image_size"], CONFIG["image_size"])),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(5),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

test_transform = transforms.Compose([
    transforms.Resize((CONFIG["image_size"], CONFIG["image_size"])),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

# ─────────────────────────────────────────────
# DATASETS & DATALOADERS
# ─────────────────────────────────────────────
def build_dataloaders(config):
    train_dataset = datasets.ImageFolder(config["train_dir"], transform=train_transform)
    test_dataset  = datasets.ImageFolder(config["test_dir"],  transform=test_transform)

    print(f"Training samples : {len(train_dataset)}")
    print(f"Test samples     : {len(test_dataset)}")
    print(f"Class mapping    : {train_dataset.class_to_idx}")

    # Weighted sampler to handle class imbalance
    targets = [s[1] for s in train_dataset.samples]
    class_counts = np.bincount(targets)
    class_weights = 1.0 / class_counts
    sample_weights = [class_weights[t] for t in targets]
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)

    train_loader = DataLoader(
        train_dataset,
        batch_size=config["batch_size"],
        sampler=sampler,
        num_workers=4,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=config["batch_size"],
        shuffle=False,
        num_workers=4,
        pin_memory=True,
    )
    return train_loader, test_loader, train_dataset.class_to_idx


# ─────────────────────────────────────────────
# MODEL
# ─────────────────────────────────────────────
class DinoGeoClassifier(nn.Module):
    def __init__(self, model_name: str, num_classes: int, unfreeze_blocks: int):
        super().__init__()
        self.backbone = torch.hub.load("facebookresearch/dinov2", model_name)
        embed_dim = self.backbone.embed_dim  # 768 for vitb14, 1024 for vitl14

        # Classification head
        self.head = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, 256),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

        # Freeze the entire backbone first
        for param in self.backbone.parameters():
            param.requires_grad = False

        # Then selectively unfreeze the last N transformer blocks
        if unfreeze_blocks > 0:
            for block in self.backbone.blocks[-unfreeze_blocks:]:
                for param in block.parameters():
                    param.requires_grad = True
            # Also unfreeze the final norm layer
            for param in self.backbone.norm.parameters():
                param.requires_grad = True

        frozen = sum(p.numel() for p in self.backbone.parameters() if not p.requires_grad)
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"Frozen backbone params : {frozen:,}")
        print(f"Trainable params       : {trainable:,}")

    def forward(self, x):
        features = self.backbone(x)   # CLS token: (B, embed_dim)
        return self.head(features)


# ─────────────────────────────────────────────
# TRAINING LOOP
# ─────────────────────────────────────────────
def train_one_epoch(model, loader, optimizer, criterion, scaler, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()

        with torch.autocast(device_type=device, dtype=torch.float16, enabled=(device == "cuda")):
            outputs = model(images)
            loss = criterion(outputs, labels)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item() * images.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += images.size(0)

    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels = [], []

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)

        total_loss += loss.item() * images.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += images.size(0)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    return total_loss / total, correct / total, all_preds, all_labels


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def main():
    device = CONFIG["device"]
    print(f"\nUsing device: {device}\n")

    train_loader, test_loader, class_to_idx = build_dataloaders(CONFIG)

    model = DinoGeoClassifier(
        model_name=CONFIG["model_name"],
        num_classes=CONFIG["num_classes"],
        unfreeze_blocks=CONFIG["unfreeze_blocks"],
    ).to(device)

    # Differential learning rates: lower for backbone, higher for head
    optimizer = AdamW([
        {"params": [p for p in model.backbone.parameters() if p.requires_grad],
         "lr": CONFIG["lr_backbone"]},
        {"params": model.head.parameters(),
         "lr": CONFIG["lr_head"]},
    ], weight_decay=CONFIG["weight_decay"])

    scheduler = CosineAnnealingLR(optimizer, T_max=CONFIG["num_epochs"])
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    scaler    = torch.cuda.amp.GradScaler(enabled=(device == "cuda"))

    best_val_acc  = 0.0
    best_model_wts = copy.deepcopy(model.state_dict())
    patience_counter = 0

    print("\n── Training ──────────────────────────────────────────")
    for epoch in range(1, CONFIG["num_epochs"] + 1):
        t0 = time.time()
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, scaler, device)
        val_loss, val_acc, _, _ = evaluate(model, test_loader, criterion, device)
        scheduler.step()

        elapsed = time.time() - t0
        print(f"Epoch {epoch:>3}/{CONFIG['num_epochs']} | "
              f"Train Loss: {train_loss:.4f}  Acc: {train_acc:.3f} | "
              f"Val Loss: {val_loss:.4f}  Acc: {val_acc:.3f} | "
              f"{elapsed:.1f}s")

        # Save best checkpoint
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_wts = copy.deepcopy(model.state_dict())
            torch.save({
                "epoch": epoch,
                "model_state_dict": best_model_wts,
                "val_acc": best_val_acc,
                "class_to_idx": class_to_idx,
                "config": CONFIG,
            }, CONFIG["checkpoint_path"])
            print(f"  ✓ New best model saved (val_acc={best_val_acc:.3f})")
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= CONFIG["early_stopping_patience"]:
                print(f"\nEarly stopping after {epoch} epochs (no improvement for {patience_counter} epochs).")
                break

    # ── Final evaluation ──────────────────────────────────
    print("\n── Final Evaluation on Test Set ──────────────────────")
    model.load_state_dict(best_model_wts)
    _, test_acc, all_preds, all_labels = evaluate(model, test_loader, criterion, device)

    print(f"\nTest Accuracy: {test_acc:.4f}\n")
    print(classification_report(all_labels, all_preds, target_names=CLASS_NAMES))

    print("\nConfusion Matrix (rows=true, cols=predicted):")
    cm = confusion_matrix(all_labels, all_preds)
    header = f"{'':20s}" + "".join(f"{c[:8]:>10s}" for c in CLASS_NAMES)
    print(header)
    for i, row in enumerate(cm):
        print(f"{CLASS_NAMES[i]:20s}" + "".join(f"{v:>10d}" for v in row))


if __name__ == "__main__":
    main()
