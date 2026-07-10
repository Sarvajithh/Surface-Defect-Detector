"""
train.py
--------
Trains a defect-classification model on NEU-CLS and checkpoints the best
weights (by validation accuracy) to models/<name>_best.pth.

Run one architecture at a time, e.g.:

    python train.py --model simple_cnn --epochs 25
    python train.py --model efficientnet --epochs 15

Run both back to back for the architecture comparison in the README:

    python train.py --model simple_cnn --epochs 25
    python train.py --model efficientnet --epochs 15
    python evaluate.py --model simple_cnn
    python evaluate.py --model efficientnet
"""

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from models import build_model, count_parameters
from utils import (
    CLASS_NAMES, DATA_DIR, MODELS_DIR, OUTPUTS_DIR,
    DefectDataset, build_transforms, stratified_split,
    set_seed, get_device, plot_training_curves,
)


def run_epoch(model, loader, criterion, optimizer, device, train: bool):
    model.train() if train else model.eval()

    total_loss, total_correct, total_seen = 0.0, 0, 0
    torch.set_grad_enabled(train)

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        if train:
            optimizer.zero_grad()

        logits = model(images)
        loss = criterion(logits, labels)

        if train:
            loss.backward()
            optimizer.step()

        total_loss += loss.item() * images.size(0)
        total_correct += (logits.argmax(dim=1) == labels).sum().item()
        total_seen += images.size(0)

    torch.set_grad_enabled(True)
    return total_loss / total_seen, total_correct / total_seen


def main():
    parser = argparse.ArgumentParser(description="Train a surface-defect classifier.")
    parser.add_argument("--model", choices=["simple_cnn", "efficientnet"], default="simple_cnn")
    parser.add_argument("--data-dir", default=str(DATA_DIR / "NEU-CLS"),
                         help="Folder containing one subfolder per defect class.")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=6,
                         help="Early-stopping patience on validation accuracy.")
    parser.add_argument("--num-workers", type=int, default=2)
    args = parser.parse_args()

    set_seed()
    device = get_device()
    print(f"Using device: {device}")

    data_root = Path(args.data_dir)
    all_samples = DefectDataset(root=data_root).samples
    train_samples, val_samples, _ = stratified_split(all_samples)
    print(f"Train/Val split: {len(train_samples)} / {len(val_samples)} images "
          f"(test set is held out for evaluate.py)")

    train_ds = DefectDataset(samples=train_samples, transform=build_transforms(train=True))
    val_ds = DefectDataset(samples=val_samples, transform=build_transforms(train=False))

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                               num_workers=args.num_workers, pin_memory=(device.type == "cuda"))
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.num_workers, pin_memory=(device.type == "cuda"))

    model = build_model(args.model, num_classes=len(CLASS_NAMES)).to(device)
    print(f"Model: {args.model} | trainable params: {count_parameters(model):,}")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    best_path = MODELS_DIR / f"{args.model}_best.pth"

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_acc = 0.0
    epochs_without_improvement = 0

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()

        train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer, device, train=True)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, optimizer, device, train=False)
        scheduler.step(val_acc)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        elapsed = time.time() - t0
        print(f"Epoch {epoch:03d}/{args.epochs} | "
              f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
              f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} | {elapsed:.1f}s")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            epochs_without_improvement = 0
            torch.save({
                "model_name": args.model,
                "model_state": model.state_dict(),
                "class_names": CLASS_NAMES,
                "val_acc": val_acc,
                "epoch": epoch,
            }, best_path)
            print(f"  -> new best (val_acc={val_acc:.4f}), saved to {best_path}")
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                print(f"Early stopping: no improvement for {args.patience} epochs.")
                break

    curves_path = OUTPUTS_DIR / "plots" / f"{args.model}_training_curves.png"
    plot_training_curves(history, curves_path)
    print(f"Saved training curves to {curves_path}")

    history_path = OUTPUTS_DIR / f"{args.model}_history.json"
    history_path.parent.mkdir(parents=True, exist_ok=True)
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)

    print(f"Best validation accuracy: {best_val_acc:.4f}")
    print(f"Best checkpoint: {best_path}")


if __name__ == "__main__":
    main()
