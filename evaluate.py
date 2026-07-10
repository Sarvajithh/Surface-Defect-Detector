"""
evaluate.py
-----------
Loads a trained checkpoint and reports Accuracy, Precision, Recall, F1
(macro and per-class), plus a confusion matrix, on the held-out test split.

    python evaluate.py --model simple_cnn
    python evaluate.py --model efficientnet

Also supports comparing two saved checkpoints side by side:

    python evaluate.py --compare simple_cnn efficientnet
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    confusion_matrix, classification_report,
)
from torch.utils.data import DataLoader

from models import build_model
from utils import (
    CLASS_NAMES, DATA_DIR, MODELS_DIR, OUTPUTS_DIR,
    DefectDataset, build_transforms, stratified_split,
    set_seed, get_device, plot_confusion_matrix,
)


def load_checkpoint(model_name: str, device):
    ckpt_path = MODELS_DIR / f"{model_name}_best.pth"
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"No checkpoint found at {ckpt_path}. Train the model first with:\n"
            f"  python train.py --model {model_name}"
        )
    checkpoint = torch.load(ckpt_path, map_location=device)
    model = build_model(model_name, num_classes=len(CLASS_NAMES))
    model.load_state_dict(checkpoint["model_state"])
    model.to(device).eval()
    return model, checkpoint


@torch.no_grad()
def collect_predictions(model, loader, device):
    all_preds, all_labels = [], []
    for images, labels in loader:
        images = images.to(device)
        logits = model(images)
        preds = logits.argmax(dim=1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels.numpy())
    return np.array(all_labels), np.array(all_preds)


def evaluate_model(model_name: str, data_dir: str, batch_size: int = 32):
    set_seed()
    device = get_device()

    data_root = Path(data_dir)
    all_samples = DefectDataset(root=data_root).samples
    _, _, test_samples = stratified_split(all_samples)
    print(f"Test set size: {len(test_samples)} images")

    test_ds = DefectDataset(samples=test_samples, transform=build_transforms(train=False))
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=2)

    model, checkpoint = load_checkpoint(model_name, device)
    print(f"Loaded {model_name} checkpoint from epoch {checkpoint['epoch']} "
          f"(val_acc at save time = {checkpoint['val_acc']:.4f})")

    y_true, y_pred = collect_predictions(model, test_loader, device)

    accuracy = accuracy_score(y_true, y_pred)
    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASS_NAMES))))
    report = classification_report(
        y_true, y_pred, target_names=CLASS_NAMES, zero_division=0, output_dict=True
    )

    print("\n=== Test-set metrics ===")
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision (macro): {precision_macro:.4f}")
    print(f"Recall    (macro): {recall_macro:.4f}")
    print(f"F1-score  (macro): {f1_macro:.4f}\n")
    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES, zero_division=0))

    cm_path = OUTPUTS_DIR / "plots" / f"{model_name}_confusion_matrix.png"
    plot_confusion_matrix(cm, CLASS_NAMES, cm_path)
    print(f"Saved confusion matrix to {cm_path}")

    metrics_path = OUTPUTS_DIR / f"{model_name}_test_metrics.json"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_path, "w") as f:
        json.dump({
            "accuracy": accuracy,
            "precision_macro": precision_macro,
            "recall_macro": recall_macro,
            "f1_macro": f1_macro,
            "per_class_report": report,
            "confusion_matrix": cm.tolist(),
        }, f, indent=2)
    print(f"Saved full metrics to {metrics_path}")

    return {"accuracy": accuracy, "precision_macro": precision_macro,
            "recall_macro": recall_macro, "f1_macro": f1_macro}


def main():
    parser = argparse.ArgumentParser(description="Evaluate a trained defect classifier.")
    parser.add_argument("--model", choices=["simple_cnn", "efficientnet"], default=None)
    parser.add_argument("--compare", nargs="+", choices=["simple_cnn", "efficientnet"], default=None,
                         help="Evaluate multiple models and print a side-by-side summary.")
    parser.add_argument("--data-dir", default=str(DATA_DIR / "NEU-CLS"))
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    if args.compare:
        results = {}
        for name in args.compare:
            print(f"\n{'=' * 60}\nEvaluating: {name}\n{'=' * 60}")
            results[name] = evaluate_model(name, args.data_dir, args.batch_size)

        print(f"\n{'=' * 60}\nModel comparison (test set)\n{'=' * 60}")
        header = f"{'Model':<15}{'Accuracy':<12}{'Precision':<12}{'Recall':<12}{'F1':<12}"
        print(header)
        for name, m in results.items():
            print(f"{name:<15}{m['accuracy']:<12.4f}{m['precision_macro']:<12.4f}"
                  f"{m['recall_macro']:<12.4f}{m['f1_macro']:<12.4f}")
        return

    if args.model is None:
        parser.error("Provide --model or --compare.")

    evaluate_model(args.model, args.data_dir, args.batch_size)


if __name__ == "__main__":
    main()
