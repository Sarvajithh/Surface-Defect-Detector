"""
utils.py
--------
Shared building blocks for the defect-detection project: reproducibility
helpers, the Dataset class that reads the NEU-CLS folder layout, transform
factories, and small plotting utilities used by train.py / evaluate.py.

Keeping all of this in one module (rather than a config framework) mirrors
the "plain Python, no magic" style used throughout the reference textbook
code -- classes and functions you can read top to bottom.
"""

import os
import random
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

# ---------------------------------------------------------------------------
# Global project settings
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

IMAGE_SIZE = 200          # native NEU-CLS resolution
NUM_CHANNELS = 3          # images are converted to RGB even though NEU is grayscale
SEED = 42

# The six NEU-CLS defect categories. Folder names in the dataset use these
# (or close variants); CLASS_ALIASES below maps common alternate spellings
# to this canonical list so the dataset loader is robust to how the user
# unzipped things.
CLASS_NAMES = [
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches",
]

CLASS_ALIASES = {
    "cr": "crazing", "crazing": "crazing",
    "in": "inclusion", "inclusion": "inclusion", "inclusions": "inclusion",
    "pa": "patches", "patches": "patches",
    "ps": "pitted_surface", "pitted_surface": "pitted_surface", "pitted": "pitted_surface",
    "rs": "rolled-in_scale", "rolled-in_scale": "rolled-in_scale",
    "rolled_in_scale": "rolled-in_scale", "rolledinscale": "rolled-in_scale",
    "sc": "scratches", "scratches": "scratches", "scratch": "scratches",
}


def set_seed(seed: int = SEED) -> None:
    """Make runs reproducible across numpy / torch / python's random module."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ---------------------------------------------------------------------------
# Transforms
# ---------------------------------------------------------------------------
# ImageNet statistics are used because both models below use ImageNet-pretrained
# backbones; keeping normalization consistent with pretraining is what makes
# transfer learning actually help instead of hurt.

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def build_transforms(train: bool):
    """Return the torchvision transform pipeline for train or eval/inference."""
    if train:
        return transforms.Compose([
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class DefectDataset(Dataset):
    """
    Reads a directory laid out as:

        root/
            crazing/*.jpg
            inclusion/*.jpg
            patches/*.jpg
            pitted_surface/*.jpg
            rolled-in_scale/*.jpg
            scratches/*.jpg

    This matches the class-per-folder layout NEU-CLS ships in once unzipped
    (see data/README.md for exact download instructions). Class folder names
    are normalized via CLASS_ALIASES so minor naming differences between
    dataset mirrors don't break loading.

    A list of (path, label) tuples can also be passed directly via
    `samples=`, which is how train.py builds the train/val/test splits from
    a single root directory without duplicating files on disk.
    """

    def __init__(self, root=None, samples=None, transform=None):
        self.transform = transform
        self.class_to_idx = {name: i for i, name in enumerate(CLASS_NAMES)}

        if samples is not None:
            self.samples = samples
        else:
            self.samples = self._scan(Path(root))

        if len(self.samples) == 0:
            raise RuntimeError(
                f"No images found. Checked: {root}. "
                "See data/README.md for expected folder layout."
            )

    def _scan(self, root: Path):
        samples = []
        for folder in sorted(root.iterdir()):
            if not folder.is_dir():
                continue
            key = folder.name.strip().lower().replace(" ", "_")
            canonical = CLASS_ALIASES.get(key)
            if canonical is None:
                continue
            label = self.class_to_idx[canonical]
            for img_path in folder.glob("*"):
                if img_path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
                    samples.append((str(img_path), label))
        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        image = Image.open(path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label


def stratified_split(samples, val_frac=0.15, test_frac=0.15, seed=SEED):
    """
    Split a (path, label) list into train/val/test lists, preserving the
    per-class ratio in each split. NEU-CLS ships without an official
    train/val/test split, so we create our own deterministic one here.
    """
    rng = random.Random(seed)
    by_class = {}
    for path, label in samples:
        by_class.setdefault(label, []).append((path, label))

    train, val, test = [], [], []
    for label, items in by_class.items():
        rng.shuffle(items)
        n = len(items)
        n_val = int(n * val_frac)
        n_test = int(n * test_frac)
        val.extend(items[:n_val])
        test.extend(items[n_val:n_val + n_test])
        train.extend(items[n_val + n_test:])

    rng.shuffle(train)
    rng.shuffle(val)
    rng.shuffle(test)
    return train, val, test


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------

def plot_training_curves(history: dict, out_path: Path):
    """history: {'train_loss': [...], 'val_loss': [...], 'train_acc': [...], 'val_acc': [...]}"""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    axes[0].plot(history["train_loss"], label="train")
    axes[0].plot(history["val_loss"], label="val")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("epoch")
    axes[0].legend()

    axes[1].plot(history["train_acc"], label="train")
    axes[1].plot(history["val_acc"], label="val")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("epoch")
    axes[1].legend()

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_confusion_matrix(cm: np.ndarray, class_names, out_path: Path, normalize=True):
    if normalize:
        cm = cm.astype("float") / (cm.sum(axis=1, keepdims=True) + 1e-8)

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1 if normalize else cm.max())
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion Matrix" + (" (normalized)" if normalize else ""))

    fmt = ".2f" if normalize else "d"
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], fmt),
                     ha="center", va="center",
                     color="white" if cm[i, j] > thresh else "black", fontsize=8)

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def denormalize(tensor_img: torch.Tensor) -> np.ndarray:
    """Undo ImageNet normalization for display. Returns HWC float array in [0, 1]."""
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    img = tensor_img.cpu() * std + mean
    img = img.clamp(0, 1).permute(1, 2, 0).numpy()
    return img
