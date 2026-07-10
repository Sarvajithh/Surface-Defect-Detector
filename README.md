# Industrial Surface Defect Detection with Explainable AI

A small, self-contained PyTorch project that classifies steel surface
defects and explains *why* the model made each prediction using Grad-CAM.
Two architectures — a CNN trained from scratch and a fine-tuned
EfficientNet-B0 — are trained and compared on the same data and metrics.

<p align="center">
  <em>input image → predicted defect class → Grad-CAM heatmap showing where the model looked</em>
</p>

## Why this project

Automated visual inspection is one of the more concrete, well-scoped uses
of CNNs in manufacturing: images are small, classes are well defined, and
"trust but verify" matters — an inspector shouldn't accept a defect
classification without seeing *what pixels drove it*. That's the point of
the Grad-CAM step here: it's not a bolt-on visualization, it's the
deliverable that makes the classifier usable on a factory floor.

## Dataset

[NEU Surface Defect Database (NEU-CLS)](data/README.md) — 1,800 grayscale
200x200 images across 6 balanced classes of hot-rolled steel defects
(crazing, inclusion, patches, pitted surface, rolled-in scale, scratches).
~36 MB, well under the 500 MB budget. See [`data/README.md`](data/README.md)
for download instructions and expected folder layout. The dataset ships
without an official split, so `utils.stratified_split` builds a
deterministic 70/15/15 train/val/test split, stratified per class, at
load time.

## Models compared

| Model | Description | Params (trainable) |
|---|---|---|
| `simple_cnn` | 4-block CNN trained from scratch (`models.SimpleDefectCNN`) | ~1.2M |
| `efficientnet` | EfficientNet-B0, ImageNet-pretrained, fine-tuned head + backbone (`models.EfficientNetDefect`) | ~4.0M |

Both share the same training loop, augmentation pipeline, loss, and
evaluation code, so the comparison in the results section below isolates
the effect of architecture / transfer learning rather than differences in
setup.

## Project structure

```
project/
├── data/
│   └── README.md          # dataset download + folder layout instructions
├── models/                 # saved checkpoints land here (*_best.pth)
├── outputs/
│   ├── plots/               # training curves, confusion matrices
│   └── gradcam/              # per-image Grad-CAM panels from predict.py
├── utils.py                # dataset class, transforms, split logic, plotting
├── models.py                # SimpleDefectCNN + EfficientNetDefect definitions
├── gradcam.py                # Grad-CAM implementation (forward/backward hooks)
├── train.py                  # training loop + checkpointing
├── evaluate.py                # test-set metrics: accuracy/precision/recall/F1/confusion matrix
├── predict.py                  # single-image inference + Grad-CAM overlay
├── requirements.txt
└── README.md
```

## Setup

```bash
pip install -r requirements.txt
```

Then download NEU-CLS as described in [`data/README.md`](data/README.md)
so you end up with `data/NEU-CLS/<class_name>/*.jpg`.

## Usage

**Train** (run once per architecture):

```bash
python train.py --model simple_cnn --epochs 25
python train.py --model efficientnet --epochs 15
```

Best checkpoints (by validation accuracy) are saved to
`models/simple_cnn_best.pth` and `models/efficientnet_best.pth`. Training
curves are written to `outputs/plots/`.

**Evaluate** on the held-out test split:

```bash
python evaluate.py --model simple_cnn
python evaluate.py --model efficientnet

# or compare both in one shot:
python evaluate.py --compare simple_cnn efficientnet
```

Prints accuracy, macro precision/recall/F1, and a full per-class
classification report; saves a confusion-matrix plot to `outputs/plots/`
and the full metrics as JSON to `outputs/`.

**Predict** a single image with a Grad-CAM explanation:

```bash
python predict.py --image path/to/surface.jpg --model efficientnet
```

Prints the predicted class and per-class probabilities, and saves a
side-by-side input/Grad-CAM panel to `outputs/gradcam/`.

## Method notes

- **Splits**: stratified 70/15/15 train/val/test, fixed seed, computed
  once per run from the full image list — no separate copies of the data
  are made on disk.
- **Augmentation** (train only): resize to 200x200, random horizontal/
  vertical flip, random rotation (±15°), color jitter. Steel surface
  defects have no canonical "up" orientation, so flips and rotations are
  safe augmentations here (unlike, say, digit classification).
- **Normalization**: ImageNet mean/std, since both models use
  ImageNet-pretrained-compatible backbones (EfficientNet directly;
  SimpleDefectCNN for a fair apples-to-apples input pipeline).
- **Optimization**: AdamW + `ReduceLROnPlateau` on validation accuracy,
  early stopping on a configurable patience.
- **Grad-CAM**: implemented from scratch in `gradcam.py` with forward/
  backward hooks on each model's final convolutional layer — no external
  Grad-CAM library, so the mechanics (activation × pooled gradient, ReLU,
  upsample) stay visible.

## Results

Fill in after running both `train.py` and `evaluate.py --compare simple_cnn efficientnet`
on your machine (numbers depend on hardware/epochs/seed variance):

| Model | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) |
|---|---|---|---|---|
| `simple_cnn` | – | – | – | – |
| `efficientnet` | – | – | – | – |

Confusion matrices for both models are saved to
`outputs/plots/<model>_confusion_matrix.png` after running `evaluate.py`.

## Acknowledgements

The coding style of this project — plain, modular Python scripts over
notebooks; a `Dataset` class as the single source of truth for how raw
files become tensors; an explicit per-epoch training loop with
checkpointing on validation metric improvement — is inspired by the
training pipeline used in
[*Deep Learning with PyTorch*, 2nd Edition (code repository)](https://github.com/deep-learning-with-pytorch/dlwpt-code-2e),
particularly its Part 2 (LUNA) pipeline structure. No code, notebooks, or
project structure from that repository are copied or reused directly;
this is an original project built for a different task (2D surface-defect
classification with Grad-CAM explainability) on a different dataset.

## License

MIT — see individual files for any third-party attributions (NEU-CLS
dataset citation above; EfficientNet-B0 weights via `torchvision`, under
the BSD-style torchvision license).
