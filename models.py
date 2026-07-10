"""
models.py
---------
Two architectures are compared in this project:

1. SimpleDefectCNN  - a small CNN trained from scratch (~1.2M params).
   Serves as the "no transfer learning" baseline, similar in spirit to the
   from-scratch LunaModel used for nodule classification in the reference
   book's second half.

2. EfficientNetDefect - torchvision's EfficientNet-B0 with ImageNet weights,
   fine-tuned with a replaced classifier head.

Both expose the same interface (`forward`, plus a `.get_target_layer()`
method) so train.py / evaluate.py / gradcam.py can treat them interchangeably.
"""

import torch
import torch.nn as nn
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights


class SimpleDefectCNN(nn.Module):
    """A compact 4-block CNN trained from scratch on 200x200 RGB crops."""

    def __init__(self, num_classes: int):
        super().__init__()

        def conv_block(in_ch, out_ch):
            return nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            )

        self.block1 = conv_block(3, 32)     # 200 -> 100
        self.block2 = conv_block(32, 64)    # 100 -> 50
        self.block3 = conv_block(64, 128)   # 50  -> 25
        self.block4 = conv_block(128, 256)  # 25  -> 12

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

        # Keep a handle to the last conv layer for Grad-CAM.
        self._target_layer = self.block4[3]  # final Conv2d in block4

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        return self.classifier(x)

    def get_target_layer(self):
        return self._target_layer


class EfficientNetDefect(nn.Module):
    """EfficientNet-B0 backbone (ImageNet-pretrained) with a new classifier head."""

    def __init__(self, num_classes: int, pretrained: bool = True, freeze_backbone: bool = False):
        super().__init__()
        weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = efficientnet_b0(weights=weights)

        in_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(0.3, inplace=True),
            nn.Linear(in_features, num_classes),
        )

        if freeze_backbone:
            for name, param in self.backbone.features.named_parameters():
                param.requires_grad = False

        # Last conv layer of the EfficientNet feature extractor - good Grad-CAM target.
        self._target_layer = self.backbone.features[-1][0]

    def forward(self, x):
        return self.backbone(x)

    def get_target_layer(self):
        return self._target_layer


def build_model(name: str, num_classes: int) -> nn.Module:
    name = name.lower()
    if name in {"simple_cnn", "cnn", "simplecnn"}:
        return SimpleDefectCNN(num_classes)
    if name in {"efficientnet", "efficientnet_b0", "effnet"}:
        return EfficientNetDefect(num_classes)
    raise ValueError(f"Unknown model name: {name}. Use 'simple_cnn' or 'efficientnet'.")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
