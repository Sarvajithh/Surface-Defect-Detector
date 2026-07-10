"""
predict.py
----------
Run inference on a single image and save a Grad-CAM explanation alongside
the prediction.

    python predict.py --image path/to/surface.jpg --model efficientnet

Outputs:
    - Prints the predicted class and per-class probabilities to stdout.
    - Saves outputs/gradcam/<image_stem>_<model>_gradcam.png, a side-by-side
      panel of the original image and the Grad-CAM overlay.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image
import matplotlib.pyplot as plt

from models import build_model
from gradcam import GradCAM, overlay_heatmap_on_image
from utils import CLASS_NAMES, MODELS_DIR, OUTPUTS_DIR, build_transforms, get_device


def load_model(model_name: str, device):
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
    return model


def predict_image(image_path: str, model_name: str = "efficientnet", save_gradcam: bool = True):
    device = get_device()
    model = load_model(model_name, device)

    pil_image = Image.open(image_path).convert("RGB")
    transform = build_transforms(train=False)
    input_tensor = transform(pil_image).unsqueeze(0).to(device)

    # Also keep an un-normalized, resized copy of the image for display.
    display_image = pil_image.resize((200, 200))
    display_array = np.array(display_image).astype(np.float32) / 255.0

    cam_engine = GradCAM(model, model.get_target_layer())
    heatmap, pred_idx, probs = cam_engine(input_tensor)
    cam_engine.remove_hooks()

    pred_class = CLASS_NAMES[pred_idx]
    confidence = probs[pred_idx]

    print(f"\nImage: {image_path}")
    print(f"Model: {model_name}")
    print(f"Predicted class: {pred_class}  (confidence: {confidence:.4f})\n")
    print("All class probabilities:")
    for name, p in sorted(zip(CLASS_NAMES, probs), key=lambda x: -x[1]):
        marker = " <-- predicted" if name == pred_class else ""
        print(f"  {name:<18} {p:.4f}{marker}")

    if save_gradcam:
        overlay = overlay_heatmap_on_image(display_array, heatmap)

        fig, axes = plt.subplots(1, 2, figsize=(8, 4))
        axes[0].imshow(display_array)
        axes[0].set_title("Input")
        axes[0].axis("off")

        axes[1].imshow(overlay)
        axes[1].set_title(f"Grad-CAM: {pred_class} ({confidence:.2f})")
        axes[1].axis("off")

        fig.tight_layout()
        out_dir = OUTPUTS_DIR / "gradcam"
        out_dir.mkdir(parents=True, exist_ok=True)
        stem = Path(image_path).stem
        out_path = out_dir / f"{stem}_{model_name}_gradcam.png"
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        print(f"\nSaved Grad-CAM visualization to {out_path}")

    return pred_class, confidence, dict(zip(CLASS_NAMES, probs.tolist()))


def main():
    parser = argparse.ArgumentParser(description="Predict the defect class of a single image.")
    parser.add_argument("--image", required=True, help="Path to a surface image.")
    parser.add_argument("--model", choices=["simple_cnn", "efficientnet"], default="efficientnet")
    parser.add_argument("--no-gradcam", action="store_true", help="Skip saving the Grad-CAM overlay.")
    args = parser.parse_args()

    predict_image(args.image, model_name=args.model, save_gradcam=not args.no_gradcam)


if __name__ == "__main__":
    main()
