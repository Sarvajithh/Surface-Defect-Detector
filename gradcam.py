"""
gradcam.py
----------
Minimal Grad-CAM implementation (Selvaraju et al., 2017) using forward and
backward hooks on a single target conv layer. No external Grad-CAM library
is used so the mechanics stay visible and hackable.

Usage:
    cam_engine = GradCAM(model, model.get_target_layer())
    heatmap = cam_engine(input_tensor, class_idx)          # HxW array in [0, 1]
    overlay = overlay_heatmap_on_image(rgb_image, heatmap) # HxWx3 uint8
"""

import cv2
import numpy as np
import torch
import torch.nn.functional as F


class GradCAM:
    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.activations = None
        self.gradients = None

        self._fwd_handle = target_layer.register_forward_hook(self._save_activation)
        self._bwd_handle = target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, inp, out):
        self.activations = out.detach()

    def _save_gradient(self, module, grad_in, grad_out):
        self.gradients = grad_out[0].detach()

    def remove_hooks(self):
        self._fwd_handle.remove()
        self._bwd_handle.remove()

    def __call__(self, input_tensor: torch.Tensor, class_idx: int = None):
        """
        input_tensor: (1, C, H, W), already normalized, on the same device as model.
        class_idx: which class's score to backprop from. If None, uses the
                   model's own top prediction.
        Returns: (heatmap[H,W] in [0,1], predicted_class_idx, class_probs)
        """
        self.model.eval()
        input_tensor = input_tensor.clone().requires_grad_(True)

        logits = self.model(input_tensor)
        probs = F.softmax(logits, dim=1)

        if class_idx is None:
            class_idx = int(logits.argmax(dim=1).item())

        self.model.zero_grad()
        score = logits[0, class_idx]
        score.backward()

        # Global-average-pool the gradients over spatial dims -> per-channel weights.
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)  # (1, C, 1, 1)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)  # (1, 1, h, w)
        cam = F.relu(cam)

        cam = cam.squeeze().cpu().numpy()
        if cam.max() > 0:
            cam = cam / cam.max()

        # Resize to the input's spatial size.
        h, w = input_tensor.shape[2], input_tensor.shape[3]
        cam = cv2.resize(cam, (w, h))

        return cam, class_idx, probs.detach().cpu().numpy()[0]


def overlay_heatmap_on_image(rgb_image: np.ndarray, heatmap: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """
    rgb_image: HxWx3 float array in [0, 1] or uint8 in [0, 255].
    heatmap:   HxW array in [0, 1].
    Returns a uint8 HxWx3 blended image.
    """
    if rgb_image.dtype != np.uint8:
        rgb_image = (rgb_image * 255).astype(np.uint8)

    heatmap_uint8 = np.uint8(255 * heatmap)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)

    overlay = (heatmap_color.astype(np.float32) * alpha +
               rgb_image.astype(np.float32) * (1 - alpha))
    return np.clip(overlay, 0, 255).astype(np.uint8)
