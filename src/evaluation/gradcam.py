"""Grad-CAM overlay generator and misclassification grid visualizer."""

from __future__ import annotations

from pathlib import Path
from typing import List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import EMOTION_CLASSES


class GradCAM:
    """Minimal Grad-CAM implementation using forward and backward hooks."""

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self.target_layer = target_layer
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None
        self._handles = [
            target_layer.register_forward_hook(self._save_activation),
            target_layer.register_full_backward_hook(self._save_gradient),
        ]

    def _save_activation(self, module, inputs, output) -> None:
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output) -> None:
        self.gradients = grad_output[0].detach()

    def close(self) -> None:
        """Remove registered hooks to avoid memory leaks."""
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def generate(
        self,
        input_tensor: torch.Tensor,
        target_class: int | None = None,
    ) -> Tuple[np.ndarray, int]:
        """Compute normalized Grad-CAM heatmap in [0, 1] for a single sample."""
        self.model.eval()
        self.model.zero_grad()

        if input_tensor.ndim == 3:
            input_tensor = input_tensor.unsqueeze(0)

        logits = self.model(input_tensor)
        if target_class is None:
            target_class = int(logits.argmax(dim=1).item())

        score = logits[0, target_class]
        score.backward()

        if self.activations is None or self.gradients is None:
            raise RuntimeError("Grad-CAM hooks did not capture activations or gradients.")

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(
            cam,
            size=input_tensor.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        cam_np = cam.squeeze().cpu().numpy()
        cam_min, cam_max = float(cam_np.min()), float(cam_np.max())
        if cam_max - cam_min > 1e-8:
            cam_np = (cam_np - cam_min) / (cam_max - cam_min)
        else:
            cam_np = np.zeros_like(cam_np)
        return cam_np, target_class


def overlay_heatmap(
    image: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.45,
    colormap: str = "jet",
) -> np.ndarray:
    """Blend a [0, 1] heatmap onto a grayscale or RGB image array."""
    img = image.astype(np.float32)
    if img.max() > 1.0:
        img = img / 255.0
    if img.ndim == 2:
        img = np.stack([img] * 3, axis=-1)

    cmap = plt.get_cmap(colormap)
    colored_cam = cmap(heatmap)[..., :3].astype(np.float32)
    blended = (1.0 - alpha) * img + alpha * colored_cam
    return np.clip(blended, 0.0, 1.0)


def save_gradcam_grid(
    images: Sequence[np.ndarray],
    heatmaps: Sequence[np.ndarray],
    titles: Sequence[str],
    output_path: str | Path,
    cols: int = 4,
) -> Path:
    """Save a grid of Grad-CAM overlay images to disk."""
    n = len(images)
    if n == 0:
        raise ValueError("No images provided for Grad-CAM grid.")
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.0, rows * 3.0))
    axes_arr = np.atleast_1d(axes).reshape(-1)

    for idx, ax in enumerate(axes_arr):
        ax.axis("off")
        if idx < n:
            overlay = overlay_heatmap(images[idx], heatmaps[idx])
            ax.imshow(overlay)
            ax.set_title(titles[idx], fontsize=9)

    fig.tight_layout()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def save_misclassification_grid(
    images: Sequence[np.ndarray],
    y_true: Sequence[int],
    y_pred: Sequence[int],
    confidences: Sequence[float],
    output_path: str | Path,
    class_names: Sequence[str] = EMOTION_CLASSES,
    max_items: int = 16,
    cols: int = 4,
) -> Path:
    """Save a grid showing misclassified samples with true/predicted labels."""
    wrong_indices: List[int] = [
        i for i, (t, p) in enumerate(zip(y_true, y_pred)) if t != p
    ][:max_items]
    if not wrong_indices:
        raise ValueError("No misclassifications found to plot.")

    n = len(wrong_indices)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.0, rows * 3.2))
    axes_arr = np.atleast_1d(axes).reshape(-1)

    for plot_idx, ax in enumerate(axes_arr):
        ax.axis("off")
        if plot_idx < n:
            sample_idx = wrong_indices[plot_idx]
            img = images[sample_idx]
            if img.ndim == 2:
                ax.imshow(img, cmap="gray")
            else:
                ax.imshow(img)
            t_label = class_names[y_true[sample_idx]]
            p_label = class_names[y_pred[sample_idx]]
            conf = confidences[sample_idx]
            ax.set_title(f"T:{t_label}\nP:{p_label} ({conf:.2f})", fontsize=9)

    fig.tight_layout()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out
