"""
Grad-CAM explainability for deepfake detection models.

Generates heatmap overlays showing which regions of the face
the model attends to when making predictions.
"""

import base64
import io
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image


def get_target_layer(model):
    """Get the last convolutional layer for Grad-CAM based on backbone type."""
    if model.backbone_name == "efficientnet_b4":
        return model.backbone.features[-1]
    elif model.backbone_name == "resnet50":
        return model.backbone.layer4[-1]
    else:
        raise ValueError(f"Unknown backbone: {model.backbone_name}")


class DeepfakeGradCAM:
    """Generates Grad-CAM heatmaps for deepfake detection predictions."""

    def __init__(self, model, device: torch.device = None):
        self.model = model
        self.device = device or torch.device("cpu")
        target_layer = get_target_layer(model)
        self.cam = GradCAM(model=model, target_layers=[target_layer])

    def generate_heatmap(
        self, input_tensor: torch.Tensor, original_image: np.ndarray
    ) -> np.ndarray:
        """
        Generate a Grad-CAM heatmap overlay.

        Args:
            input_tensor: Preprocessed image tensor (1, C, H, W)
            original_image: Original RGB image as numpy array (H, W, 3), values 0-255

        Returns:
            Heatmap overlay as RGB numpy array (H, W, 3), values 0-255
        """
        if input_tensor.dim() == 3:
            input_tensor = input_tensor.unsqueeze(0)
        input_tensor = input_tensor.to(self.device)

        grayscale_cam = self.cam(input_tensor=input_tensor)
        grayscale_cam = grayscale_cam[0]

        img_float = original_image.astype(np.float32) / 255.0
        if img_float.shape[:2] != grayscale_cam.shape:
            img_float = cv2.resize(
                img_float, (grayscale_cam.shape[1], grayscale_cam.shape[0])
            )

        visualization = show_cam_on_image(img_float, grayscale_cam, use_rgb=True)
        return visualization

    def heatmap_to_base64(self, heatmap: np.ndarray) -> str:
        """Convert a heatmap numpy array to a base64-encoded PNG string."""
        img = Image.fromarray(heatmap)
        buffer = io.BytesIO()
        img.save(buffer, format="PNG")
        return base64.b64encode(buffer.getvalue()).decode("utf-8")

    def generate_and_encode(
        self, input_tensor: torch.Tensor, original_image: np.ndarray
    ) -> tuple[np.ndarray, str]:
        """Generate heatmap and return both the array and base64 string."""
        heatmap = self.generate_heatmap(input_tensor, original_image)
        encoded = self.heatmap_to_base64(heatmap)
        return heatmap, encoded


def save_gradcam_grid(
    images: list[np.ndarray],
    heatmaps: list[np.ndarray],
    labels: list[int],
    predictions: list[float],
    output_path: str,
    cols: int = 4,
):
    """
    Save a grid of original images alongside their Grad-CAM heatmaps.
    Useful for batch evaluation and debugging.
    """
    n = len(images)
    rows = (n + cols - 1) // cols
    cell_h, cell_w = 224, 224
    pad = 4

    grid_h = rows * (cell_h * 2 + pad * 3 + 20) + pad
    grid_w = cols * (cell_w + pad) + pad
    grid = np.ones((grid_h, grid_w, 3), dtype=np.uint8) * 240

    for i in range(n):
        row = i // cols
        col = i % cols

        x = col * (cell_w + pad) + pad
        y = row * (cell_h * 2 + pad * 3 + 20) + pad

        img = cv2.resize(images[i], (cell_w, cell_h))
        heatmap = cv2.resize(heatmaps[i], (cell_w, cell_h))

        grid[y : y + cell_h, x : x + cell_w] = img
        grid[y + cell_h + pad : y + 2 * cell_h + pad, x : x + cell_w] = heatmap

    grid_bgr = cv2.cvtColor(grid, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(output_path), grid_bgr)
