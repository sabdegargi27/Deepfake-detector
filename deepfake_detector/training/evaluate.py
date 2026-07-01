"""
Model evaluation pipeline with comprehensive metrics and Grad-CAM visualization.

Produces:
  - ROC-AUC, F1, Precision, Recall
  - Confusion matrix plot
  - ROC curve plot
  - Grad-CAM visualizations for sample predictions

Usage:
    python -m deepfake_detector.training.evaluate
    python -m deepfake_detector.training.evaluate --config deepfake_detector/configs/default.yaml
"""

import argparse
import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from tqdm import tqdm

from deepfake_detector.data.dataset import (
    DeepfakeDataset,
    create_dataloaders,
    get_val_transforms,
    load_config,
)
from deepfake_detector.models.gradcam import DeepfakeGradCAM, save_gradcam_grid
from deepfake_detector.models.image_model import build_model

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


@torch.no_grad()
def collect_predictions(
    model: nn.Module, loader, device: torch.device
) -> tuple[list, list]:
    """Run model on all data and collect labels + predicted scores."""
    model.eval()
    all_labels = []
    all_scores = []

    for images, labels in tqdm(loader, desc="Evaluating"):
        images = images.to(device)
        logits = model(images)
        scores = torch.sigmoid(logits).cpu().numpy().flatten()
        all_scores.extend(scores)
        all_labels.extend(labels.numpy().flatten())

    return all_labels, all_scores


def compute_metrics(labels: list, scores: list, threshold: float = 0.5) -> dict:
    """Compute all evaluation metrics."""
    preds = [1 if s > threshold else 0 for s in scores]
    metrics = {
        "roc_auc": roc_auc_score(labels, scores),
        "f1": f1_score(labels, preds),
        "precision": precision_score(labels, preds, zero_division=0),
        "recall": recall_score(labels, preds, zero_division=0),
        "accuracy": sum(p == l for p, l in zip(preds, labels)) / len(labels),
        "threshold": threshold,
        "total_samples": len(labels),
        "num_real": sum(1 for l in labels if l == 0),
        "num_fake": sum(1 for l in labels if l == 1),
    }
    return metrics


def plot_confusion_matrix(labels: list, scores: list, output_path: Path, threshold: float = 0.5):
    """Plot and save confusion matrix."""
    preds = [1 if s > threshold else 0 for s in scores]
    cm = confusion_matrix(labels, preds)

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["Real", "Fake"],
        yticklabels=["Real", "Fake"],
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"Confusion matrix saved to {output_path}")


def plot_roc_curve(labels: list, scores: list, output_path: Path):
    """Plot and save ROC curve."""
    fpr, tpr, thresholds = roc_curve(labels, scores)
    auc = roc_auc_score(labels, scores)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, color="blue", lw=2, label=f"ROC (AUC = {auc:.3f})")
    ax.plot([0, 1], [0, 1], color="gray", lw=1, linestyle="--")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"ROC curve saved to {output_path}")


def generate_gradcam_samples(
    model: nn.Module,
    dataset: DeepfakeDataset,
    device: torch.device,
    output_dir: Path,
    num_samples: int = 20,
):
    """Generate Grad-CAM visualizations for a sample of predictions."""
    output_dir.mkdir(parents=True, exist_ok=True)
    gradcam = DeepfakeGradCAM(model, device)

    indices = np.random.choice(len(dataset), min(num_samples, len(dataset)), replace=False)

    images_list = []
    heatmaps_list = []
    labels_list = []
    preds_list = []

    for idx in tqdm(indices, desc="Generating Grad-CAM"):
        img_tensor, label = dataset[idx]

        # Load original image (no normalization) for overlay
        img_path = dataset.image_paths[idx]
        original = cv2.imread(str(img_path))
        original = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)
        original = cv2.resize(original, (224, 224))

        # Get prediction
        with torch.no_grad():
            logit = model(img_tensor.unsqueeze(0).to(device))
            score = torch.sigmoid(logit).item()

        heatmap = gradcam.generate_heatmap(img_tensor, original)

        images_list.append(original)
        heatmaps_list.append(heatmap)
        labels_list.append(int(label.item()))
        preds_list.append(score)

        # Save individual heatmap
        label_str = "real" if label.item() == 0 else "fake"
        pred_str = f"{'fake' if score > 0.5 else 'real'}_{score:.2f}"
        save_name = f"idx{idx}_{label_str}_pred{pred_str}.jpg"
        heatmap_bgr = cv2.cvtColor(heatmap, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(output_dir / save_name), heatmap_bgr)

    # Save grid
    if len(images_list) > 0:
        save_gradcam_grid(
            images_list, heatmaps_list, labels_list, preds_list,
            output_dir / "gradcam_grid.jpg",
        )
        print(f"Grad-CAM visualizations saved to {output_dir}")


def evaluate(config: dict):
    """Run full evaluation pipeline."""
    from deepfake_detector import get_device
    device = get_device()
    print(f"Device: {device}")

    weights_path = PROJECT_ROOT / config["paths"]["weights_dir"] / "best_model.pth"
    if not weights_path.exists():
        print(f"No model weights found at {weights_path}. Train a model first.")
        return

    # Load model
    model = build_model(config)
    model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
    model.to(device)
    model.eval()
    print("Model loaded.")

    # Load test data
    loaders = create_dataloaders(config=config)
    test_loader = loaders["test"]
    if len(test_loader.dataset) == 0:
        print("No test data found.")
        return

    # Collect predictions
    labels, scores = collect_predictions(model, test_loader, device)

    # Metrics
    metrics = compute_metrics(labels, scores)
    print("\n" + "=" * 50)
    print("Evaluation Results")
    print("=" * 50)
    print(f"  ROC-AUC:   {metrics['roc_auc']:.4f}")
    print(f"  F1:        {metrics['f1']:.4f}")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall:    {metrics['recall']:.4f}")
    print(f"  Accuracy:  {metrics['accuracy']:.4f}")
    print(f"  Samples:   {metrics['total_samples']} ({metrics['num_real']} real, {metrics['num_fake']} fake)")

    # Classification report
    preds = [1 if s > 0.5 else 0 for s in scores]
    print("\nClassification Report:")
    print(classification_report(labels, preds, target_names=["Real", "Fake"]))

    # Save outputs
    output_dir = PROJECT_ROOT / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(output_dir / "eval_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    eval_cfg = config["evaluation"]

    if eval_cfg["save_confusion_matrix"]:
        plot_confusion_matrix(labels, scores, output_dir / "confusion_matrix.png")

    if eval_cfg["save_roc_curve"]:
        plot_roc_curve(labels, scores, output_dir / "roc_curve.png")

    # Grad-CAM
    gradcam_dir = PROJECT_ROOT / config["paths"]["gradcam_output_dir"]
    data_dir = PROJECT_ROOT / "data"
    test_dataset = DeepfakeDataset(
        data_dir / "test",
        transform=get_val_transforms(config["data"]["image_size"]),
    )
    generate_gradcam_samples(
        model, test_dataset, device, gradcam_dir,
        num_samples=eval_cfg["gradcam_samples"],
    )

    print(f"\nAll outputs saved to {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate deepfake detection model")
    parser.add_argument("--config", type=str, default=None, help="Path to config YAML")
    args = parser.parse_args()

    config = load_config(args.config)
    evaluate(config)


if __name__ == "__main__":
    main()
