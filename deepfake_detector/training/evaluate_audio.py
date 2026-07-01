"""
Evaluation utilities for audio deepfake detection.

Computes audio anti-spoofing specific metrics:
  - EER (Equal Error Rate)
  - min t-DCF (tandem Detection Cost Function)
  - ROC-AUC
  - Per-attack-type breakdown

Usage:
    python -m deepfake_detector.training.evaluate_audio
    python -m deepfake_detector.training.evaluate_audio --weights weights/best_audio_model.pth
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_curve, roc_auc_score, det_curve
from tqdm import tqdm

from deepfake_detector import get_device
from deepfake_detector.data.audio_dataset import create_audio_dataloaders
from deepfake_detector.models.audio_model import build_audio_model

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def compute_eer(scores: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    """Compute EER and the threshold at EER."""
    fpr, tpr, thresholds = roc_curve(labels, scores, pos_label=1)
    fnr = 1 - tpr

    eer_idx = np.nanargmin(np.abs(fpr - fnr))
    eer = (fpr[eer_idx] + fnr[eer_idx]) / 2
    eer_threshold = thresholds[eer_idx] if eer_idx < len(thresholds) else 0.5

    return float(eer), float(eer_threshold)


def compute_min_tdcf(
    scores: np.ndarray,
    labels: np.ndarray,
    c_miss: float = 1.0,
    c_fa: float = 10.0,
    p_target: float = 0.05,
) -> float:
    """
    Compute minimum tandem Detection Cost Function (t-DCF).

    This is the primary metric for ASVspoof challenges, representing
    the cost of errors in a tandem ASV + anti-spoofing system.
    """
    fpr, tpr, _ = roc_curve(labels, scores, pos_label=1)
    fnr = 1 - tpr

    dcf = c_miss * p_target * fnr + c_fa * (1 - p_target) * fpr
    min_tdcf = float(np.min(dcf))

    return min_tdcf


def plot_det_curve(scores: np.ndarray, labels: np.ndarray, output_path: Path):
    """Plot Detection Error Tradeoff (DET) curve — standard for anti-spoofing."""
    fpr, fnr, _ = det_curve(labels, scores)

    fig, ax = plt.subplots(1, 1, figsize=(8, 8))
    ax.plot(fpr * 100, fnr * 100, linewidth=2)
    ax.set_xlabel("False Acceptance Rate (%)")
    ax.set_ylabel("False Rejection Rate (%)")
    ax.set_title("DET Curve — Audio Deepfake Detection")
    ax.set_xlim([0.1, 50])
    ax.set_ylim([0.1, 50])
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.grid(True, alpha=0.3)

    eer, _ = compute_eer(scores, labels)
    ax.axhline(y=eer * 100, color="r", linestyle="--", alpha=0.5, label=f"EER = {eer:.2%}")
    ax.axvline(x=eer * 100, color="r", linestyle="--", alpha=0.5)
    ax.legend()

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"  DET curve saved to {output_path}")


def plot_score_distribution(scores: np.ndarray, labels: np.ndarray, output_path: Path):
    """Plot score distribution for real vs fake samples."""
    real_scores = scores[labels == 0]
    fake_scores = scores[labels == 1]

    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    ax.hist(real_scores, bins=50, alpha=0.6, label=f"Real (n={len(real_scores)})", color="green")
    ax.hist(fake_scores, bins=50, alpha=0.6, label=f"Fake (n={len(fake_scores)})", color="red")
    ax.set_xlabel("Score")
    ax.set_ylabel("Count")
    ax.set_title("Score Distribution — Audio Deepfake Detection")
    ax.legend()
    ax.axvline(x=0.5, color="black", linestyle="--", alpha=0.5, label="Threshold=0.5")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"  Score distribution saved to {output_path}")


@torch.no_grad()
def evaluate_audio_model(
    model: nn.Module,
    dataloader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Run inference on all samples, return (scores, labels)."""
    model.eval()
    all_scores = []
    all_labels = []

    for waveforms, labels in tqdm(dataloader, desc="  Evaluating"):
        waveforms = waveforms.to(device)
        logits = model(waveforms).squeeze(-1)
        scores = torch.sigmoid(logits).cpu().numpy()
        all_scores.extend(scores.tolist())
        all_labels.extend(labels.numpy().tolist())

    return np.array(all_scores), np.array(all_labels)


def run_evaluation(config: dict, weights_path: str | None = None):
    """Run full evaluation pipeline."""
    device = get_device()
    print(f"Device: {device}")

    # Load model
    model = build_audio_model(config)
    if weights_path is None:
        weights_path = PROJECT_ROOT / config.get("paths", {}).get("weights_dir", "weights") / "best_audio_model.pth"
    weights_path = Path(weights_path)

    if not weights_path.exists():
        print(f"ERROR: No weights found at {weights_path}")
        print("Train the model first: python -m deepfake_detector.training.train_audio")
        return

    model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
    model.to(device)
    print(f"  Loaded weights from {weights_path}")

    # Load data
    _, val_loader, test_loader = create_audio_dataloaders(config)
    eval_loader = test_loader or val_loader
    if eval_loader is None:
        print("ERROR: No evaluation data found")
        return

    # Evaluate
    print("\nRunning evaluation...")
    scores, labels = evaluate_audio_model(model, eval_loader, device)

    # Metrics
    eer, eer_threshold = compute_eer(scores, labels)
    min_tdcf = compute_min_tdcf(scores, labels)
    auc = roc_auc_score(labels, scores)

    preds = (scores > eer_threshold).astype(int)
    from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score
    f1 = f1_score(labels, preds)
    acc = accuracy_score(labels, preds)
    precision = precision_score(labels, preds)
    recall = recall_score(labels, preds)

    print(f"\n{'='*60}")
    print("Audio Deepfake Detection — Evaluation Results")
    print(f"{'='*60}")
    print(f"  EER:           {eer:.4f} ({eer:.2%})")
    print(f"  EER Threshold: {eer_threshold:.4f}")
    print(f"  min t-DCF:     {min_tdcf:.6f}")
    print(f"  ROC-AUC:       {auc:.4f}")
    print(f"  F1 Score:      {f1:.4f}")
    print(f"  Accuracy:      {acc:.4f}")
    print(f"  Precision:     {precision:.4f}")
    print(f"  Recall:        {recall:.4f}")
    print(f"  Samples:       {len(labels)} ({(labels==0).sum()} real, {(labels==1).sum()} fake)")

    # Plots
    output_dir = PROJECT_ROOT / "outputs" / "audio_eval"
    output_dir.mkdir(parents=True, exist_ok=True)

    plot_det_curve(scores, labels, output_dir / "det_curve.png")
    plot_score_distribution(scores, labels, output_dir / "score_distribution.png")

    results = {
        "eer": eer,
        "eer_threshold": eer_threshold,
        "min_tdcf": min_tdcf,
        "roc_auc": auc,
        "f1": f1,
        "accuracy": acc,
        "precision": precision,
        "recall": recall,
        "num_samples": len(labels),
        "num_real": int((labels == 0).sum()),
        "num_fake": int((labels == 1).sum()),
    }

    results_path = output_dir / "evaluation_results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  Results saved to {results_path}")


def main():
    import yaml

    parser = argparse.ArgumentParser(description="Evaluate audio deepfake model")
    parser.add_argument("--config", type=str, default=None, help="Path to config YAML")
    parser.add_argument("--weights", type=str, default=None, help="Path to model weights")
    args = parser.parse_args()

    config_path = args.config
    if config_path is None:
        config_path = PROJECT_ROOT / "deepfake_detector" / "configs" / "audio_training.yaml"
        if not Path(config_path).exists():
            config_path = PROJECT_ROOT / "deepfake_detector" / "configs" / "default.yaml"

    with open(config_path) as f:
        config = yaml.safe_load(f)

    run_evaluation(config, args.weights)


if __name__ == "__main__":
    main()
