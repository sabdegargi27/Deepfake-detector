"""
Training loop for the audio deepfake detection model.

Two-phase training strategy:
  Phase 1: Frozen Wav2Vec2, train graph attention head + classifier
  Phase 2: Unfreeze top transformer layers, fine-tune with differential LR

Evaluation metric: EER (Equal Error Rate) — standard for audio anti-spoofing.

Usage:
    python -m deepfake_detector.training.train_audio
    python -m deepfake_detector.training.train_audio --config deepfake_detector/configs/audio_training.yaml
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

from deepfake_detector import get_device
from deepfake_detector.data.audio_dataset import create_audio_dataloaders
from deepfake_detector.models.audio_model import build_audio_model

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def compute_eer(scores: np.ndarray, labels: np.ndarray) -> float:
    """
    Compute Equal Error Rate (EER).

    EER is the point where False Acceptance Rate equals False Rejection Rate.
    Lower is better — standard metric for speaker verification / anti-spoofing.
    """
    from sklearn.metrics import roc_curve

    fpr, tpr, thresholds = roc_curve(labels, scores, pos_label=1)
    fnr = 1 - tpr

    eer_idx = np.nanargmin(np.abs(fpr - fnr))
    eer = (fpr[eer_idx] + fnr[eer_idx]) / 2
    return float(eer)


def compute_metrics(scores: np.ndarray, labels: np.ndarray) -> dict:
    """Compute evaluation metrics for audio anti-spoofing."""
    from sklearn.metrics import roc_auc_score, f1_score, accuracy_score

    eer = compute_eer(scores, labels)

    auc = roc_auc_score(labels, scores)

    preds = (scores > 0.5).astype(int)
    f1 = f1_score(labels, preds)
    acc = accuracy_score(labels, preds)

    return {
        "eer": eer,
        "roc_auc": auc,
        "f1": f1,
        "accuracy": acc,
    }


def train_one_epoch(
    model: nn.Module,
    dataloader,
    criterion: nn.Module,
    optimizer,
    device: torch.device,
    scaler=None,
) -> dict:
    """Train for one epoch. Returns loss and accuracy."""
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for waveforms, labels in tqdm(dataloader, desc="  Training", leave=False):
        waveforms = waveforms.to(device)
        labels = labels.float().to(device)

        optimizer.zero_grad()

        if scaler is not None:
            with torch.amp.autocast("cuda"):
                logits = model(waveforms).squeeze(-1)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(waveforms).squeeze(-1)
            loss = criterion(logits, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        total_loss += loss.item() * waveforms.size(0)
        preds = (torch.sigmoid(logits) > 0.5).long()
        correct += (preds == labels.long()).sum().item()
        total += waveforms.size(0)

    return {
        "loss": total_loss / max(total, 1),
        "accuracy": correct / max(total, 1),
    }


@torch.no_grad()
def evaluate(
    model: nn.Module,
    dataloader,
    criterion: nn.Module,
    device: torch.device,
) -> dict:
    """Evaluate model on validation/test set."""
    model.eval()
    total_loss = 0.0
    all_scores = []
    all_labels = []

    for waveforms, labels in tqdm(dataloader, desc="  Evaluating", leave=False):
        waveforms = waveforms.to(device)
        labels_dev = labels.float().to(device)

        logits = model(waveforms).squeeze(-1)
        loss = criterion(logits, labels_dev)

        total_loss += loss.item() * waveforms.size(0)
        scores = torch.sigmoid(logits).cpu().numpy()
        all_scores.extend(scores.tolist())
        all_labels.extend(labels.numpy().tolist())

    all_scores = np.array(all_scores)
    all_labels = np.array(all_labels)

    metrics = compute_metrics(all_scores, all_labels)
    metrics["loss"] = total_loss / max(len(all_labels), 1)

    return metrics


def train_audio_model(config: dict, data_root: str | None = None):
    """
    Full two-phase training for audio deepfake model.

    Phase 1: Frozen Wav2Vec2, train head only
    Phase 2: Unfreeze top layers, fine-tune with differential LR
    """
    device = get_device()
    print(f"Device: {device}")

    audio_cfg = config.get("audio", {})
    training_cfg = config.get("training", {})

    # Data
    print("\nLoading audio data...")
    train_loader, val_loader, test_loader = create_audio_dataloaders(config, data_root)
    print(f"  Train batches: {len(train_loader)}")
    if val_loader:
        print(f"  Val batches:   {len(val_loader)}")

    # Model
    print("\nBuilding model...")
    model = build_audio_model(config)
    model.to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Total parameters: {total_params:,}")
    print(f"  Trainable parameters: {trainable_params:,}")

    # Loss
    criterion = nn.BCEWithLogitsLoss()

    # Paths
    weights_dir = PROJECT_ROOT / config.get("paths", {}).get("weights_dir", "weights")
    logs_dir = PROJECT_ROOT / config.get("paths", {}).get("logs_dir", "logs")
    weights_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    best_eer = float("inf")
    history = {"phase1": [], "phase2": []}

    use_amp = training_cfg.get("use_mixed_precision", True) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    # ─── Phase 1: Frozen backbone ────────────────────────────────────────────
    phase1_epochs = audio_cfg.get("phase1_epochs", training_cfg.get("phase1_epochs", 5))
    phase1_lr = audio_cfg.get("phase1_lr", training_cfg.get("phase1_lr", 1e-3))

    print(f"\n{'='*60}")
    print(f"Phase 1: Frozen backbone — {phase1_epochs} epochs, LR={phase1_lr}")
    print(f"{'='*60}")

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = AdamW(trainable, lr=phase1_lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=phase1_epochs)

    for epoch in range(1, phase1_epochs + 1):
        print(f"\n  Epoch {epoch}/{phase1_epochs}")
        train_metrics = train_one_epoch(model, train_loader, criterion, optimizer, device, scaler)
        scheduler.step()

        print(f"    Train loss: {train_metrics['loss']:.4f}, acc: {train_metrics['accuracy']:.4f}")

        if val_loader:
            val_metrics = evaluate(model, val_loader, criterion, device)
            print(f"    Val loss: {val_metrics['loss']:.4f}, EER: {val_metrics['eer']:.4f}, "
                  f"AUC: {val_metrics['roc_auc']:.4f}")

            if val_metrics["eer"] < best_eer:
                best_eer = val_metrics["eer"]
                torch.save(model.state_dict(), weights_dir / "best_audio_model.pth")
                print(f"    *** New best EER: {best_eer:.4f} — saved ***")

            history["phase1"].append({
                "epoch": epoch,
                "train_loss": train_metrics["loss"],
                "train_acc": train_metrics["accuracy"],
                **{f"val_{k}": v for k, v in val_metrics.items()},
            })

    # ─── Phase 2: Fine-tune top layers ───────────────────────────────────────
    phase2_epochs = audio_cfg.get("phase2_epochs", training_cfg.get("phase2_epochs", 15))
    phase2_backbone_lr = audio_cfg.get("phase2_backbone_lr", training_cfg.get("phase2_backbone_lr", 1e-5))
    phase2_head_lr = audio_cfg.get("phase2_head_lr", training_cfg.get("phase2_head_lr", 1e-4))
    patience = audio_cfg.get("early_stopping_patience", training_cfg.get("early_stopping_patience", 5))

    print(f"\n{'='*60}")
    print(f"Phase 2: Fine-tune — {phase2_epochs} epochs")
    print(f"  Backbone LR: {phase2_backbone_lr}, Head LR: {phase2_head_lr}")
    print(f"{'='*60}")

    if hasattr(model, "unfreeze_top_layers"):
        num_unfreeze = audio_cfg.get("num_layers_to_use", 4)
        model.unfreeze_top_layers(num_unfreeze)
        print(f"  Unfroze top {num_unfreeze} Wav2Vec2 layers")

    backbone_params = []
    head_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "wav2vec" in name:
            backbone_params.append(param)
        else:
            head_params.append(param)

    optimizer = AdamW([
        {"params": backbone_params, "lr": phase2_backbone_lr},
        {"params": head_params, "lr": phase2_head_lr},
    ], weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=phase2_epochs)

    epochs_without_improvement = 0

    for epoch in range(1, phase2_epochs + 1):
        print(f"\n  Epoch {epoch}/{phase2_epochs}")
        train_metrics = train_one_epoch(model, train_loader, criterion, optimizer, device, scaler)
        scheduler.step()

        print(f"    Train loss: {train_metrics['loss']:.4f}, acc: {train_metrics['accuracy']:.4f}")

        if val_loader:
            val_metrics = evaluate(model, val_loader, criterion, device)
            print(f"    Val loss: {val_metrics['loss']:.4f}, EER: {val_metrics['eer']:.4f}, "
                  f"AUC: {val_metrics['roc_auc']:.4f}")

            if val_metrics["eer"] < best_eer:
                best_eer = val_metrics["eer"]
                torch.save(model.state_dict(), weights_dir / "best_audio_model.pth")
                print(f"    *** New best EER: {best_eer:.4f} — saved ***")
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= patience:
                    print(f"\n  Early stopping: no improvement for {patience} epochs")
                    break

            history["phase2"].append({
                "epoch": epoch,
                "train_loss": train_metrics["loss"],
                "train_acc": train_metrics["accuracy"],
                **{f"val_{k}": v for k, v in val_metrics.items()},
            })

    # ─── Final evaluation ─────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("Final Evaluation")
    print(f"{'='*60}")

    best_weights = weights_dir / "best_audio_model.pth"
    if best_weights.exists():
        model.load_state_dict(torch.load(best_weights, map_location=device, weights_only=True))

    if test_loader:
        test_metrics = evaluate(model, test_loader, criterion, device)
        print(f"\n  Test Results:")
        print(f"    EER:      {test_metrics['eer']:.4f}")
        print(f"    ROC-AUC:  {test_metrics['roc_auc']:.4f}")
        print(f"    F1:       {test_metrics['f1']:.4f}")
        print(f"    Accuracy: {test_metrics['accuracy']:.4f}")
        history["test"] = test_metrics
    elif val_loader:
        val_metrics = evaluate(model, val_loader, criterion, device)
        print(f"\n  Best Validation Results:")
        print(f"    EER:      {val_metrics['eer']:.4f}")
        print(f"    ROC-AUC:  {val_metrics['roc_auc']:.4f}")

    history_path = logs_dir / "audio_training_history.json"
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)
    print(f"\n  Training history saved to {history_path}")
    print(f"  Best model saved to {best_weights}")


def load_config(config_path: str | None = None) -> dict:
    """Load training config from YAML file."""
    import yaml

    if config_path is None:
        config_path = PROJECT_ROOT / "deepfake_detector" / "configs" / "audio_training.yaml"
        if not config_path.exists():
            config_path = PROJECT_ROOT / "deepfake_detector" / "configs" / "default.yaml"

    with open(config_path) as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(description="Train audio deepfake detection model")
    parser.add_argument("--config", type=str, default=None, help="Path to config YAML")
    parser.add_argument("--data-root", type=str, default=None, help="Path to audio data directory")
    args = parser.parse_args()

    config = load_config(args.config)
    train_audio_model(config, data_root=args.data_root)


if __name__ == "__main__":
    main()
