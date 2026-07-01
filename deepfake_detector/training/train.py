"""
Two-phase training pipeline for deepfake image classifier.

Phase 1: Frozen backbone — train only the classifier head (3-5 epochs)
Phase 2: Full fine-tuning — differential LR for backbone and head (15-25 epochs)

Usage:
    python -m deepfake_detector.training.train
    python -m deepfake_detector.training.train --config deepfake_detector/configs/default.yaml
"""

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from tqdm import tqdm

import yaml

from deepfake_detector import get_device
from deepfake_detector.data.dataset import create_dataloaders, load_config
from deepfake_detector.models.image_model import build_model

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


class EarlyStopping:
    """Stop training when validation metric stops improving."""

    def __init__(self, patience: int = 5, mode: str = "max"):
        self.patience = patience
        self.mode = mode
        self.best_score = None
        self.counter = 0
        self.should_stop = False

    def step(self, score: float) -> bool:
        if self.best_score is None:
            self.best_score = score
            return False

        improved = (
            score > self.best_score if self.mode == "max" else score < self.best_score
        )

        if improved:
            self.best_score = score
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True

        return self.should_stop


def train_one_epoch(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: torch.amp.GradScaler = None,
    clip_max_norm: float = 1.0,
) -> dict:
    """Train for one epoch. Returns dict with loss and metrics."""
    model.train()
    running_loss = 0.0
    all_labels = []
    all_scores = []

    for images, labels in tqdm(loader, desc="  Train", leave=False):
        images = images.to(device)
        labels = labels.to(device).unsqueeze(1)

        optimizer.zero_grad()

        if scaler is not None:
            with torch.amp.autocast(device_type=device.type):
                logits = model(images)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), clip_max_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), clip_max_norm)
            optimizer.step()

        running_loss += loss.item() * images.size(0)
        scores = torch.sigmoid(logits).detach().cpu().numpy().flatten()
        all_scores.extend(scores)
        all_labels.extend(labels.cpu().numpy().flatten())

    n = len(all_labels)
    avg_loss = running_loss / n if n > 0 else 0.0
    preds = [1 if s > 0.5 else 0 for s in all_scores]

    metrics = {"loss": avg_loss}
    if len(set(all_labels)) > 1:
        metrics["roc_auc"] = roc_auc_score(all_labels, all_scores)
        metrics["f1"] = f1_score(all_labels, preds)
        metrics["precision"] = precision_score(all_labels, preds, zero_division=0)
        metrics["recall"] = recall_score(all_labels, preds, zero_division=0)

    return metrics


@torch.no_grad()
def validate(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    device: torch.device,
) -> dict:
    """Validate model. Returns dict with loss and metrics."""
    model.eval()
    running_loss = 0.0
    all_labels = []
    all_scores = []

    for images, labels in tqdm(loader, desc="  Val  ", leave=False):
        images = images.to(device)
        labels = labels.to(device).unsqueeze(1)

        logits = model(images)
        loss = criterion(logits, labels)

        running_loss += loss.item() * images.size(0)
        scores = torch.sigmoid(logits).cpu().numpy().flatten()
        all_scores.extend(scores)
        all_labels.extend(labels.cpu().numpy().flatten())

    n = len(all_labels)
    avg_loss = running_loss / n if n > 0 else 0.0
    preds = [1 if s > 0.5 else 0 for s in all_scores]

    metrics = {"loss": avg_loss}
    if len(set(all_labels)) > 1:
        metrics["roc_auc"] = roc_auc_score(all_labels, all_scores)
        metrics["f1"] = f1_score(all_labels, preds)
        metrics["precision"] = precision_score(all_labels, preds, zero_division=0)
        metrics["recall"] = recall_score(all_labels, preds, zero_division=0)

    return metrics


def _estimate_training_time(n_train: int, batch_size: int, total_epochs: int, device: torch.device) -> str:
    """Rough training time estimate based on dataset size and device."""
    batches_per_epoch = max(1, n_train // batch_size)

    # Approximate seconds per batch by device type
    if device.type == "cuda":
        secs_per_batch = 0.15
    elif device.type == "mps":
        secs_per_batch = 0.5
    else:
        secs_per_batch = 2.0

    total_secs = batches_per_epoch * total_epochs * secs_per_batch
    # Account for validation overhead (~20%)
    total_secs *= 1.2

    if total_secs < 60:
        return f"~{total_secs:.0f} seconds"
    elif total_secs < 3600:
        return f"~{total_secs / 60:.0f} minutes"
    else:
        return f"~{total_secs / 3600:.1f} hours"


def _check_dataset_size(train_dataset, val_dataset):
    """Warn if dataset is too small for meaningful training."""
    n_train = len(train_dataset)
    n_val = len(val_dataset)
    n_real = train_dataset.num_real
    n_fake = train_dataset.num_fake

    if n_train == 0:
        return False

    if n_real < 500 or n_fake < 500:
        print(f"\n  WARNING: Small dataset detected ({n_real} real, {n_fake} fake in training set).")
        print("  For accurate results, aim for at least 500 images per class.")
        print("  Consider using FaceForensics++ or DFDC for more data:")
        print("    python scripts/download_dataset.py --dataset ff++ --ff-script /path/to/script.py")

    if n_val == 0:
        print("\n  WARNING: No validation data. Metrics will be unreliable.")
        print("  Make sure preprocessing split created val/ data.")

    ratio = n_fake / n_real if n_real > 0 else 0
    if ratio < 0.3 or ratio > 3.0:
        print(f"\n  WARNING: Class imbalance detected (real={n_real}, fake={n_fake}, ratio={ratio:.2f}).")
        print("  The weighted sampler and pos_weight will help, but consider balancing the dataset.")

    return True


def train(config: dict):
    """Full two-phase training loop."""
    train_cfg = config["training"]
    device = get_device()
    print(f"Device: {device}")

    # Paths
    weights_dir = PROJECT_ROOT / config["paths"]["weights_dir"]
    logs_dir = PROJECT_ROOT / config["paths"]["logs_dir"]
    weights_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    # Data
    loaders = create_dataloaders(config=config)
    train_loader = loaders["train"]
    val_loader = loaders["val"]

    if len(train_loader.dataset) == 0:
        print("No training data found. Run preprocessing first:")
        print("  python -m deepfake_detector.data.preprocessing")
        return

    _check_dataset_size(train_loader.dataset, val_loader.dataset)

    total_epochs = train_cfg["phase1_epochs"] + train_cfg["phase2_epochs"]
    est = _estimate_training_time(
        len(train_loader.dataset), train_cfg["batch_size"], total_epochs, device,
    )
    print(f"Estimated training time: {est}")

    # Model
    model = build_model(config)
    model.to(device)

    # Loss — compute pos_weight from dataset if not specified
    pos_weight_val = train_cfg.get("pos_weight")
    if pos_weight_val is None:
        pos_weight_val = train_loader.dataset.pos_weight
    pos_weight = torch.tensor([pos_weight_val], device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    print(f"Positive class weight: {pos_weight_val:.3f}")

    # Mixed precision (CUDA only — MPS and CPU don't benefit from GradScaler)
    use_amp = train_cfg["use_mixed_precision"] and device.type == "cuda"
    scaler = torch.amp.GradScaler() if use_amp else None

    history = []
    best_metric = -float("inf")
    best_epoch = -1

    # ── Phase 1: Frozen backbone ──
    print("\n" + "=" * 60)
    print("Phase 1: Frozen backbone — training classifier head only")
    print("=" * 60)

    model.freeze_backbone()
    optimizer = torch.optim.AdamW(
        model.classifier.parameters(),
        lr=train_cfg["phase1_lr"],
        weight_decay=train_cfg["weight_decay"],
    )

    for epoch in range(1, train_cfg["phase1_epochs"] + 1):
        print(f"\nEpoch {epoch}/{train_cfg['phase1_epochs']}")
        train_metrics = train_one_epoch(
            model, train_loader, criterion, optimizer, device,
            scaler=scaler, clip_max_norm=train_cfg["gradient_clip_max_norm"],
        )
        val_metrics = validate(model, val_loader, criterion, device)

        log_entry = {"phase": 1, "epoch": epoch, "train": train_metrics, "val": val_metrics}
        history.append(log_entry)
        _print_metrics(epoch, train_metrics, val_metrics)

        val_score = val_metrics.get("roc_auc", -val_metrics["loss"])
        if val_score > best_metric:
            best_metric = val_score
            best_epoch = epoch
            torch.save(model.state_dict(), weights_dir / "best_model.pth")

    # ── Phase 2: Full fine-tuning ──
    print("\n" + "=" * 60)
    print("Phase 2: Full fine-tuning with differential learning rates")
    print("=" * 60)

    model.unfreeze_backbone()
    param_groups = model.get_optimizer_param_groups(
        backbone_lr=train_cfg["phase2_backbone_lr"],
        head_lr=train_cfg["phase2_head_lr"],
        weight_decay=train_cfg["weight_decay"],
    )
    optimizer = torch.optim.AdamW(param_groups, weight_decay=train_cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=train_cfg["phase2_epochs"], eta_min=1e-7
    )
    early_stopping = EarlyStopping(patience=train_cfg["early_stopping_patience"], mode="max")

    for epoch in range(1, train_cfg["phase2_epochs"] + 1):
        print(f"\nEpoch {epoch}/{train_cfg['phase2_epochs']}")
        train_metrics = train_one_epoch(
            model, train_loader, criterion, optimizer, device,
            scaler=scaler, clip_max_norm=train_cfg["gradient_clip_max_norm"],
        )
        val_metrics = validate(model, val_loader, criterion, device)
        scheduler.step()

        log_entry = {"phase": 2, "epoch": epoch, "train": train_metrics, "val": val_metrics}
        history.append(log_entry)
        _print_metrics(epoch, train_metrics, val_metrics)

        val_score = val_metrics.get("roc_auc", -val_metrics["loss"])
        if val_score > best_metric:
            best_metric = val_score
            best_epoch = epoch
            torch.save(model.state_dict(), weights_dir / "best_model.pth")
            print("  ★ New best model saved")

        if early_stopping.step(val_score):
            print(f"\nEarly stopping at epoch {epoch} (no improvement for {early_stopping.patience} epochs)")
            break

    # Save training history
    with open(logs_dir / "training_history.json", "w") as f:
        json.dump(history, f, indent=2)

    print("\n" + "=" * 60)
    print(f"Training complete. Best val metric: {best_metric:.4f} at epoch {best_epoch}")
    print(f"Best model saved to: {weights_dir / 'best_model.pth'}")
    print(f"Training history saved to: {logs_dir / 'training_history.json'}")


def _print_metrics(epoch: int, train_m: dict, val_m: dict):
    """Print metrics for an epoch."""
    parts = [f"  Train loss: {train_m['loss']:.4f}"]
    if "roc_auc" in train_m:
        parts.append(f"AUC: {train_m['roc_auc']:.4f}")
        parts.append(f"F1: {train_m['f1']:.4f}")
    print(" | ".join(parts))

    parts = [f"  Val   loss: {val_m['loss']:.4f}"]
    if "roc_auc" in val_m:
        parts.append(f"AUC: {val_m['roc_auc']:.4f}")
        parts.append(f"F1: {val_m['f1']:.4f}")
        parts.append(f"P: {val_m['precision']:.4f}")
        parts.append(f"R: {val_m['recall']:.4f}")
    print(" | ".join(parts))


def main():
    parser = argparse.ArgumentParser(description="Train deepfake image classifier")
    parser.add_argument("--config", type=str, default=None, help="Path to config YAML")
    args = parser.parse_args()

    config_path = args.config
    if config_path is None:
        device = get_device()
        if device.type == "mps":
            mps_config = PROJECT_ROOT / "deepfake_detector" / "configs" / "mps_training.yaml"
            if mps_config.exists():
                config_path = str(mps_config)
                print(f"Apple Silicon detected — using MPS config: {mps_config.name}")

    config = load_config(config_path)
    train(config)


if __name__ == "__main__":
    main()
