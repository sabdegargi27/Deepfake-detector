"""
Training loop for the Audio-Visual Synchronization detection model.

Two-stage training:
  Stage 1: Contrastive pretraining — learn aligned AV embeddings
  Stage 2: Binary fine-tuning — classify sync vs. desync

Usage:
    python -m deepfake_detector.training.train_av_sync
    python -m deepfake_detector.training.train_av_sync --config deepfake_detector/configs/av_sync_training.yaml
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as torch_f
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

from deepfake_detector import get_device
from deepfake_detector.data.av_sync_dataset import create_av_sync_dataloaders
from deepfake_detector.models.av_sync_model import build_av_sync_model

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


class InfoNCELoss(nn.Module):
    """
    InfoNCE contrastive loss for audio-visual alignment pretraining.

    Positive pair: lip frames and audio from the same time window.
    Negative pairs: all other combinations in the batch.
    """

    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature

    def forward(
        self, visual_emb: torch.Tensor, audio_emb: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            visual_emb: (batch, embed_dim) L2-normalized visual embeddings
            audio_emb: (batch, embed_dim) L2-normalized audio embeddings

        Returns:
            Scalar loss
        """
        logits = torch.matmul(visual_emb, audio_emb.T) / self.temperature
        labels = torch.arange(logits.shape[0], device=logits.device)
        loss_v2a = torch_f.cross_entropy(logits, labels)
        loss_a2v = torch_f.cross_entropy(logits.T, labels)
        return (loss_v2a + loss_a2v) / 2


def contrastive_train_epoch(
    model: nn.Module,
    dataloader,
    criterion: InfoNCELoss,
    optimizer,
    device: torch.device,
) -> float:
    """One epoch of contrastive pretraining."""
    model.train()
    total_loss = 0.0
    num_batches = 0

    for lip_frames, audio, _ in tqdm(dataloader, desc="  Contrastive", leave=False):
        lip_frames = lip_frames.to(device)
        audio = audio.to(device)

        optimizer.zero_grad()
        v_emb, a_emb = model.forward_contrastive(lip_frames, audio)
        loss = criterion(v_emb, a_emb)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item()
        num_batches += 1

    return total_loss / max(num_batches, 1)


def binary_train_epoch(
    model: nn.Module,
    dataloader,
    criterion: nn.Module,
    optimizer,
    device: torch.device,
) -> dict:
    """One epoch of binary sync/desync classification training."""
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for lip_frames, audio, labels in tqdm(dataloader, desc="  Training", leave=False):
        lip_frames = lip_frames.to(device)
        audio = audio.to(device)
        labels = labels.float().to(device)

        optimizer.zero_grad()
        logits = model(lip_frames, audio).squeeze(-1)
        loss = criterion(logits, labels)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item() * lip_frames.size(0)
        preds = (torch.sigmoid(logits) > 0.5).long()
        correct += (preds == labels.long()).sum().item()
        total += lip_frames.size(0)

    return {
        "loss": total_loss / max(total, 1),
        "accuracy": correct / max(total, 1),
    }


@torch.no_grad()
def evaluate_sync(
    model: nn.Module,
    dataloader,
    criterion: nn.Module,
    device: torch.device,
) -> dict:
    """Evaluate AV-sync model."""
    model.eval()
    total_loss = 0.0
    all_scores = []
    all_labels = []

    for lip_frames, audio, labels in tqdm(dataloader, desc="  Evaluating", leave=False):
        lip_frames = lip_frames.to(device)
        audio = audio.to(device)
        labels_dev = labels.float().to(device)

        logits = model(lip_frames, audio).squeeze(-1)
        loss = criterion(logits, labels_dev)

        total_loss += loss.item() * lip_frames.size(0)
        scores = torch.sigmoid(logits).cpu().numpy()
        all_scores.extend(scores.tolist())
        all_labels.extend(labels.numpy().tolist())

    all_scores = np.array(all_scores)
    all_labels = np.array(all_labels)

    from sklearn.metrics import roc_auc_score, f1_score, accuracy_score

    preds = (all_scores > 0.5).astype(int)
    metrics = {
        "loss": total_loss / max(len(all_labels), 1),
        "accuracy": accuracy_score(all_labels, preds),
        "f1": f1_score(all_labels, preds, zero_division=0),
        "roc_auc": roc_auc_score(all_labels, all_scores) if len(np.unique(all_labels)) > 1 else 0.5,
    }

    return metrics


def train_av_sync_model(config: dict, data_root: str | None = None):
    """
    Full two-stage AV-sync model training.

    Stage 1: Contrastive pretraining for AV alignment
    Stage 2: Binary classification fine-tuning
    """
    device = get_device()
    print(f"Device: {device}")

    av_cfg = config.get("av_sync", {})
    training_cfg = config.get("training", {})

    # Data
    print("\nLoading AV-sync data...")
    train_loader, val_loader = create_av_sync_dataloaders(config, data_root)
    print(f"  Train batches: {len(train_loader)}")
    print(f"  Val batches:   {len(val_loader)}")

    # Model
    print("\nBuilding AV-sync model...")
    model = build_av_sync_model(config)
    model.to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Total parameters: {total_params:,}")

    # Paths
    weights_dir = PROJECT_ROOT / config.get("paths", {}).get("weights_dir", "weights")
    logs_dir = PROJECT_ROOT / config.get("paths", {}).get("logs_dir", "logs")
    weights_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    history = {"contrastive": [], "binary": []}

    # ─── Stage 1: Contrastive Pretraining ─────────────────────────────────────
    contrastive_epochs = av_cfg.get("contrastive_epochs", 10)
    contrastive_lr = av_cfg.get("contrastive_lr", 1e-3)

    print(f"\n{'='*60}")
    print(f"Stage 1: Contrastive Pretraining — {contrastive_epochs} epochs")
    print(f"{'='*60}")

    contrastive_criterion = InfoNCELoss(temperature=av_cfg.get("temperature", 0.07))
    optimizer = AdamW(model.parameters(), lr=contrastive_lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=contrastive_epochs)

    for epoch in range(1, contrastive_epochs + 1):
        loss = contrastive_train_epoch(model, train_loader, contrastive_criterion, optimizer, device)
        scheduler.step()
        print(f"  Epoch {epoch}/{contrastive_epochs} — Contrastive loss: {loss:.4f}")
        history["contrastive"].append({"epoch": epoch, "loss": loss})

    torch.save(model.state_dict(), weights_dir / "av_sync_pretrained.pth")
    print(f"\n  Pretrained model saved to {weights_dir / 'av_sync_pretrained.pth'}")

    # ─── Stage 2: Binary Fine-tuning ─────────────────────────────────────────
    binary_epochs = av_cfg.get("binary_epochs", 20)
    binary_lr = av_cfg.get("binary_lr", 5e-4)
    patience = av_cfg.get("early_stopping_patience", training_cfg.get("early_stopping_patience", 5))

    print(f"\n{'='*60}")
    print(f"Stage 2: Binary Fine-tuning — {binary_epochs} epochs")
    print(f"{'='*60}")

    binary_criterion = nn.BCEWithLogitsLoss()
    optimizer = AdamW(model.parameters(), lr=binary_lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=binary_epochs)

    best_auc = 0.0
    epochs_without_improvement = 0

    for epoch in range(1, binary_epochs + 1):
        print(f"\n  Epoch {epoch}/{binary_epochs}")
        train_metrics = binary_train_epoch(model, train_loader, binary_criterion, optimizer, device)
        scheduler.step()

        print(f"    Train loss: {train_metrics['loss']:.4f}, acc: {train_metrics['accuracy']:.4f}")

        val_metrics = evaluate_sync(model, val_loader, binary_criterion, device)
        print(f"    Val loss: {val_metrics['loss']:.4f}, AUC: {val_metrics['roc_auc']:.4f}, "
              f"F1: {val_metrics['f1']:.4f}")

        if val_metrics["roc_auc"] > best_auc:
            best_auc = val_metrics["roc_auc"]
            torch.save(model.state_dict(), weights_dir / "best_av_sync_model.pth")
            print(f"    *** New best AUC: {best_auc:.4f} — saved ***")
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                print(f"\n  Early stopping: no improvement for {patience} epochs")
                break

        history["binary"].append({
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_acc": train_metrics["accuracy"],
            **{f"val_{k}": v for k, v in val_metrics.items()},
        })

    # Save history
    history_path = logs_dir / "av_sync_training_history.json"
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)

    print(f"\n{'='*60}")
    print("Training Complete")
    print(f"{'='*60}")
    print(f"  Best validation AUC: {best_auc:.4f}")
    print(f"  Model saved to: {weights_dir / 'best_av_sync_model.pth'}")
    print(f"  History saved to: {history_path}")


def load_config(config_path: str | None = None) -> dict:
    """Load training config."""
    import yaml

    if config_path is None:
        config_path = PROJECT_ROOT / "deepfake_detector" / "configs" / "av_sync_training.yaml"
        if not Path(config_path).exists():
            config_path = PROJECT_ROOT / "deepfake_detector" / "configs" / "default.yaml"

    with open(config_path) as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(description="Train AV-sync detection model")
    parser.add_argument("--config", type=str, default=None, help="Path to config YAML")
    parser.add_argument("--data-root", type=str, default=None, help="Path to AV data directory")
    args = parser.parse_args()

    config = load_config(args.config)
    train_av_sync_model(config, data_root=args.data_root)


if __name__ == "__main__":
    main()
