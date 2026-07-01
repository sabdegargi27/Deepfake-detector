"""
EfficientNet-B4 / ResNet-50 based image classifier for deepfake detection.

Binary classification: real (0) vs fake (1).
Supports two-phase fine-tuning: frozen backbone → full fine-tune with differential LR.
"""

import torch
import torch.nn as nn
import torchvision.models as models


class DeepfakeImageModel(nn.Module):
    """
    Binary classifier for deepfake detection.

    Uses a pretrained backbone (EfficientNet-B4 or ResNet-50) with a custom
    classification head. Outputs raw logits (apply sigmoid for probabilities).
    """

    def __init__(self, backbone_name: str = "efficientnet_b4", pretrained: bool = True, dropout: float = 0.3):
        super().__init__()
        self.backbone_name = backbone_name

        if backbone_name == "efficientnet_b4":
            weights = models.EfficientNet_B4_Weights.DEFAULT if pretrained else None
            base = models.efficientnet_b4(weights=weights)
            feature_dim = base.classifier[1].in_features
            base.classifier = nn.Identity()
            self.backbone = base
        elif backbone_name == "resnet50":
            weights = models.ResNet50_Weights.DEFAULT if pretrained else None
            base = models.resnet50(weights=weights)
            feature_dim = base.fc.in_features
            base.fc = nn.Identity()
            self.backbone = base
        else:
            raise ValueError(f"Unsupported backbone: {backbone_name}")

        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(feature_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout / 2),
            nn.Linear(256, 1),
        )

        self._feature_dim = feature_dim

    @property
    def feature_dim(self) -> int:
        return self._feature_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass. Returns raw logits of shape (batch, 1)."""
        features = self.backbone(x)
        return self.classifier(features)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract backbone features without classification. Used for video LSTM."""
        return self.backbone(x)

    def freeze_backbone(self):
        """Freeze all backbone parameters for Phase 1 training."""
        for param in self.backbone.parameters():
            param.requires_grad = False

    def unfreeze_backbone(self):
        """Unfreeze all backbone parameters for Phase 2 training."""
        for param in self.backbone.parameters():
            param.requires_grad = True

    def get_optimizer_param_groups(self, backbone_lr: float, head_lr: float, weight_decay: float):
        """Return parameter groups with differential learning rates for Phase 2."""
        return [
            {"params": self.backbone.parameters(), "lr": backbone_lr},
            {"params": self.classifier.parameters(), "lr": head_lr},
        ]


def build_model(config: dict) -> DeepfakeImageModel:
    """Build model from config dict."""
    model_cfg = config["model"]
    return DeepfakeImageModel(
        backbone_name=model_cfg["backbone"],
        pretrained=model_cfg["pretrained"],
        dropout=model_cfg["dropout"],
    )
