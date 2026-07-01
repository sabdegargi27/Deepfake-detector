"""
Audio deepfake detection model using Wav2Vec2 + AASIST-style graph attention.

Architecture:
  - Wav2Vec2-Large as feature extractor (frozen or fine-tunable)
  - Weighted aggregation of transformer layer outputs
  - Graph Attention Network pooling over spectro-temporal features
  - Binary classifier head

This is the production-standard approach used in state-of-the-art
audio anti-spoofing systems (ASVspoof challenge winners).
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as torch_f
from transformers import Wav2Vec2Model, Wav2Vec2Config


class GraphAttentionLayer(nn.Module):
    """Single graph attention layer for spectro-temporal feature aggregation."""

    def __init__(self, in_features: int, out_features: int, num_heads: int = 4):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = out_features // num_heads
        assert out_features % num_heads == 0

        self.W = nn.Linear(in_features, out_features, bias=False)
        self.a = nn.Parameter(torch.empty(num_heads, 2 * self.head_dim))
        nn.init.xavier_uniform_(self.a.unsqueeze(0))

        self.leaky_relu = nn.LeakyReLU(0.2)
        self.dropout = nn.Dropout(0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, in_features)
        Returns:
            (batch, seq_len, out_features)
        """
        B, N, _ = x.shape
        h = self.W(x).view(B, N, self.num_heads, self.head_dim)
        h = h.permute(0, 2, 1, 3)  # (B, heads, N, head_dim)

        h_i = h.unsqueeze(3).expand(-1, -1, -1, N, -1)
        h_j = h.unsqueeze(2).expand(-1, -1, N, -1, -1)
        concat = torch.cat([h_i, h_j], dim=-1)  # (B, heads, N, N, 2*head_dim)

        e = (concat * self.a.view(1, self.num_heads, 1, 1, 2 * self.head_dim)).sum(-1)
        e = self.leaky_relu(e)

        attention = torch_f.softmax(e, dim=-1)
        attention = self.dropout(attention)

        out = torch.matmul(attention, h)  # (B, heads, N, head_dim)
        out = out.permute(0, 2, 1, 3).contiguous().view(B, N, -1)
        return out


class GraphAttentionPooling(nn.Module):
    """
    AASIST-style graph attention pooling.

    Applies graph attention over temporal features, then pools to a fixed
    representation via attention-weighted readout.
    """

    def __init__(self, input_dim: int, hidden_dim: int = 256, output_dim: int = 128):
        super().__init__()
        self.gat1 = GraphAttentionLayer(input_dim, hidden_dim, num_heads=4)
        self.gat2 = GraphAttentionLayer(hidden_dim, hidden_dim, num_heads=4)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)

        self.attention_pool = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1),
        )

        self.output_proj = nn.Sequential(
            nn.Linear(hidden_dim, output_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, input_dim)
        Returns:
            (batch, output_dim) — pooled representation
        """
        h = self.norm1(self.gat1(x) + x if x.shape[-1] == self.gat1.W.out_features else self.gat1(x))
        h = self.norm2(self.gat2(h) + h)

        attn_weights = self.attention_pool(h)  # (B, N, 1)
        attn_weights = torch_f.softmax(attn_weights, dim=1)

        pooled = (h * attn_weights).sum(dim=1)  # (B, hidden_dim)
        return self.output_proj(pooled)


class Wav2VecAASIST(nn.Module):
    """
    Wav2Vec2-Large + AASIST-style graph attention for audio deepfake detection.

    Uses weighted aggregation of the last N transformer layers from Wav2Vec2,
    followed by graph attention pooling and a binary classifier.

    Args:
        model_name: Hugging Face model identifier for Wav2Vec2
        freeze_wav2vec: Whether to freeze Wav2Vec2 parameters initially
        num_layers_to_use: Number of transformer layers to aggregate (from the top)
        graph_hidden_dim: Hidden dimension for graph attention layers
        graph_output_dim: Output dimension from graph attention pooling
    """

    def __init__(
        self,
        model_name: str = "facebook/wav2vec2-large",
        freeze_wav2vec: bool = True,
        num_layers_to_use: int = 4,
        graph_hidden_dim: int = 256,
        graph_output_dim: int = 128,
    ):
        super().__init__()
        self.num_layers_to_use = num_layers_to_use

        self.wav2vec = Wav2Vec2Model.from_pretrained(
            model_name,
            output_hidden_states=True,
        )
        self.wav2vec_dim = self.wav2vec.config.hidden_size

        if freeze_wav2vec:
            self.freeze_feature_extractor()
            self.freeze_encoder()

        self.layer_weights = nn.Parameter(torch.ones(num_layers_to_use) / num_layers_to_use)

        self.input_proj = nn.Sequential(
            nn.Linear(self.wav2vec_dim, graph_hidden_dim),
            nn.LayerNorm(graph_hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
        )

        self.graph_pool = GraphAttentionPooling(
            input_dim=graph_hidden_dim,
            hidden_dim=graph_hidden_dim,
            output_dim=graph_output_dim,
        )

        self.classifier = nn.Sequential(
            nn.Linear(graph_output_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 1),
        )

    def freeze_feature_extractor(self):
        """Freeze the CNN feature extractor of Wav2Vec2."""
        self.wav2vec.feature_extractor._freeze_parameters()

    def freeze_encoder(self):
        """Freeze all transformer encoder layers."""
        for param in self.wav2vec.encoder.parameters():
            param.requires_grad = False

    def unfreeze_top_layers(self, num_layers: int = 4):
        """Unfreeze the top N transformer layers for fine-tuning."""
        total_layers = len(self.wav2vec.encoder.layers)
        for i in range(total_layers - num_layers, total_layers):
            for param in self.wav2vec.encoder.layers[i].parameters():
                param.requires_grad = True

    def extract_features(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        Extract aggregated features from Wav2Vec2.

        Args:
            waveform: (batch, num_samples) raw audio at 16kHz

        Returns:
            (batch, seq_len, hidden_dim) projected features
        """
        outputs = self.wav2vec(waveform, output_hidden_states=True)
        hidden_states = outputs.hidden_states

        layers_to_use = hidden_states[-self.num_layers_to_use:]
        stacked = torch.stack(layers_to_use, dim=0)  # (num_layers, B, T, D)

        weights = torch_f.softmax(self.layer_weights, dim=0)
        weighted = (stacked * weights.view(-1, 1, 1, 1)).sum(dim=0)  # (B, T, D)

        return self.input_proj(weighted)

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        Forward pass: waveform -> logit.

        Args:
            waveform: (batch, num_samples) raw audio at 16kHz

        Returns:
            (batch, 1) logit for binary classification (fake if positive)
        """
        features = self.extract_features(waveform)
        pooled = self.graph_pool(features)
        return self.classifier(pooled)


class AudioDeepfakeModelLight(nn.Module):
    """
    Lightweight audio deepfake model using mel-spectrogram + CNN.

    Alternative to Wav2VecAASIST for faster inference or when GPU memory
    is limited. Uses mel-spectrogram features with a simple CNN backbone.
    """

    def __init__(
        self,
        n_mels: int = 128,
        n_fft: int = 1024,
        hop_length: int = 512,
        sample_rate: int = 16000,
        hidden_dim: int = 256,
    ):
        super().__init__()
        self.mel_spec = None  # Initialized on first forward (needs torchaudio)
        self.n_mels = n_mels
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.sample_rate = sample_rate

        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 4 * 4, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, 1),
        )

    def _get_mel_transform(self, device):
        """Lazy-init mel spectrogram transform."""
        if self.mel_spec is None or self.mel_spec.mel_scale.fb.device != device:
            import torchaudio.transforms as T
            self.mel_spec = T.MelSpectrogram(
                sample_rate=self.sample_rate,
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                n_mels=self.n_mels,
            ).to(device)
            self.amplitude_to_db = T.AmplitudeToDB().to(device)
        return self.mel_spec, self.amplitude_to_db

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        Args:
            waveform: (batch, num_samples)
        Returns:
            (batch, 1) logit
        """
        mel_transform, amp_to_db = self._get_mel_transform(waveform.device)

        mel = mel_transform(waveform)  # (B, n_mels, T)
        mel_db = amp_to_db(mel)

        mel_db = mel_db.unsqueeze(1)  # (B, 1, n_mels, T)
        features = self.features(mel_db)
        return self.classifier(features)


def build_audio_model(config: dict) -> nn.Module:
    """
    Build audio deepfake detection model from config.

    Config keys:
      audio.model: "wav2vec2-large" | "wav2vec2-base" | "wav2vec2-xls-r-300m" | "mel-cnn"
      audio.freeze_feature_extractor: bool
      audio.num_layers_to_use: int
    """
    audio_cfg = config.get("audio", {})
    model_name = audio_cfg.get("model", "wav2vec2-large")

    if model_name == "mel-cnn":
        return AudioDeepfakeModelLight(
            n_mels=audio_cfg.get("n_mels", 128),
            n_fft=audio_cfg.get("n_fft", 1024),
            hop_length=audio_cfg.get("hop_length", 512),
            sample_rate=audio_cfg.get("sample_rate", 16000),
        )

    hf_model_map = {
        "wav2vec2-base": "facebook/wav2vec2-base",
        "wav2vec2-large": "facebook/wav2vec2-large",
        "wav2vec2-xls-r-300m": "facebook/wav2vec2-xls-r-300m",
    }
    hf_name = hf_model_map.get(model_name, "facebook/wav2vec2-large")

    return Wav2VecAASIST(
        model_name=hf_name,
        freeze_wav2vec=audio_cfg.get("freeze_feature_extractor", True),
        num_layers_to_use=audio_cfg.get("num_layers_to_use", 4),
    )
