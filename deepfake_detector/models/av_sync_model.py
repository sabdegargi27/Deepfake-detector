"""
Audio-Visual Synchronization detection model.

Architecture:
  - Visual stream: 3D-CNN over lip-region frame sequences
  - Audio stream: 2D-CNN over mel-spectrogram segments
  - Cross-modal transformer attention for temporal alignment verification
  - Binary classifier: synchronized vs. desynchronized

Inspired by SyncNet (Chung & Zisserman 2016) with modern transformer
attention for robustness to Wav2Lip/VideoReTalking style lip-sync attacks.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as torch_f
import torchaudio.transforms as T


class LipNet3DCNN(nn.Module):
    """
    3D-CNN encoder for lip-region video sequences.

    Processes a short sequence of lip crops (e.g., 5 frames at 25fps = 200ms)
    and outputs temporal feature embeddings.

    Input: (batch, channels=3, depth=num_frames, height=96, width=96)
    Output: (batch, num_windows, output_dim)
    """

    def __init__(self, output_dim: int = 256, num_frames: int = 5):
        super().__init__()
        self.num_frames = num_frames

        self.conv3d = nn.Sequential(
            nn.Conv3d(3, 32, kernel_size=(3, 5, 5), stride=(1, 2, 2), padding=(1, 2, 2)),
            nn.BatchNorm3d(32),
            nn.ReLU(),
            nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2)),

            nn.Conv3d(32, 64, kernel_size=(3, 3, 3), stride=(1, 1, 1), padding=(1, 1, 1)),
            nn.BatchNorm3d(64),
            nn.ReLU(),
            nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2)),

            nn.Conv3d(64, 128, kernel_size=(3, 3, 3), stride=(1, 1, 1), padding=(1, 1, 1)),
            nn.BatchNorm3d(128),
            nn.ReLU(),
            nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2)),

            nn.Conv3d(128, 256, kernel_size=(3, 3, 3), stride=(1, 1, 1), padding=(1, 1, 1)),
            nn.BatchNorm3d(256),
            nn.ReLU(),
            nn.AdaptiveAvgPool3d((None, 2, 2)),
        )

        self.temporal_proj = nn.Sequential(
            nn.Linear(256 * 4, output_dim),
            nn.LayerNorm(output_dim),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, 3, num_frames, 96, 96) — lip frame sequence

        Returns:
            (batch, T, output_dim) — temporal features per time window
        """
        h = self.conv3d(x)  # (B, 256, T', 2, 2)
        B, C, T, H, W = h.shape
        h = h.permute(0, 2, 1, 3, 4).contiguous().view(B, T, C * H * W)
        return self.temporal_proj(h)


class AudioSyncEncoder(nn.Module):
    """
    2D-CNN encoder for audio mel-spectrogram segments.

    Processes mel-spectrogram chunks aligned with video frames and outputs
    temporal feature embeddings matching the visual stream's time resolution.

    Input: (batch, 1, n_mels, time_frames)
    Output: (batch, num_windows, output_dim)
    """

    def __init__(
        self,
        output_dim: int = 256,
        n_mels: int = 80,
        sample_rate: int = 16000,
        hop_length: int = 160,
    ):
        super().__init__()
        self.n_mels = n_mels
        self.sample_rate = sample_rate
        self.hop_length = hop_length

        self.mel_spec = T.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=512,
            hop_length=hop_length,
            n_mels=n_mels,
        )
        self.amplitude_to_db = T.AmplitudeToDB()

        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=(3, 3), stride=(2, 1), padding=(1, 1)),
            nn.BatchNorm2d(32),
            nn.ReLU(),

            nn.Conv2d(32, 64, kernel_size=(3, 3), stride=(2, 1), padding=(1, 1)),
            nn.BatchNorm2d(64),
            nn.ReLU(),

            nn.Conv2d(64, 128, kernel_size=(3, 3), stride=(2, 1), padding=(1, 1)),
            nn.BatchNorm2d(128),
            nn.ReLU(),

            nn.Conv2d(128, 256, kernel_size=(3, 3), stride=(2, 1), padding=(1, 1)),
            nn.BatchNorm2d(256),
            nn.ReLU(),
        )

        self.adaptive_pool = nn.AdaptiveAvgPool2d((1, None))

        self.temporal_proj = nn.Sequential(
            nn.Linear(256, output_dim),
            nn.LayerNorm(output_dim),
            nn.ReLU(),
        )

    def forward(self, audio: torch.Tensor, target_length: int = None) -> torch.Tensor:
        """
        Args:
            audio: (batch, num_samples) raw waveform at sample_rate
            target_length: desired temporal output length (to match visual stream)

        Returns:
            (batch, T, output_dim) — temporal audio features
        """
        mel = self.mel_spec(audio)  # (B, n_mels, T_mel)
        mel_db = self.amplitude_to_db(mel)
        mel_db = mel_db.unsqueeze(1)  # (B, 1, n_mels, T_mel)

        h = self.encoder(mel_db)  # (B, 256, H', T')
        h = self.adaptive_pool(h).squeeze(2)  # (B, 256, T')
        h = h.permute(0, 2, 1)  # (B, T', 256)

        if target_length is not None and h.shape[1] != target_length:
            h = torch_f.interpolate(
                h.permute(0, 2, 1), size=target_length, mode="linear", align_corners=False,
            ).permute(0, 2, 1)

        return self.temporal_proj(h)


class CrossModalAttention(nn.Module):
    """
    Cross-modal transformer attention between visual and audio streams.

    Learns to attend from one modality to another, capturing temporal
    alignment patterns that distinguish synchronized from desynchronized pairs.
    """

    def __init__(self, d_model: int = 256, num_heads: int = 8, num_layers: int = 2):
        super().__init__()
        self.d_model = d_model

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=d_model * 4,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
        )
        self.cross_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.modality_embedding = nn.Embedding(2, d_model)

        self.pos_encoding = PositionalEncoding(d_model, max_len=200)

    def forward(
        self, visual_features: torch.Tensor, audio_features: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            visual_features: (batch, T_v, d_model)
            audio_features: (batch, T_a, d_model)

        Returns:
            (batch, d_model) — fused cross-modal representation
        """
        B = visual_features.shape[0]
        T_v = visual_features.shape[1]
        T_a = audio_features.shape[1]

        visual_features = visual_features + self.modality_embedding(
            torch.zeros(B, T_v, dtype=torch.long, device=visual_features.device)
        )
        audio_features = audio_features + self.modality_embedding(
            torch.ones(B, T_a, dtype=torch.long, device=audio_features.device)
        )

        visual_features = self.pos_encoding(visual_features)
        audio_features = self.pos_encoding(audio_features)

        combined = torch.cat([visual_features, audio_features], dim=1)  # (B, T_v+T_a, D)

        attended = self.cross_encoder(combined)  # (B, T_v+T_a, D)

        return attended.mean(dim=1)  # (B, D)


class PositionalEncoding(nn.Module):
    """Standard sinusoidal positional encoding."""

    def __init__(self, d_model: int, max_len: int = 200):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, :x.size(1)]


class AVSyncDetector(nn.Module):
    """
    Full audio-visual synchronization detector.

    Combines:
      - LipNet3DCNN for visual (lip) feature extraction
      - AudioSyncEncoder for audio feature extraction
      - CrossModalAttention for temporal alignment verification
      - Binary sync classifier

    Training modes:
      1. Contrastive pretraining: positive = aligned AV, negative = shifted AV
      2. Binary fine-tuning: real-sync vs. any-type-of-desync
    """

    def __init__(
        self,
        embed_dim: int = 256,
        num_attention_heads: int = 8,
        num_attention_layers: int = 2,
        lip_frames: int = 5,
        n_mels: int = 80,
        sample_rate: int = 16000,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.lip_frames = lip_frames

        self.visual_encoder = LipNet3DCNN(output_dim=embed_dim, num_frames=lip_frames)
        self.audio_encoder = AudioSyncEncoder(
            output_dim=embed_dim, n_mels=n_mels, sample_rate=sample_rate,
        )
        self.cross_modal = CrossModalAttention(
            d_model=embed_dim,
            num_heads=num_attention_heads,
            num_layers=num_attention_layers,
        )

        self.sync_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(embed_dim // 2, 1),
        )

        self.contrastive_proj = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, 128),
        )

    def encode_visual(self, lip_frames: torch.Tensor) -> torch.Tensor:
        """Encode lip frame sequence. Input: (B, 3, T, 96, 96)."""
        return self.visual_encoder(lip_frames)

    def encode_audio(self, audio: torch.Tensor, target_length: int = None) -> torch.Tensor:
        """Encode audio waveform. Input: (B, num_samples)."""
        return self.audio_encoder(audio, target_length=target_length)

    def forward(
        self,
        lip_frames: torch.Tensor,
        audio: torch.Tensor,
    ) -> torch.Tensor:
        """
        Forward pass for binary sync detection.

        Args:
            lip_frames: (batch, 3, num_frames, 96, 96) — lip region sequence
            audio: (batch, num_samples) — corresponding audio segment

        Returns:
            (batch, 1) — logit (positive = desynchronized/fake)
        """
        v_feat = self.visual_encoder(lip_frames)
        a_feat = self.audio_encoder(audio, target_length=v_feat.shape[1])
        fused = self.cross_modal(v_feat, a_feat)
        return self.sync_head(fused)

    def forward_contrastive(
        self,
        lip_frames: torch.Tensor,
        audio: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass for contrastive pretraining.

        Returns normalized embeddings for visual and audio that can be
        compared with cosine similarity for contrastive learning.

        Returns:
            (visual_embedding, audio_embedding) each (batch, 128)
        """
        v_feat = self.visual_encoder(lip_frames)
        a_feat = self.audio_encoder(audio, target_length=v_feat.shape[1])

        v_pooled = v_feat.mean(dim=1)
        a_pooled = a_feat.mean(dim=1)

        v_emb = torch_f.normalize(self.contrastive_proj(v_pooled), dim=-1)
        a_emb = torch_f.normalize(self.contrastive_proj(a_pooled), dim=-1)

        return v_emb, a_emb


def build_av_sync_model(config: dict) -> AVSyncDetector:
    """Build AV-sync model from config."""
    av_cfg = config.get("av_sync", {})
    return AVSyncDetector(
        embed_dim=av_cfg.get("embed_dim", 256),
        num_attention_heads=av_cfg.get("num_attention_heads", 8),
        num_attention_layers=av_cfg.get("num_attention_layers", 2),
        lip_frames=av_cfg.get("lip_frames", 5),
        n_mels=av_cfg.get("n_mels", 80),
        sample_rate=av_cfg.get("sample_rate", 16000),
    )
