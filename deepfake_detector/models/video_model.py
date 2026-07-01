"""
Video-level deepfake detection pipeline.

Two approaches:
  1. Simple averaging: per-frame predictions averaged to a single score (baseline)
  2. LSTM temporal model: per-frame CNN features → LSTM → classification (better)

The simple approach works within ~3-5% AUC of the LSTM and is much easier to debug.
"""

import cv2
import numpy as np
import torch
import torch.nn as nn

from deepfake_detector.data.preprocessing import FaceExtractor
from deepfake_detector.models.gradcam import DeepfakeGradCAM


class VideoTemporalModel(nn.Module):
    """
    LSTM-based temporal model for video deepfake detection.
    Takes per-frame backbone features and models temporal patterns.
    """

    def __init__(self, feature_dim: int = 1792, hidden_dim: int = 512, num_layers: int = 2, dropout: float = 0.3):
        super().__init__()
        self.lstm = nn.LSTM(
            feature_dim, hidden_dim,
            batch_first=True,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """
        Args:
            features: (batch, seq_len, feature_dim)
        Returns:
            logits: (batch, 1)
        """
        lstm_out, _ = self.lstm(features)
        last_hidden = lstm_out[:, -1, :]
        return self.classifier(last_hidden)


class VideoPredictor:
    """
    End-to-end video prediction pipeline.

    Extracts frames → detects faces → runs model per-frame → aggregates.
    Optionally generates Grad-CAM for the most confident frame.
    """

    def __init__(
        self,
        image_model: nn.Module,
        device: torch.device,
        transform,
        frames_per_second: int = 3,
        temporal_model: VideoTemporalModel = None,
    ):
        self.image_model = image_model
        self.device = device
        self.transform = transform
        self.frames_per_second = frames_per_second
        self.temporal_model = temporal_model
        self.face_extractor = FaceExtractor()
        self.gradcam = DeepfakeGradCAM(image_model, device)

    def predict_video(
        self, video_path: str, return_gradcam: bool = True
    ) -> dict:
        """
        Predict whether a video is real or fake.

        Returns:
            dict with keys:
                - prediction: "REAL" or "FAKE"
                - confidence: float 0-1
                - num_frames_analyzed: int
                - per_frame_scores: list of floats
                - gradcam_base64: str (if return_gradcam=True)
        """
        face_crops = self.face_extractor.extract_from_video(
            video_path, self.frames_per_second
        )

        if len(face_crops) == 0:
            return {
                "prediction": "UNKNOWN",
                "confidence": 0.5,
                "num_frames_analyzed": 0,
                "per_frame_scores": [],
                "gradcam_base64": None,
            }

        if self.temporal_model is not None:
            return self._predict_temporal(face_crops, return_gradcam)
        else:
            return self._predict_averaging(face_crops, return_gradcam)

    @torch.no_grad()
    def _predict_averaging(self, face_crops: list[np.ndarray], return_gradcam: bool) -> dict:
        """Simple averaging of per-frame predictions."""
        self.image_model.eval()
        scores = []
        best_score_diff = -1
        best_face = None
        best_tensor = None

        for face_rgb in face_crops:
            augmented = self.transform(image=face_rgb)
            tensor = augmented["image"].unsqueeze(0).to(self.device)

            logit = self.image_model(tensor)
            score = torch.sigmoid(logit).item()
            scores.append(score)

            score_diff = abs(score - 0.5)
            if score_diff > best_score_diff:
                best_score_diff = score_diff
                best_face = face_rgb
                best_tensor = augmented["image"]

        avg_score = sum(scores) / len(scores)
        prediction = "FAKE" if avg_score > 0.5 else "REAL"

        result = {
            "prediction": prediction,
            "confidence": avg_score if prediction == "FAKE" else 1 - avg_score,
            "num_frames_analyzed": len(scores),
            "per_frame_scores": scores,
            "gradcam_base64": None,
        }

        if return_gradcam and best_face is not None:
            _, encoded = self.gradcam.generate_and_encode(best_tensor, best_face)
            result["gradcam_base64"] = encoded

        return result

    @torch.no_grad()
    def _predict_temporal(self, face_crops: list[np.ndarray], return_gradcam: bool) -> dict:
        """LSTM temporal prediction over frame features."""
        self.image_model.eval()
        self.temporal_model.eval()

        features_list = []
        best_score_diff = -1
        best_face = None
        best_tensor = None

        # Extract per-frame features
        per_frame_scores = []
        for face_rgb in face_crops:
            augmented = self.transform(image=face_rgb)
            tensor = augmented["image"].unsqueeze(0).to(self.device)
            feat = self.image_model.extract_features(tensor)
            features_list.append(feat)

            logit = self.image_model(tensor)
            score = torch.sigmoid(logit).item()
            per_frame_scores.append(score)

            score_diff = abs(score - 0.5)
            if score_diff > best_score_diff:
                best_score_diff = score_diff
                best_face = face_rgb
                best_tensor = augmented["image"]

        # Stack features into sequence and predict
        features_seq = torch.cat(features_list, dim=0).unsqueeze(0)  # (1, T, F)
        logit = self.temporal_model(features_seq)
        score = torch.sigmoid(logit).item()

        prediction = "FAKE" if score > 0.5 else "REAL"

        result = {
            "prediction": prediction,
            "confidence": score if prediction == "FAKE" else 1 - score,
            "num_frames_analyzed": len(face_crops),
            "per_frame_scores": per_frame_scores,
            "gradcam_base64": None,
        }

        if return_gradcam and best_face is not None:
            _, encoded = self.gradcam.generate_and_encode(best_tensor, best_face)
            result["gradcam_base64"] = encoded

        return result


def extract_frames_from_bytes(
    video_bytes: bytes, frames_per_second: int = 3
) -> list[np.ndarray]:
    """Extract frames from video bytes (for API uploads). Returns list of RGB arrays."""
    import tempfile
    import os

    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
        f.write(video_bytes)
        tmp_path = f.name

    try:
        cap = cv2.VideoCapture(tmp_path)
        if not cap.isOpened():
            return []

        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0:
            fps = 30.0
        sample_interval = max(1, int(fps / frames_per_second))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        frames = []
        frame_idx = 0
        while frame_idx < total_frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            frame_idx += sample_interval

        cap.release()
        return frames
    finally:
        os.unlink(tmp_path)
