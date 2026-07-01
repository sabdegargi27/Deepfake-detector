"""
Inference pipeline for the FastAPI backend.

Handles image, video, and audio inputs:
  - Image: extract face → predict → generate Grad-CAM
  - Video: visual analysis + audio deepfake + AV-sync → fused score
  - Audio: Wav2Vec2/AASIST classification of voice authenticity
"""

import io
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

from deepfake_detector.data.dataset import get_val_transforms
from deepfake_detector.data.preprocessing import FaceExtractor
from deepfake_detector.models.gradcam import DeepfakeGradCAM
from deepfake_detector.models.image_model import build_model
from deepfake_detector.models.video_model import VideoPredictor, extract_frames_from_bytes

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


class InferencePipeline:
    """Loads models and provides prediction methods for images, videos, and audio."""

    def __init__(self, config_path: str = None, weights_path: str = None):
        if config_path is None:
            config_path = PROJECT_ROOT / "deepfake_detector" / "configs" / "default.yaml"
        with open(config_path) as f:
            self.config = yaml.safe_load(f)

        from deepfake_detector import get_device
        self.device = get_device()

        # Load visual model
        self.model = build_model(self.config)
        if weights_path is None:
            weights_path = PROJECT_ROOT / self.config["paths"]["weights_dir"] / "best_model.pth"
        weights_path = Path(weights_path)

        if weights_path.exists():
            self.model.load_state_dict(
                torch.load(weights_path, map_location=self.device, weights_only=True)
            )
            print(f"Loaded model weights from {weights_path}")
        else:
            print(f"WARNING: No weights found at {weights_path}, using random initialization")

        self.model.to(self.device)
        self.model.eval()

        # Preprocessing
        self.transform = get_val_transforms(self.config["data"]["image_size"])
        self.face_extractor = FaceExtractor(
            image_size=self.config["data"]["image_size"],
            margin=self.config["data"]["face_margin"],
            min_face_size=self.config["data"]["min_face_size"],
        )
        self.gradcam = DeepfakeGradCAM(self.model, self.device)

        # Video predictor
        self.video_predictor = VideoPredictor(
            image_model=self.model,
            device=self.device,
            transform=self.transform,
            frames_per_second=self.config["data"]["frames_per_second"],
        )

        # Audio pipeline (lazy-loaded)
        self._audio_pipeline = None
        self._av_sync_pipeline = None

        self.max_upload_bytes = self.config["inference"]["max_upload_size_mb"] * 1024 * 1024

    @property
    def audio_pipeline(self):
        """Lazy-load audio inference pipeline."""
        if self._audio_pipeline is None:
            self._audio_pipeline = AudioInferencePipeline(self.config, self.device)
        return self._audio_pipeline

    @property
    def av_sync_pipeline(self):
        """Lazy-load AV-sync inference pipeline."""
        if self._av_sync_pipeline is None:
            self._av_sync_pipeline = AVSyncInferencePipeline(self.config, self.device)
        return self._av_sync_pipeline

    def predict_image_bytes(self, image_bytes: bytes) -> dict:
        """Predict from raw image bytes (e.g., from file upload)."""
        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            return {"prediction": "ERROR", "confidence": 0.0, "gradcam_base64": None, "error": "Invalid image"}

        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return self.predict_image(img_rgb)

    _AUX_THRESHOLD = 0.75
    _FACE_WEIGHT = 0.55
    _CONTEXT_WEIGHT = 0.20
    _FULL_IMAGE_WEIGHT = 0.25

    def predict_image(self, img_rgb: np.ndarray) -> dict:
        """Predict from an RGB numpy array using tri-view analysis.

        Three views scored independently and combined:
          1. Tight face crop   – facial artifacts, texture anomalies
          2. Surrounding crop  – blending boundaries, hair/ear artifacts
          3. Full image        – background coherence, lighting consistency

        Grad-CAM is generated on the full image so the heatmap covers
        faces, surroundings, and background together.
        """
        detections = self.face_extractor.detect_faces_with_context(
            img_rgb, context_factor=2.5,
        )

        if len(detections) == 0:
            return {
                "prediction": "UNKNOWN",
                "confidence": 0.5,
                "gradcam_base64": None,
                "error": "No face detected in image",
            }

        img_size = self.config["data"]["image_size"]
        full_image_resized = cv2.resize(img_rgb, (img_size, img_size))
        score_full = self._score_face(full_image_resized)

        per_face_results = []
        best_score = 0.0

        for i, (face_crop, context_crop) in enumerate(detections):
            score, _ = self._score_face_multi_signal(
                face_crop, context_crop, score_full,
            )
            face_pred = "FAKE" if score > 0.5 else "REAL"
            face_conf = score if face_pred == "FAKE" else 1 - score
            per_face_results.append({
                "face_id": i + 1,
                "prediction": face_pred,
                "confidence": round(face_conf, 4),
            })
            if score > best_score:
                best_score = score

        prediction = "FAKE" if best_score > 0.5 else "REAL"
        confidence = best_score if prediction == "FAKE" else 1 - best_score

        full_augmented = self.transform(image=full_image_resized)
        _, gradcam_full_b64 = self.gradcam.generate_and_encode(
            full_augmented["image"], full_image_resized,
        )

        return {
            "prediction": prediction,
            "confidence": round(confidence, 4),
            "gradcam_base64": gradcam_full_b64,
            "faces_analyzed": len(detections),
            "per_face_results": per_face_results,
        }

    def _score_face_multi_signal(
        self,
        face_rgb: np.ndarray,
        context_rgb: np.ndarray | None = None,
        score_full_image: float | None = None,
    ) -> tuple[float, np.ndarray]:
        """Score using multiple forensic views, surrounding context, and full image.

        Views:
          - Standard face crop
          - JPEG-compressed face (reveals GAN frequency artifacts)
          - Center-crop of face (core features only)
          - Surrounding context (2.5x face box – blending/lighting)
          - Full image score (background coherence, overall artifacts)
        """
        score_standard = self._score_face(face_rgb)

        face_jpeg = self._jpeg_compress(face_rgb, quality=75)
        score_jpeg = self._score_face(face_jpeg)

        center = self._center_crop(face_rgb)
        center_jpeg = self._jpeg_compress(center, quality=75)
        score_center_jpeg = self._score_face(center_jpeg)

        aux_max = max(score_jpeg, score_center_jpeg)
        if aux_max > self._AUX_THRESHOLD:
            face_score = max(score_standard, aux_max)
        else:
            face_score = score_standard

        weighted_score = self._FACE_WEIGHT * face_score

        if context_rgb is not None:
            score_context = self._score_face(context_rgb)
            weighted_score += self._CONTEXT_WEIGHT * score_context
        else:
            weighted_score += self._CONTEXT_WEIGHT * face_score
            score_context = None

        if score_full_image is not None:
            weighted_score += self._FULL_IMAGE_WEIGHT * score_full_image
        else:
            weighted_score += self._FULL_IMAGE_WEIGHT * face_score

        all_signals = [face_score]
        if score_context is not None:
            all_signals.append(score_context)
        if score_full_image is not None:
            all_signals.append(score_full_image)
        max_signal = max(all_signals)

        _SIGNAL_DAMPEN = 0.85
        score = max(weighted_score, max_signal * _SIGNAL_DAMPEN)

        if score == score_center_jpeg:
            gradcam_face = center_jpeg
        elif score == score_jpeg:
            gradcam_face = face_jpeg
        else:
            gradcam_face = face_rgb

        return score, gradcam_face

    @staticmethod
    def _center_crop(face_rgb: np.ndarray, margin: int = 20) -> np.ndarray:
        """Crop the inner region of a face to focus on core facial features."""
        h, w = face_rgb.shape[:2]
        cropped = face_rgb[margin:h - margin, margin:w - margin]
        return cv2.resize(cropped, (w, h))

    def _score_face(self, face_rgb: np.ndarray) -> float:
        """Run the model on a single face crop and return the sigmoid score."""
        augmented = self.transform(image=face_rgb)
        tensor = augmented["image"].unsqueeze(0).to(self.device)
        with torch.no_grad():
            logit = self.model(tensor)
            return torch.sigmoid(logit).item()

    @staticmethod
    def _jpeg_compress(face_rgb: np.ndarray, quality: int = 75) -> np.ndarray:
        """Apply JPEG compression to a face crop (forensic preprocessing)."""
        face_bgr = cv2.cvtColor(face_rgb, cv2.COLOR_RGB2BGR)
        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
        _, buf = cv2.imencode(".jpg", face_bgr, encode_param)
        decoded = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        return cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)

    def predict_audio_bytes(self, audio_bytes: bytes, filename: str = "audio.wav") -> dict:
        """Predict from raw audio bytes (e.g., from file upload)."""
        import os

        suffix = Path(filename).suffix if filename else ".wav"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
            f.write(audio_bytes)
            tmp_path = f.name

        try:
            result = self.audio_pipeline.predict_file(tmp_path)
            return result
        finally:
            os.unlink(tmp_path)

    def predict_video_bytes(self, video_bytes: bytes) -> dict:
        """
        Predict from raw video bytes using multi-modal analysis.

        Runs three parallel streams:
          1. Visual: face extraction + per-frame deepfake classification
          2. Audio: voice authenticity analysis on extracted audio track
          3. AV-Sync: lip-audio synchronization verification

        Final score is a weighted fusion of all available signals.
        """
        import os

        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
            f.write(video_bytes)
            tmp_path = f.name

        try:
            # 1. Visual analysis (existing pipeline)
            visual_result = self.video_predictor.predict_video(tmp_path, return_gradcam=True)
            visual_score = visual_result.get("raw_score", visual_result["confidence"])
            if visual_result["prediction"] == "REAL":
                visual_score = 1.0 - visual_score

            # 2. Audio deepfake analysis
            audio_result = None
            audio_score = None
            try:
                audio_result = self.audio_pipeline.predict_file(tmp_path)
                if audio_result and audio_result.get("prediction") != "NO_AUDIO":
                    audio_score = audio_result["score"]
            except Exception:
                pass

            # 3. AV-Sync analysis
            sync_result = None
            sync_score = None
            try:
                sync_result = self.av_sync_pipeline.predict_file(tmp_path)
                if sync_result and sync_result.get("prediction") != "NO_DATA":
                    sync_score = sync_result["score"]
            except Exception:
                pass

            # 4. Weighted fusion
            inference_cfg = self.config.get("inference", {})
            visual_weight = inference_cfg.get("visual_weight", 0.45)
            audio_weight = inference_cfg.get("audio_weight", 0.30)
            sync_weight = inference_cfg.get("sync_weight", 0.25)

            if audio_score is not None and sync_score is not None:
                total_weight = visual_weight + audio_weight + sync_weight
                final_score = (
                    visual_weight * visual_score +
                    audio_weight * audio_score +
                    sync_weight * sync_score
                ) / total_weight
            elif audio_score is not None:
                total_weight = visual_weight + audio_weight
                final_score = (
                    visual_weight * visual_score +
                    audio_weight * audio_score
                ) / total_weight
            elif sync_score is not None:
                total_weight = visual_weight + sync_weight
                final_score = (
                    visual_weight * visual_score +
                    sync_weight * sync_score
                ) / total_weight
            else:
                final_score = visual_score

            prediction = "FAKE" if final_score > 0.5 else "REAL"
            confidence = final_score if prediction == "FAKE" else 1.0 - final_score

            result = {
                "prediction": prediction,
                "confidence": round(confidence, 4),
                "gradcam_base64": visual_result.get("gradcam_base64"),
                "num_frames_analyzed": visual_result.get("num_frames_analyzed", 0),
                "modality_scores": {
                    "visual": round(visual_score, 4),
                },
            }

            if audio_score is not None:
                result["modality_scores"]["audio"] = round(audio_score, 4)
                result["audio_prediction"] = audio_result.get("prediction", "UNKNOWN")
            if sync_score is not None:
                result["modality_scores"]["av_sync"] = round(sync_score, 4)
                result["sync_prediction"] = sync_result.get("prediction", "UNKNOWN")

            return result
        finally:
            os.unlink(tmp_path)


class AudioInferencePipeline:
    """
    Audio deepfake inference pipeline.

    Loads the audio model (Wav2Vec2-AASIST or mel-CNN) and provides
    prediction on audio files or extracted audio from video.
    """

    def __init__(self, config: dict, device: torch.device):
        self.config = config
        self.device = device
        self.model = None
        self._load_model()

    def _load_model(self):
        """Load audio model weights."""
        from deepfake_detector.models.audio_model import build_audio_model

        audio_weights = PROJECT_ROOT / self.config.get("paths", {}).get("weights_dir", "weights") / "best_audio_model.pth"

        try:
            self.model = build_audio_model(self.config)
            if audio_weights.exists():
                self.model.load_state_dict(
                    torch.load(audio_weights, map_location=self.device, weights_only=True)
                )
                print(f"Loaded audio model from {audio_weights}")
            else:
                print(f"WARNING: No audio weights at {audio_weights}, using random initialization")
            self.model.to(self.device)
            self.model.eval()
        except Exception as e:
            print(f"WARNING: Could not load audio model: {e}")
            self.model = None

    def predict_file(self, file_path: str) -> dict:
        """
        Predict whether an audio file (or audio track of a video) is fake.

        Returns dict with prediction, confidence, and score.
        """
        if self.model is None:
            return {"prediction": "UNKNOWN", "confidence": 0.5, "score": 0.5,
                    "error": "Audio model not loaded"}

        from deepfake_detector.data.audio_preprocessing import (
            load_audio, extract_audio_from_video, segment_waveform, EnergyVAD,
            AUDIO_EXTS, TARGET_SAMPLE_RATE, SEGMENT_DURATION,
        )

        audio_cfg = self.config.get("audio", {})
        sample_rate = audio_cfg.get("sample_rate", TARGET_SAMPLE_RATE)
        segment_duration = audio_cfg.get("segment_duration", SEGMENT_DURATION)

        path = Path(file_path)
        if path.suffix.lower() in AUDIO_EXTS:
            waveform = load_audio(file_path, target_sr=sample_rate)
        else:
            waveform = extract_audio_from_video(file_path, target_sr=sample_rate)

        if waveform is None or len(waveform) < int(sample_rate * 0.5):
            return {"prediction": "NO_AUDIO", "confidence": 0.0, "score": 0.5,
                    "error": "No audio track or too short"}

        vad = EnergyVAD(sample_rate=sample_rate)
        waveform = vad.trim_silence(waveform)

        segments = segment_waveform(waveform, segment_duration=segment_duration, sample_rate=sample_rate)

        scores = []
        with torch.no_grad():
            for seg in segments:
                seg_tensor = seg.unsqueeze(0).to(self.device)
                logit = self.model(seg_tensor).squeeze(-1)
                score = torch.sigmoid(logit).item()
                scores.append(score)

        if not scores:
            return {"prediction": "NO_AUDIO", "confidence": 0.0, "score": 0.5}

        avg_score = sum(scores) / len(scores)
        max_score = max(scores)
        final_score = 0.7 * avg_score + 0.3 * max_score

        prediction = "FAKE" if final_score > 0.5 else "REAL"
        confidence = final_score if prediction == "FAKE" else 1.0 - final_score

        return {
            "prediction": prediction,
            "confidence": round(confidence, 4),
            "score": round(final_score, 4),
            "num_segments": len(scores),
            "segment_scores": [round(s, 4) for s in scores],
        }


class AVSyncInferencePipeline:
    """
    Audio-Visual synchronization inference pipeline.

    Detects whether lip movements are synchronized with audio in a video.
    """

    def __init__(self, config: dict, device: torch.device):
        self.config = config
        self.device = device
        self.model = None
        self.lip_extractor = None
        self._load_model()

    def _load_model(self):
        """Load AV-sync model weights."""
        from deepfake_detector.models.av_sync_model import build_av_sync_model

        sync_weights = PROJECT_ROOT / self.config.get("paths", {}).get("weights_dir", "weights") / "best_av_sync_model.pth"

        try:
            self.model = build_av_sync_model(self.config)
            if sync_weights.exists():
                self.model.load_state_dict(
                    torch.load(sync_weights, map_location=self.device, weights_only=True)
                )
                print(f"Loaded AV-sync model from {sync_weights}")
            else:
                print(f"WARNING: No AV-sync weights at {sync_weights}, using random initialization")
            self.model.to(self.device)
            self.model.eval()
        except Exception as e:
            print(f"WARNING: Could not load AV-sync model: {e}")
            self.model = None

    def predict_file(self, video_path: str) -> dict:
        """
        Predict whether a video has audio-visual synchronization issues.

        Returns dict with prediction (SYNCED/DESYNCED), confidence, and score.
        """
        if self.model is None:
            return {"prediction": "UNKNOWN", "confidence": 0.5, "score": 0.5,
                    "error": "AV-sync model not loaded"}

        from deepfake_detector.data.audio_preprocessing import (
            LipRegionExtractor, extract_audio_from_video, TARGET_SAMPLE_RATE,
        )

        av_cfg = self.config.get("av_sync", {})
        sample_rate = av_cfg.get("sample_rate", TARGET_SAMPLE_RATE)
        lip_frames_count = av_cfg.get("lip_frames", 5)
        fps = av_cfg.get("fps", 25.0)

        audio = extract_audio_from_video(video_path, target_sr=sample_rate)
        if audio is None or len(audio) < int(sample_rate * 0.5):
            return {"prediction": "NO_DATA", "confidence": 0.0, "score": 0.5,
                    "error": "No audio track"}

        if self.lip_extractor is None:
            self.lip_extractor = LipRegionExtractor(lip_size=av_cfg.get("lip_size", 96))

        lip_crops = self.lip_extractor.extract_lip_sequence(
            video_path, num_frames=lip_frames_count * 3, fps=fps,
        )

        if len(lip_crops) < lip_frames_count:
            return {"prediction": "NO_DATA", "confidence": 0.0, "score": 0.5,
                    "error": "Could not extract enough lip frames"}

        audio_per_window = int(sample_rate * lip_frames_count / fps)
        scores = []

        with torch.no_grad():
            num_windows = len(lip_crops) // lip_frames_count
            for w in range(min(num_windows, 5)):
                start_lip = w * lip_frames_count
                lip_window = lip_crops[start_lip : start_lip + lip_frames_count]

                frames_arr = np.stack(lip_window, axis=0).astype(np.float32) / 255.0
                frames_tensor = torch.from_numpy(
                    np.transpose(frames_arr, (3, 0, 1, 2))
                ).unsqueeze(0).to(self.device)

                audio_start = int(w * lip_frames_count / fps * sample_rate)
                audio_end = audio_start + audio_per_window
                if audio_end > len(audio):
                    break

                audio_segment = audio[audio_start:audio_end].unsqueeze(0).to(self.device)

                logit = self.model(frames_tensor, audio_segment).squeeze(-1)
                score = torch.sigmoid(logit).item()
                scores.append(score)

        if not scores:
            return {"prediction": "NO_DATA", "confidence": 0.0, "score": 0.5}

        avg_score = sum(scores) / len(scores)
        prediction = "DESYNCED" if avg_score > 0.5 else "SYNCED"
        confidence = avg_score if prediction == "DESYNCED" else 1.0 - avg_score

        return {
            "prediction": prediction,
            "confidence": round(confidence, 4),
            "score": round(avg_score, 4),
            "num_windows": len(scores),
        }
