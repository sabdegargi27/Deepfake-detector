"""
FastAPI backend for deepfake detection.

Supports image, video, and audio inputs:
  - /predict: auto-detects file type and routes to appropriate pipeline
  - Returns prediction, confidence, modality scores, and Grad-CAM heatmap

Usage:
    uvicorn deepfake_detector.api.main:app --reload --port 8000
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from deepfake_detector.api.inference import InferencePipeline

pipeline: InferencePipeline = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global pipeline
    print("Loading models...")
    pipeline = InferencePipeline()
    print("Models loaded and ready.")
    yield
    print("Shutting down.")


app = FastAPI(
    title="DeepFake Detector API",
    description="Upload an image, video, or audio file to detect deepfakes. "
                "Supports multi-modal analysis with visual, audio, and AV-sync detection.",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

IMAGE_TYPES = {"image/jpeg", "image/png", "image/webp", "image/bmp", "image/jpg"}
VIDEO_TYPES = {"video/mp4", "video/avi", "video/quicktime", "video/x-msvideo", "video/x-matroska"}
AUDIO_TYPES = {
    "audio/wav", "audio/x-wav", "audio/wave",
    "audio/mpeg", "audio/mp3",
    "audio/flac", "audio/x-flac",
    "audio/ogg", "audio/vorbis",
    "audio/aac", "audio/m4a", "audio/x-m4a", "audio/mp4",
}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """
    Upload an image, video, or audio file for deepfake detection.

    Returns:
        - prediction: "REAL", "FAKE", or "UNKNOWN"
        - confidence: float between 0 and 1
        - gradcam_base64: base64-encoded PNG heatmap overlay (images/videos only)
        - modality_scores: per-modality breakdown (videos with audio)
    """
    content_type = file.content_type or ""
    contents = await file.read()

    if len(contents) > pipeline.max_upload_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"File too large. Maximum size: {pipeline.config['inference']['max_upload_size_mb']}MB",
        )

    if content_type in IMAGE_TYPES or _is_image_extension(file.filename):
        result = pipeline.predict_image_bytes(contents)
    elif content_type in VIDEO_TYPES or _is_video_extension(file.filename):
        result = pipeline.predict_video_bytes(contents)
    elif content_type in AUDIO_TYPES or _is_audio_extension(file.filename):
        result = pipeline.predict_audio_bytes(contents, filename=file.filename)
    else:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {content_type}. "
                   f"Upload an image (jpg/png), video (mp4/avi), or audio (wav/mp3/flac).",
        )

    return JSONResponse(content=result)


@app.get("/health")
async def health():
    """Health check endpoint."""
    return {
        "status": "ok",
        "model_loaded": pipeline is not None,
        "modalities": ["image", "video", "audio", "av_sync"],
    }


def _is_image_extension(filename: str) -> bool:
    if not filename:
        return False
    return filename.lower().endswith((".jpg", ".jpeg", ".png", ".webp", ".bmp"))


def _is_video_extension(filename: str) -> bool:
    if not filename:
        return False
    return filename.lower().endswith((".mp4", ".avi", ".mov", ".mkv", ".wmv"))


def _is_audio_extension(filename: str) -> bool:
    if not filename:
        return False
    return filename.lower().endswith((".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac"))
