# How to Run the DeepFake Detector

## Prerequisites

- Python 3.10 or higher
- pip (comes with Python)
- Node.js 18+ and npm (for the React frontend)
- ffmpeg (required for audio/video processing — install via `brew install ffmpeg` on Mac, `sudo apt install ffmpeg` on Linux, or download from https://ffmpeg.org on Windows)

## Steps

1. **Extract the zip** and open a terminal inside the `DeepFakeDetector` folder.

2. **Create a virtual environment:**
   ```bash
   python -m venv venv
   ```

3. **Activate the virtual environment:**
   ```bash
   # Mac / Linux
   source venv/bin/activate

   # Windows
   venv\Scripts\activate
   ```

4. **Install Python dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

5. **Start the API backend:**
   ```bash
   uvicorn deepfake_detector.api.main:app --reload --port 8000
   ```

6. **Open a second terminal** (keep the API running) and start the React frontend:
   ```bash
   cd frontend
   npm install   # first time only
   npm run dev
   ```

7. **Open the UI** in your browser at http://localhost:5173

8. **Upload an image, video, or audio file** — the system will analyse the input and classify it as real or fake.
   - **Images:** face detection → classification → Grad-CAM heatmap
   - **Videos:** visual frame analysis + audio deepfake detection + AV-sync check → fused score
   - **Audio:** Wav2Vec2-based voice-authenticity classification

## Notes

- Pre-trained model weights are included in `weights/` — no training needed:
  - `best_model.pth` — visual (image/video) deepfake classifier
  - `best_audio_model.pth` — audio deepfake classifier
- First run may take a minute while PyTorch downloads the EfficientNet-B4 base architecture.
- API docs (Swagger UI) are available at http://localhost:8000/docs
- Works on Mac (Apple Silicon / Intel), Linux, and Windows.
