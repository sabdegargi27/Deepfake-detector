---
name: deepfake-detection
description: >-
  Guide development of a DeepFake detection system supporting image and video
  inputs. Use when building, training, evaluating, or deploying deepfake
  classifiers, working with face extraction pipelines, video frame analysis,
  temporal modeling, Grad-CAM explainability, or FastAPI/React inference
  layers.
---

# DeepFake Detection Project — Technical Skills Guide

This skill documents all the technical knowledge required to design, build, train, evaluate, and deploy a DeepFake detection system that handles both image and video inputs.

Use this as a roadmap: each section explains **what** you need, **why** it matters for *this* project, and where to dig deeper.

For the full detailed breakdown of every skill area, see [skills-reference.md](skills-reference.md).

---

## Project Architecture Overview

```
Input (image/video)
  → Face Extraction (MTCNN / dlib)
    → Preprocessing & Augmentation
      → Feature Extraction (EfficientNet-B4 backbone)
        → Classification head (image) OR Temporal model (video)
          → Prediction + Grad-CAM heatmap
            → FastAPI endpoint / React UI
```

---

## Skill Areas at a Glance

| # | Skill Area | Why It Matters Here |
|---|-----------|-------------------|
| 1 | **Core Python** | Modular pipeline code, async I/O for API, efficient data loading |
| 2 | **ML Fundamentals** | Binary classification framing, evaluation metric selection |
| 3 | **Deep Learning / CV** | Transfer learning with EfficientNet/ResNet for face-level features |
| 4 | **Image Processing** | Face detection + cropping is the single most impactful preprocessing step |
| 5 | **Video Processing** | Frame extraction, FPS normalization, handling large files |
| 6 | **Temporal Modeling** | LSTM/3D-CNN over frame sequences catches inter-frame artifacts |
| 7 | **Data Engineering** | Dataset splits, class balance, efficient loading of 100K+ images |
| 8 | **Training & Optimization** | BCEWithLogitsLoss, AdamW, LR scheduling, mixed precision |
| 9 | **Evaluation & Debugging** | ROC-AUC, confusion matrices, artifact-overfitting detection |
| 10 | **Explainability** | Grad-CAM heatmaps — non-negotiable for trust and debugging |
| 11 | **Backend / Deployment** | FastAPI inference pipeline, file upload handling |
| 12 | **UI / Demo** | React (Vite) for drag-and-drop demo with visual results |
| 13 | **System Design** | Clean separation of training vs. inference, scalability basics |

---

## Key Technical Decisions

### Model backbone
Use **EfficientNet-B4** pretrained on ImageNet as default. It offers the best accuracy/compute tradeoff for face classification. Fall back to ResNet-50 if debugging or prototyping quickly.

### Face extraction
Use **MTCNN** for face detection and alignment. It handles multiple faces per frame, gives bounding boxes + landmarks, and works well on diverse face angles. Process every frame through face extraction *before* it touches the model.

### Video pipeline
Extract frames at a fixed rate (e.g., 1 frame per 10 original frames), run face extraction on each, then either:
- **Simple**: Average per-frame predictions (fast, decent baseline)
- **Better**: Feed face crops as a sequence to an LSTM/GRU head (captures temporal inconsistencies)

### Explainability
Always generate **Grad-CAM** heatmaps on the final conv layer. This is critical because:
- It reveals whether the model looks at faces vs. background artifacts
- It builds user trust in predictions
- It catches dataset leakage early

### Loss and optimizer
- **BCEWithLogitsLoss** (numerically stable binary cross-entropy)
- **AdamW** with weight decay 1e-4
- **CosineAnnealingLR** or **OneCycleLR** for learning rate scheduling

---

## Development Workflow

### Phase 1: Data Pipeline
1. Organize dataset into `data/{train,val,test}/{real,fake}/`
2. Implement face extraction pipeline using MTCNN
3. Save cropped faces as 224x224 images
4. Build PyTorch Dataset/DataLoader with augmentation

### Phase 2: Image Model
1. Load EfficientNet-B4 with pretrained weights
2. Replace classifier head for binary output
3. Train with frozen backbone (3-5 epochs), then fine-tune all layers
4. Evaluate with ROC-AUC, precision, recall, F1

### Phase 3: Video Extension
1. Build frame extraction pipeline (OpenCV VideoCapture)
2. Run face extraction per frame
3. Implement temporal aggregation (averaging or LSTM)
4. Evaluate on video-level metrics

### Phase 4: Explainability
1. Integrate Grad-CAM on the final conv layer
2. Generate heatmap overlays on input faces
3. Validate model is attending to facial regions

### Phase 5: Deployment
1. Build FastAPI endpoint accepting image/video uploads
2. Wire up inference pipeline (extract → predict → explain)
3. Build React demo UI
4. Return prediction confidence + Grad-CAM visualization

---

## Quick Reference: Key Libraries

| Purpose | Library | Install |
|---------|---------|---------|
| Deep learning | PyTorch + torchvision | `pip install torch torchvision` |
| Face detection | facenet-pytorch (MTCNN) | `pip install facenet-pytorch` |
| Image processing | OpenCV | `pip install opencv-python` |
| Augmentation | albumentations | `pip install albumentations` |
| Explainability | pytorch-grad-cam | `pip install grad-cam` |
| API server | FastAPI + uvicorn | `pip install fastapi uvicorn python-multipart` |
| Demo UI | React (Vite) | `cd frontend && npm install` |
| Metrics | scikit-learn | `pip install scikit-learn` |
| Video I/O | decord (optional, faster) | `pip install decord` |

---

## Common Pitfalls

1. **Training on full frames instead of cropped faces** — the model learns background artifacts, not facial manipulation cues
2. **Not stratifying train/val/test by source video** — frames from the same video leak information across splits
3. **Ignoring class imbalance** — use weighted sampling or adjust loss weights if real/fake ratio is skewed
4. **Skipping Grad-CAM validation** — a model with 95% accuracy that looks at JPEG compression artifacts is useless in production
5. **Processing every video frame** — wasteful; sample at fixed intervals (every 10th or 30th frame)
6. **Using accuracy as the primary metric** — ROC-AUC and F1 are far more informative for this task

---

## Detailed Reference

For in-depth explanations of each skill area with examples, implementation guidance, and tradeoff analysis, see [skills-reference.md](skills-reference.md).
