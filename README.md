# PPE Detection — Real-Time Computer Vision Pipeline

A complete, end-to-end computer vision system for detecting Personal Protective Equipment (PPE) compliance using a custom fine-tuned **YOLOv8** model. Built as a self-directed learning project to practice the full pipeline a real-world CV engineering role would require: dataset sourcing, model training/evaluation, backend API deployment, and a live web frontend.

> This project was built independently (not for a paying client) to practice production-style computer vision deployment end to end, based on a real Upwork job description as a practice brief.

---

## Demo

| Image upload | Live webcam | Video file |
|---|---|---|
| Upload any image, get detections drawn on a canvas | Live, continuous detection from your webcam in the browser | Upload an `.mp4`, detections sync to playback |

*(Add your own screenshots/GIFs here — e.g. the helmet-detection construction site result, and the live webcam capture.)*

---

## What this project does

A camera feed, uploaded image, or video file is passed to a fine-tuned YOLOv8 model, which detects whether a person is wearing (or missing) key PPE items — helmet, mask, goggles, gloves — and returns bounding boxes with confidence scores, visualized live in the browser.

---

## Architecture

```
┌─────────────────┐      HTTP POST      ┌──────────────────────┐
│   Browser (JS)   │  ───────────────▶  │   FastAPI Backend     │
│                  │                     │                       │
│  index.html      │   image/video       │  /predict             │
│  webcam.html      │   (multipart)       │  /predict_video       │
│  video.html       │ ◀───────────────   │                       │
│                  │   JSON detections    │  YOLOv8 (ultralytics) │
└─────────────────┘                      └──────────────────────┘

┌───────────────────────────┐
│  webcam.py (standalone)    │   — no server, no browser.
│  OpenCV + YOLO, local only │     Direct camera → inference → display.
└───────────────────────────┘
```

Two independent systems exist in this repo on purpose:
1. **Client–server web app** (`backend/app.py` + `frontend/*.html`) — meant to be deployable, usable by anyone with just a browser.
2. **Standalone local script** (`backend/webcam.py`) — a zero-setup sanity check: no server, no network calls, just OpenCV talking directly to the camera and the model directly in-process. Useful for fast local testing during development.

---

## Dataset

- **Source:** [PPE Detection by Mohamed Traore](https://universe.roboflow.com/mohamed-traore-2ekkp/ppe-detection-l80fg) — Roboflow Universe
- **Size:** 12,879 images (dataset version 4 used for training)
- **License:** CC BY 4.0
- **Classes (8):** `glove`, `goggles`, `helmet`, `mask`, `no_glove`, `no_goggles`, `no_helmet`, `no_mask`

> Note: this dataset does **not** include a `vest` / `no_vest` class. Workers wearing hi-vis vests will not be flagged for vest compliance — this is a known scope limitation, not a model bug (see **Limitations** below).

**Citation:**
```bibtex
@misc{ ppe-detection-l80fg_dataset,
  title = { PPE Detection Dataset },
  author = { Mohamed Traore },
  howpublished = { \url{ https://universe.roboflow.com/mohamed-traore-2ekkp/ppe-detection-l80fg } },
  publisher = { Roboflow },
  year = { 2022 }
}
```

---

## Model training

- **Base model:** YOLOv8n (nano) — pretrained on COCO, fine-tuned on the PPE dataset above
- **Platform:** Kaggle Notebooks, free Tesla T4 x2 GPU
- **Training run:** 49/50 epochs completed (final epoch was lost to an unrelated Kaggle kernel crash — see **Challenges** below; checkpoints from epoch 49 were fully intact and used as final weights)
- **Hyperparameters:** `imgsz=640`, `batch=16`, default YOLOv8 augmentation (mosaic, hsv, flip, etc.)

### Final validation results (on held-out validation split, 2,575 images / 5,121 instances)

| Class | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| **all** | 0.883 | 0.901 | **0.944** | 0.577 |
| glove | 0.881 | 0.906 | 0.948 | 0.508 |
| goggles | 0.888 | 0.942 | 0.967 | 0.598 |
| helmet | 0.913 | 0.951 | 0.971 | 0.598 |
| mask | 0.858 | 0.943 | 0.942 | 0.669 |
| no_glove | 0.878 | 0.822 | 0.903 | 0.449 |
| no_goggles | 0.896 | 0.897 | 0.959 | 0.587 |
| no_helmet | 0.881 | 0.882 | 0.944 | 0.541 |
| no_mask | 0.869 | 0.867 | 0.922 | 0.669 |

**Inference speed:** ~4.8 ms/image (CPU, YOLOv8n) → ~200 FPS theoretical throughput.

---

## API Reference

FastAPI backend, served with `uvicorn`.

### `POST /predict`
Single image detection.

**Request:** `multipart/form-data`, field `file` (image)

**Response:**
```json
{
  "detections": [
    {
      "class_id": 2,
      "class_name": "helmet",
      "confidence": 0.75,
      "bbox_xyxy": [62.6, 24.7, 100.1, 57.8]
    }
  ]
}
```

### `POST /predict_video`
Batch video analysis. Samples every `stride`-th frame (default `stride=2`), runs detection on each, and returns all results in one payload — the original video is played back client-side with detections synced to playback time (the server never re-encodes or returns video).

**Request:** `multipart/form-data`, field `file` (video), optional query param `stride`

**Response:**
```json
{
  "fps": 30,
  "width": 1280,
  "height": 720,
  "stride": 2,
  "frames": [
    { "frame": 0, "detections": [ ... ] },
    { "frame": 2, "detections": [ ... ] }
  ]
}
```

---

## Deployment / running locally

```bash
# 1. Set up environment
python -m venv venv
venv\Scripts\activate            # Windows
pip install fastapi "fastapi[standard]" uvicorn python-multipart ultralytics opencv-python pillow

# 2. Place trained weights
#    models/best.pt   (and optionally models/best.onnx)

# 3. Run the API
cd backend
uvicorn app:app --reload          # http://127.0.0.1:8000
#    interactive docs at /docs

# 4. Open the frontend
#    frontend/index.html   — image upload
#    frontend/webcam.html  — live webcam detection
#    frontend/video.html   — video file processing
#    (open directly in a browser; CORS is open on the backend for local testing)

# 5. (Optional) run the standalone local test script — no server needed
cd backend
python webcam.py     # press 'q' to quit
```

### ONNX export (for portable / framework-agnostic deployment)

```python
from ultralytics import YOLO
model = YOLO("models/best.pt")
model.export(format="onnx")   # → models/best.onnx
```

ONNX export allows the model to be run via `onnxruntime` without requiring the full PyTorch/Ultralytics stack installed — useful for lighter deployment environments. Verified working via:
```bash
yolo predict model=models/best.onnx source=<image> device=cpu
```
(`.pt` file: 6.2 MB → `.onnx` file: 12.2 MB — the size increase is expected, since ONNX must self-describe the full computation graph rather than relying on the framework's own class definitions.)

---

## Challenges faced (and what they taught me)

This section is deliberately included — the failures were as instructive as the successes.

**1. Free-tier GPU quota exhaustion (Colab → Kaggle migration).**
Training on Google Colab's free tier hit a GPU usage limit mid-run (49/50 epochs in), after which the runtime reset and wiped `/content` entirely (Colab's working directory is not persistent across a disconnect). Rather than trying to work around the quota with multiple accounts (explicitly against Colab's ToS), I migrated to Kaggle Notebooks, which offers a separate free weekly GPU allowance and, more importantly, a persistent `/kaggle/working/` directory that survives session interruptions.

**2. Kaggle kernel crash mid-commit.**
A "Save & Run All (Commit)" attempt crashed the kernel. Lesson learned: **checkpoints are saved per-epoch, not just at the end** — the 49 completed epochs' weights (`best.pt`, `last.pt`) were still safely on disk even after the crash, confirmed via direct file inspection rather than assuming the run was a total loss. This also revealed that Kaggle's "Save & Run All" **re-executes the entire notebook from a fresh container**, so a `model.train(...)` call left in a cell will unintentionally retrain from scratch during a commit — the fix was swapping that cell for a weights-loading call once training was done.

**3. Distribution shift — strong validation metrics didn't guarantee real-world robustness.**
Despite a 0.944 mAP50 on the held-out validation set, testing against out-of-domain images (a candid street photo, raw unedited construction footage) surfaced weaker, sometimes outright incorrect detections — e.g. a baseball cap mis-flagged as "mask" at only 40% confidence on a cropped, motion-blurred street photo. This is a textbook case of a model performing well on data that resembles its training distribution, but degrading on visually different real-world input. It reinforced the importance of testing against deliberately *mismatched* data, not just the curated validation split, before trusting a model's reported metrics.

**4. No confidence threshold by default.**
Early versions of the frontend drew every detection the model returned, including noisy 20-30% confidence boxes on video frames. Production systems should filter low-confidence detections before display — this is flagged as a clear next improvement (see **Future work**).

**5. Async/concurrency correctness in the live webcam loop.**
The live detection loop initially had a subtle race condition: clicking "Stop" while a request was still in flight let a stray detection box render *after* the canvas had already been cleared, leaving a frozen "ghost" box on screen. Fixed with a generation-counter (`runId`) pattern — every async checkpoint inside the loop re-validates against the current run ID before proceeding, so a stale, superseded loop iteration can no longer write to the canvas. The same problem, and the same class of fix, shows up in frameworks like React (`useEffect` cleanup) — useful to recognize as a general pattern, not a one-off hack.

---

## Limitations

- **No vest/no-vest class** — the source dataset doesn't include this category; a hi-vis vest will never be flagged, compliant or not.
- **Confidence drops on out-of-distribution imagery** — see Challenge #3 above. Real deployment would need a larger, more visually diverse training set (varied lighting, camera angles, compression artifacts, partial occlusion) to generalize reliably.
- **No confidence threshold filtering yet** — all detections are currently returned/drawn regardless of confidence; a configurable minimum (e.g. 0.5) would reduce visual noise, especially in the video pipeline.
- **Single-person-frame validation only** — metrics reported are on the Roboflow validation split; no independently collected, hand-labeled real-world test set has been evaluated yet.

## Future work

- Confidence thresholding (server-side filter + configurable frontend slider)
- Overlapping label collision handling in the canvas renderer (labels currently overlap when boxes are close together)
- `local/` folder restructure to match standard deliverable naming
- TensorRT export for GPU-accelerated edge deployment
- Expand training data with vest/no-vest labeled images, and more real-world (non-staged) construction site photos to reduce distribution shift

---

## Tech stack

`Python` · `PyTorch` · `Ultralytics YOLOv8` · `FastAPI` · `OpenCV` · `Pillow` · `ONNX / onnxruntime` · `HTML5 Canvas` · `MediaDevices (getUserMedia)` · vanilla `JavaScript`
