# Face Recognition Model

[![CI](https://github.com/Pranay-0714/Face-recognition-model/actions/workflows/ci.yml/badge.svg)](https://github.com/Pranay-0714/Face-recognition-model/actions/workflows/ci.yml)

An OpenCV-based face recognition platform built for the **IBVAP (Intelligent Border Video Analytics Platform)** documented in [`IBVAP(documentation)/IBVAP_project_documentation-1.md`](IBVAP(documentation)/IBVAP_project_documentation-1.md).

The repository provides:
1. A **modern pretrained embedding engine** (`face_engine/` + `cli.py`) powered by OpenCV Zoo **YuNet** (5-landmark detector) and **SFace** (128-D L2-normalized embeddings) — supporting **1-shot registration**, **multi-face recognition**, **unknown-face rejection**, **accuracy evaluation**, and **FPS/latency profiling**.
2. The original **Haar Cascade + LBPH baseline** (`TRAIL/`) preserved and hardened for side-by-side comparison.

## Key Features

| Feature | Implementation |
|---|---|
| **Pretrained face embeddings** | OpenCV Zoo **YuNet** (detection + 5 landmarks for alignment) + **SFace** (128-D L2-normalized embeddings) via `cv2.FaceDetectorYN` / `cv2.FaceRecognizerSF` |
| **Unknown face rejection** | Cosine similarity threshold (default `0.363`, SFace standard) plus optional `--min-margin` ambiguity check between top-1 and top-2 matches |
| **Face registration system** | Persistent NPZ embedding gallery (`register`, `list`, `remove`) supporting single images, folders, or interactive webcam capture with `--replace` and single-face checks |
| **Multiple face recognition** | Detects, aligns, embeds, and labels every face in a single image or live frame (green = known, red = unknown) |
| **Recognition accuracy evaluation** | Open-set evaluation (`cli.py evaluate`) reporting Accuracy, Known ID Rate, Unknown Rejection Rate, FAR, FRR, Misidentification Rate, Macro Precision/Recall/F1, confusion matrix, and `--sweep` threshold optimization |
| **FPS & latency measurement** | Per-stage `detect_ms`, `embed_ms`, `match_ms`, and `total_ms` (mean/p95/min/max) + rolling FPS HUD overlay and `cli.py benchmark` |
| **Unit tests & CI** | 24 headless `unittest` tests (no webcam or model download required) run in GitHub Actions across Python 3.10–3.12 |
| **Clean error handling** | Custom exception hierarchy (`FaceEngineError`, `ModelNotFoundError`, `NoFaceDetectedError`, `MultipleFacesError`, `GalleryError`, `CameraError`), LFS-pointer validation, atomic gallery saves, and clean CLI exit codes |

## Measured Comparison vs. Legacy Baseline

Measured on the 25 sample photos in `TRAIL/Photos/` (`1280×720`, CPU-only):

| Metric | Legacy Haar + LBPH (`TRAIL/`) | YuNet + SFace (`face_engine/`) |
|---|---|---|
| Face detection rate | **16 / 25 (64%)** | **25 / 25 (100%)** |
| Raw photos needed to enroll | Many (texture histogram) | **1 photo (1-shot)** |
| 1-shot known ID accuracy (24 held-out photos) | N/A | **24 / 24 (100%, FRR = 0.00)** |
| Same-person cosine similarity | N/A | `min 0.616` / `mean 0.798` / `max 1.000` |
| CPU latency (1280×720, mean of 15 runs) | Not measured | **39.0 ms** (`det 31.0`, `emb 7.9`, `match 0.09`) |
| Estimated throughput | Not measured | **~25.7 FPS** |

> **Honest note on FAR:** `TRAIL/Photos/` contains only one identity, so the sample evaluation above measures known-face detection and FRR. Add multi-person folders and an `unknown/` folder and run `cli.py evaluate --sweep` to measure FAR and unknown rejection on your own dataset.

## Architecture

```text
Image / Video Frame
        │
        ▼
  YuNet Detector (ONNX) ──► bounding boxes + 5 facial landmarks
        │
        ▼
  SFace Align & Embed (ONNX) ──► 128-D L2-normalized embedding
        │
        ▼
  FaceGallery (cosine similarity + threshold + optional margin)
        │
        ├── score ≥ threshold ──► Matched Identity (green box)
        └── score < threshold ──► "Unknown" (red box)
```

## Repository Structure

```text
.
├── .github/workflows/ci.yml      # GitHub Actions CI (syntax check + unit tests)
├── face_engine/                  # Pretrained YuNet + SFace engine
│   ├── exceptions.py             # Custom exception hierarchy
│   ├── models.py                 # OpenCV Zoo ONNX download & validation
│   ├── gallery.py                # Persistent NPZ embedding gallery & unknown rejection
│   ├── metrics.py                # LatencyTracker, StageTimer, rolling FPS
│   ├── pipeline.py               # FaceEngine + multi-face drawing HUD
│   └── evaluate.py               # Open-set evaluation (FAR/FRR/F1/sweep)
├── cli.py                        # Unified CLI for all workflows
├── TRAIL/                        # Legacy Haar Cascade + LBPH baseline
│   ├── Photos/                   # Sample photos
│   ├── face_detection.py
│   ├── face_crop.py
│   ├── recog.py
│   ├── haarcascade_frontalface_default.xml
│   └── trained.yml
├── tests/
│   ├── test_engine.py
│   ├── test_evaluate.py
│   ├── test_face_pipeline.py
│   └── test_gallery_and_metrics.py
├── IBVAP(documentation)/         # Project problem statement & docs
├── .gitignore
├── requirements.txt
└── README.md
```

## Setup

```bash
python -m pip install -r requirements.txt
```

Download the official OpenCV Zoo ONNX weights (cached in `models/`, gitignored):

```bash
python cli.py download-models
```

- `face_detection_yunet_2023mar.onnx` (~0.22 MB)
- `face_recognition_sface_2021dec.onnx` (~36.9 MB)

> **Headless / server environments:** Install `opencv-contrib-python-headless` instead of `opencv-contrib-python` when no display server is available.

## Quickstart (YuNet + SFace Engine)

### Register a face (1-shot, folder, or webcam)

```bash
# Single photo
python cli.py register --name "Alice" --input path/to/alice.jpg

# Folder of photos
python cli.py register --name "Bob" --input path/to/bob_photos/

# Interactive webcam capture (SPACE to capture, q to quit)
python cli.py register --name "Alice" --camera 0 --samples 3

# List / remove identities
python cli.py list
python cli.py remove --name "Alice"
```

### Recognize multiple faces (image or live webcam)

```bash
# Single image (prints per-face results + latency breakdown)
python cli.py recognize --image group.jpg --output output/result.jpg --landmarks

# JSON output for automation / backend integration
python cli.py recognize --image group.jpg --json

# Live webcam with FPS and per-stage latency HUD
python cli.py recognize --camera 0 --threshold 0.363 --min-margin 0.05
```

### Benchmark FPS & latency

```bash
python cli.py benchmark --image path/to/photo.jpg --iterations 30 --report reports/bench.json
```

### Evaluate accuracy & sweep thresholds

Organize a held-out dataset as `eval_dataset/<person_name>/*.jpg`, placing impostor/unregistered faces inside `eval_dataset/unknown/*.jpg`:

```bash
python cli.py evaluate --dataset eval_dataset/ --sweep --report reports/eval.json
```

## Legacy Baseline (`TRAIL/`)

The original Haar Cascade + LBPH scripts remain runnable for comparison:

```bash
python TRAIL/face_detection.py --no-gui
python TRAIL/face_crop.py --augment
python TRAIL/recog.py --threshold 50
```

## Running Tests

All tests run offline and headlessly using Python's standard `unittest`:

```bash
python -m compileall -q face_engine cli.py TRAIL tests
python -m unittest discover -s tests -v
```

## Contributing

Keep changes focused with small, descriptive commits. Pull requests should pass the `CI` workflow.
