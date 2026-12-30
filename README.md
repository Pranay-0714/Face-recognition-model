# Face Recognition Model

[![CI](https://github.com/Pranay-0714/Face-recognition-model/actions/workflows/ci.yml/badge.svg)](https://github.com/Pranay-0714/Face-recognition-model/actions/workflows/ci.yml)

An OpenCV-based face detection and recognition baseline built as a starting point for the **IBVAP (Intelligent Border Video Analytics Platform)** documented in [`IBVAP(documentation)/IBVAP_project_documentation-1.md`](IBVAP(documentation)/IBVAP_project_documentation-1.md).

It uses Haar cascades for face detection and OpenCV's **LBPH (Local Binary Patterns Histograms)** recognizer for identity matching, with support for multi-person datasets, histogram equalization, and optional data augmentation to reduce the number of raw photos needed per person.

## Features

- **Cross-platform scripts**: Uses `pathlib.Path` relative to the script location so commands work from any directory on Windows, Linux, or macOS.
- **Single-image face detection** (`TRAIL/face_detection.py`): CLI flags for custom input image, cascade, output file, and `--no-gui` headless runs.
- **Multi-person & flat dataset training** (`TRAIL/face_crop.py`):
  - Supports both the original flat layout (`TRAIL/Photos/*.jpg`) and per-person folders (`TRAIL/Photos/<person_name>/*.jpg`).
  - Resizes and histogram-equalizes face crops (`200x200`) for more consistent matching across lighting and distance.
  - Saves a `labels.json` mapping alongside `trained.yml` instead of hardcoding identities.
  - Optional `--augment` flag generates horizontal flips, brightness/contrast shifts, and slight rotations so fewer raw photos are required per person.
- **Safer real-time recognition** (`TRAIL/recog.py`): Validates camera/model availability, loads `labels.json`, guards against unknown labels (no `KeyError`), and supports configurable confidence thresholds via CLI.
- **Automated testing & CI**: Headless unit and integration tests (`tests/test_face_pipeline.py`) run across Python 3.10–3.12 via GitHub Actions.

## Repository Structure

```text
.
├── .github/workflows/ci.yml      # GitHub Actions CI (syntax check + unit tests)
├── IBVAP(documentation)/         # Project architecture and problem statement docs
├── TRAIL/
│   ├── Photos/                   # Sample reference photos
│   ├── face_detection.py         # Detect faces in a single image
│   ├── face_crop.py              # Train LBPH recognizer and write labels.json
│   ├── recog.py                  # Live webcam recognition
│   ├── haarcascade_frontalface_default.xml
│   └── trained.yml               # Pre-trained sample model
├── tests/
│   └── test_face_pipeline.py     # Headless unit and integration tests
├── .gitignore
├── requirements.txt
└── README.md
```

## Setup

Install dependencies (requires `opencv-contrib-python` for `cv2.face`, not plain `opencv-python`):

```bash
python -m pip install -r requirements.txt
```

> **Note (headless / server environments):** Use `opencv-contrib-python-headless` instead of `opencv-contrib-python` when no display server is available.

## Usage

### 1. Detect faces in a single image

```bash
python TRAIL/face_detection.py
```

Headless run saving an annotated output image:

```bash
python TRAIL/face_detection.py --image TRAIL/Photos/WIN_20260907_22_15_10_Pro.jpg --output output/detected.jpg --no-gui
```

### 2. Organize photos and train the model

**Option A — Multi-person layout (recommended):**

```text
TRAIL/Photos/
├── alice/
│   ├── img1.jpg
│   └── img2.jpg
└── bob/
    ├── img1.jpg
    └── img2.jpg
```

**Option B — Flat layout (single identity, backwards compatible):**

```text
TRAIL/Photos/*.jpg
```

Train with normalized crops and optional augmentation (recommended when you only have 3–5 photos per person):

```bash
python TRAIL/face_crop.py --augment
```

Custom paths:

```bash
python TRAIL/face_crop.py --photos path/to/photos --output path/to/trained.yml --labels path/to/labels.json --augment
```

> **Note:** The pre-existing `TRAIL/trained.yml` was generated before crop resizing/equalization were added. Re-run `python TRAIL/face_crop.py` to regenerate `trained.yml` and `labels.json` before running `recog.py`.

### 3. Run live webcam recognition

```bash
python TRAIL/recog.py --threshold 50
```

Press `q` to quit. Lower `--threshold` values are stricter; faces above the threshold are labeled `Unknown`.

## Running Tests

The test suite runs headlessly without a webcam or GUI using Python's built-in `unittest`:

```bash
python -m compileall -q TRAIL tests
python -m unittest discover -s tests -v
```

## Current Limitations & Roadmap

This repository is intentionally kept as a clean, testable **classical baseline** (Haar Cascade + LBPH) before introducing heavier deep-learning components:

- **Why LBPH benefits from multiple photos per person:** LBPH compares local texture histograms rather than semantic facial geometry. Even with `--augment`, it is sensitive to large pose changes, occlusions, and dramatic lighting shifts.
- **Next milestone (planned):** Replace Haar + LBPH with a pretrained embedding pipeline (for example, OpenCV YuNet + SFace, InsightFace/ArcFace, or FaceNet) to support **1-shot recognition** from a single clear reference photo per person.
- **Data hygiene:** Move personal sample photos out of git history or into a synthetic/public benchmark dataset before scaling.
- **Evaluation:** Add a held-out validation split and track false accept / false reject rates (FAR/FRR) before tuning thresholds for deployment.

## Contributing

Keep changes focused and make small, descriptive commits (for example, separate commits for bug fixes, tests, CI, and docs). Pull requests should pass the `CI` workflow.
