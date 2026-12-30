# Face Recognition Model (IBVAP)

[![CI](https://github.com/Pranay-0714/Face-recognition-model/actions/workflows/ci.yml/badge.svg)](https://github.com/Pranay-0714/Face-recognition-model/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)
![OpenCV](https://img.shields.io/badge/OpenCV-YuNet%20%2B%20SFace-green)
![Tests](https://img.shields.io/badge/tests-24%20passing-brightgreen)

A CPU-friendly, real-time face recognition system built as the facial recognition module for the **IBVAP (Intelligent Border Video Analytics Platform)** documented in [`IBVAP(documentation)/IBVAP_project_documentation-1.md`](IBVAP(documentation)/IBVAP_project_documentation-1.md).

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Problem Statement](#2-problem-statement)
3. [Key Features](#3-key-features)
4. [Technology Stack](#4-technology-stack)
5. [System Architecture Diagram](#5-system-architecture-diagram)
6. [How the Recognition Pipeline Works](#6-how-the-recognition-pipeline-works)
7. [Installation Instructions](#7-installation-instructions)
8. [Screenshots and Demo Video](#8-screenshots-and-demo-video)
9. [Performance Benchmarks](#9-performance-benchmarks)
10. [Limitations and Future Scope](#10-limitations-and-future-scope)
11. [Privacy, Consent, Biometric Data & Fairness](#11-privacy-consent-biometric-data--fairness)
12. [Usage Reference & Testing](#usage-reference--testing)

---

## 1. Project Overview

This repository provides a modular, end-to-end **pretrained embedding face recognition engine** (`face_engine/` + `cli.py`) powered by **OpenCV Zoo YuNet** and **SFace** ONNX models, running completely locally on standard CPU hardware with no cloud API calls or heavy deep-learning frameworks.

It replaces the original prototype's fragile Haar Cascade + LBPH approach—which required dozens of raw photos per person and lacked unknown rejection, testing, or metrics—while keeping the hardened legacy baseline in `TRAIL/` for direct side-by-side comparison.

---

## 2. Problem Statement

Conventional CCTV deployments at border outposts, check posts, and restricted facilities rely heavily on continuous manual monitoring by human operators. Dedicated facial recognition hardware is expensive and hard to maintain in remote locations.

An earlier baseline in this repository (`TRAIL/`) exposed key technical gaps:

- **High data burden:** Classical LBPH texture histograms require many raw photos per person and degrade under lighting or pose changes.
- **Weak detection recall:** Haar cascades missed 9 of 25 sample webcam frames (64% detection rate).
- **No reliable open-set rejection:** Hardcoded name lookups risked `KeyError` crashes and lacked principled unknown-face rejection or ambiguity checks.
- **No evaluation or observability:** No automated tests, no CI, no FAR/FRR evaluation, and no FPS/latency profiling.

This project solves those gaps with a clean, testable, 1-shot embedding pipeline designed to layer directly onto existing CCTV/webcam infrastructure.

---

## 3. Key Features

| Feature | Summary |
|---|---|
| **Pretrained face embeddings** | Uses OpenCV Zoo **YuNet** (5-landmark face detection) and **SFace** (128-D L2-normalized deep embeddings) via `cv2.FaceDetectorYN` and `cv2.FaceRecognizerSF`. |
| **1-shot & multi-photo registration** | Enroll an identity from a single photo, a directory of photos, or live webcam capture (`register`, `list`, `remove`) with single-face validation and atomic persistence. |
| **Unknown face rejection** | Rejects unregistered faces below the cosine similarity threshold (default `0.363`) and optionally rejects ambiguous top-1 vs top-2 matches via `--min-margin`. |
| **Multiple face recognition** | Detects, aligns, embeds, and labels every face in a single image or video frame (green = matched, red = `Unknown`), with optional `--landmarks` and `--json` output. |
| **Accuracy evaluation & threshold sweep** | Computes Accuracy, Known ID Rate, Unknown Rejection Rate (TNR), FAR, FRR, Misidentification Rate, Macro Precision/Recall/F1, confusion matrix, and `--sweep` optimal threshold selection. |
| **FPS & latency measurement** | Measures per-stage `detect_ms`, `embed_ms`, `match_ms`, and `total_ms` (`mean`, `p95`, `min`, `max`) plus a live rolling FPS overlay and `cli.py benchmark`. |
| **Clean error handling** | Typed exception hierarchy (`ModelNotFoundError`, `InvalidImageError`, `NoFaceDetectedError`, `MultipleFacesError`, `GalleryError`, `CameraError`), Git LFS pointer checks, and clean CLI exit codes. |
| **Automated testing & CI** | 24 offline/headless `unittest` tests running in GitHub Actions across Python 3.10, 3.11, and 3.12. |

---

## 4. Technology Stack

| Layer | Technology | Purpose |
|---|---|---|
| **Language** | Python `3.10+` | Core application, CLI, and tests |
| **Face Detection** | OpenCV Zoo **YuNet** (`face_detection_yunet_2023mar.onnx`, `0.22 MB`) | Fast CNN face detection + 5 facial landmarks |
| **Face Recognition** | OpenCV Zoo **SFace** (`face_recognition_sface_2021dec.onnx`, `36.9 MB`) | Aligned 128-D deep face embeddings |
| **Computer Vision** | `opencv-contrib-python>=4.8.0` | DNN inference, alignment, video I/O, HUD rendering (and legacy `cv2.face` LBPH) |
| **Numerical Computing** | `numpy>=1.24.0` | L2 normalization, vectorized cosine similarity, statistics |
| **Storage** | Compressed NumPy archive (`data/gallery.npz`, `allow_pickle=False`) | Local-only atomic embedding + metadata store |
| **Testing & CI** | Python `unittest` + GitHub Actions | Headless unit/integration tests and compile checks |

---

## 5. System Architecture Diagram

```mermaid
flowchart LR
    A["Input Source\n(Image / Folder / Webcam / CCTV)"] --> B["YuNet Face Detector\n(ONNX, 5 Landmarks)"]
    B --> C["Landmark Alignment\n& Crop (112x112)"]
    C --> D["SFace Embedder\n(ONNX, 128-D Vector)"]
    D --> E["L2 Normalization"]
    E --> F["FaceGallery Matcher\n(Cosine Similarity)"]
    G[("Local Gallery\ndata/gallery.npz")] --> F
    F -->|"sim ≥ threshold\n& margin ≥ min_margin"| H["Known Identity\n(Green Box + Score)"]
    F -->|"sim < threshold\nor ambiguous"| I["Unknown Rejected\n(Red Box + Reason)"]
    F --> J["LatencyTracker\n(detect / embed / match / FPS)"]
    H --> K["Annotated Output / JSON / HUD"]
    I --> K
    J --> K
```

---

## 6. How the Recognition Pipeline Works

1. **Detection (`YuNet`):** Each BGR frame is processed at native resolution by YuNet, producing bounding boxes `(x, y, w, h)`, confidence scores, and 5 facial landmarks (both eyes, nose tip, both mouth corners). Detections are clamped to frame bounds and sorted left-to-right.
2. **Alignment:** Using the 5 landmarks, `cv2.FaceRecognizerSF.alignCrop` warps each face to a canonical front-facing crop so recognition stays stable under slight head tilt or offset.
3. **Embedding (`SFace`):** SFace maps each aligned face into a 128-dimensional float32 vector, which is L2-normalized to unit length ($\|\mathbf{e}\|_2 = 1$).
4. **Registration (`FaceGallery.register`):** Single-face enrollment enforces one clear face per reference photo (or largest face when `--allow-largest` is passed). Multiple reference photos per identity can be stored without collapsing distinct poses into a single averaged vector.
5. **Matching & Unknown Rejection (`FaceGallery.match`):** For a probe vector $\mathbf{p}$ and each identity's stored matrix $\mathbf{M}_k$, the similarity score is computed via nearest-sample cosine similarity:
   $$s_k = \max_{j} (\mathbf{M}_{k,j} \cdot \mathbf{p})$$
   - If the gallery is empty → `Unknown` (`reason="empty_gallery"`).
   - If $\max_k s_k < \text{threshold}$ (default `0.363`) → `Unknown` (`reason="below_threshold"`).
   - If `--min-margin > 0` and $s_{(1)} - s_{(2)} < \text{min\_margin}$ → `Unknown` (`reason="ambiguous_margin"`).
   - Otherwise → matched identity (`reason="matched"`).
6. **Observability (`LatencyTracker`):** Each stage is timed using `time.perf_counter()`, reporting `detect_ms`, `embed_ms`, `match_ms`, `total_ms`, and rolling FPS.

---

## 7. Installation Instructions

### Prerequisites

- Python **3.10**, **3.11**, or **3.12**
- Internet connection once to download the official OpenCV Zoo ONNX models (~37.1 MB total)

### Windows (PowerShell)

```powershell
git clone https://github.com/Pranay-0714/Face-recognition-model.git
cd Face-recognition-model
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python cli.py download-models
```

### Linux / macOS

```bash
git clone https://github.com/Pranay-0714/Face-recognition-model.git
cd Face-recognition-model
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python cli.py download-models
```

> **Headless / Docker / Server environments:** Install `opencv-contrib-python-headless>=4.8.0` instead of `opencv-contrib-python` when no GUI display server is available.

### One-Click Web UI (Easiest Way to Run)

No CLI flags needed — launch the interactive Streamlit web studio:

- **Windows:** Double-click `run.bat` (auto-downloads models on first run and opens your browser).
- **Any OS:**
  ```bash
  python -m pip install -r requirements-ui.txt
  python -m streamlit run app.py
  ```

The web UI includes tabs for **Recognize** (webcam snapshot or upload, live green/red boxes + latency), **Register** (with consent checkbox + one-click identity/gallery deletion), and **Benchmark** (CPU FPS & p95 latency).

---

## 8. Screenshots and Demo Video

Actual outputs generated by `cli.py recognize --landmarks` on `1280×720` CPU frames:

| Matched Identity (1-Shot Enrollment) | Unknown Face Rejection |
| :---: | :---: |
| ![Matched Identity Output](docs/assets/recognition_demo.jpg) | ![Unknown Face Rejection Output](docs/assets/unknown_rejection_demo.jpg) |
| Green bounding box, 5 cyan facial landmarks, cosine similarity `0.94`, per-stage latency HUD | Red bounding box, rejected as `Unknown (0.00)` when identity is not enrolled |

**Demo video / multi-person capture:**
- *Coming soon:* Add a recorded webcam/multi-person walkthrough GIF or video link here (e.g., `docs/assets/demo.gif` or an unlisted YouTube/Loom link) showing live registration, multi-face recognition, unknown rejection, and the real-time FPS/latency HUD.

---

## 9. Performance Benchmarks

Measured locally on **CPU only** using the 25 sample photos in `TRAIL/Photos/` (`1280×720` JPEG frames):

### Detection & 1-Shot Recognition vs. Legacy Baseline

| Metric | Legacy Haar + LBPH (`TRAIL/`) | YuNet + SFace (`face_engine/`) |
|---|---|---|
| Face detection rate | **16 / 25 (64.0%)** | **25 / 25 (100.0%)** |
| Raw photos needed to enroll | Many (texture histogram) | **1 photo (1-shot)** |
| 1-shot known ID accuracy (24 held-out photos) | N/A | **24 / 24 (100.0%, FRR = 0.000)** |
| Same-person cosine similarity (threshold `0.363`) | N/A | min `0.616` / mean `0.798` / max `1.000` |

### Per-Stage CPU Latency & Throughput (15 runs after warm-up, `1280×720`)

| Pipeline Stage | Mean (ms) | p95 (ms) | Min (ms) | Max (ms) |
|---|---:|---:|---:|---:|
| **Detection (YuNet)** | `30.99` | `33.04` | `28.98` | `33.64` |
| **Alignment + Embedding (SFace)** | `7.88` | `9.20` | `7.07` | `9.73` |
| **Gallery Matching (cosine)** | `0.09` | `0.11` | `0.06` | `0.11` |
| **Total per frame** | **`38.96`** | **`42.14`** | `36.44` | `43.47` |
| **Estimated throughput** | **`25.67 FPS`** | — | — | — |

Reproduce these benchmarks on your own hardware:

```bash
python cli.py benchmark --image TRAIL/Photos/WIN_20260907_22_15_12_Pro.jpg --iterations 30 --report reports/bench.json
```

> **Note:** On the first cold frame after loading ONNX weights, latency is higher (~75–107 ms) due to runtime initialization. `cli.py benchmark` runs a warm-up pass before timing.

---

## 10. Limitations and Future Scope

### Current Limitations

- **Single-identity sample dataset:** `TRAIL/Photos/` contains only one identity, so FAR (False Accept Rate) and cross-identity misidentification are unit-tested synthetically but not yet measured on a diverse multi-person + impostor benchmark.
- **No liveness / anti-spoofing:** Printed photos or phone screens can trigger matches; the pipeline does not yet verify physical presence.
- **Pose, occlusion, and extreme lighting:** Severe profile angles, heavy masks/occlusion, or very low-light CCTV footage reduce detection and similarity scores.
- **Linear matching complexity:** In-memory dot-product matching is sub-millisecond for small/medium galleries (`< 10,000` embeddings) but is not indexed for million-scale search.
- **No built-in video tracking or alerting:** Frames are processed independently without cross-frame identity tracking (e.g., ByteTrack) or RTSP stream ingestion.

### Future Scope

1. **Multi-person & impostor evaluation dataset:** Publish reproducible FAR/FRR/EER curves using a consented or public benchmark dataset (e.g., LFW subset).
2. **Presentation attack detection (anti-spoofing):** Add passive liveness detection before granting access or raising alerts.
3. **RTSP & multi-camera support:** Ingest existing IP/CCTV streams with frame skipping, object tracking, and event deduplication.
4. **Vector index scaling:** Add FAISS/HNSW indexing if galleries grow beyond tens of thousands of identities.
5. **Operator dashboard & audit logging:** Build a lightweight web UI (Streamlit/FastAPI) showing live alerts, confidence history, and human-in-the-loop review controls.

---

## 11. Privacy, Consent, Biometric Data & Fairness

Because facial recognition processes sensitive biometric data, any real-world deployment of this project must follow clear privacy and fairness safeguards:

### Consent & Lawful Use

- **Informed consent required:** Only enroll individuals who have been informed and have explicitly consented (or where a documented legal authorization applies in institutional deployments).
- **Human-in-the-loop decisions:** Treat recognition outputs as **decision-support signals**, never as sole automated grounds for enforcement, denial of access, or adverse actions.

### Biometric Data Storage & Security

- **Minimal storage:** During registration, the `face_engine` pipeline stores only **128-D float32 mathematical embeddings** and basic metadata (`samples`, `updated_at`, `last_source`) in `data/gallery.npz`—**not** raw webcam video or copied images.
- **Local-only processing:** All detection, embedding extraction, and matching run locally on-device with zero cloud uploads or telemetry.
- **Git hygiene:** Runtime galleries (`data/gallery.npz`), downloaded models (`models/*.onnx`), and generated reports (`reports/`) are excluded in `.gitignore`.
- **Important warning:** Facial embeddings are still **biometric identifiers**, not anonymized data or revocable passwords. In production deployments, protect `data/gallery.npz` with OS file permissions, full-disk encryption, encrypted backups, and strict retention policies.
- **Sample photos notice:** `TRAIL/Photos/` contains legacy development images already committed to git history. Replace them with synthetic or consented public benchmark images—and scrub old images from git history—before any external or institutional deployment.

### Data Deletion (Right to Erasure)

- **Remove one identity:**
  ```bash
  python cli.py remove --name "Alice"
  ```
  This atomically rewrites `data/gallery.npz` without that person's embeddings or metadata.
- **Delete the entire biometric gallery:**
  - PowerShell: `Remove-Item data\gallery.npz`
  - Linux / macOS: `rm -f data/gallery.npz`
- Confirm removal via `python cli.py list`. Any backups containing older snapshots of `data/gallery.npz` must also be purged per your retention schedule.

### Demographic Bias & Fairness

- **Known risk:** Pretrained face recognition models (including SFace and similar academic/open-source models) can exhibit unequal error rates (higher FAR or FRR) across **skin tone, age, gender, facial hair, glasses, headwear, and lighting conditions**.
- **Required mitigations before deployment:**
  1. Evaluate `cli.py evaluate --sweep` across a **demographically balanced, consented validation set**—not just aggregate accuracy.
  2. Audit **per-subgroup FAR and FRR**, not overall averages, to catch disparate error rates.
  3. Re-calibrate similarity thresholds (`--threshold`) and ambiguity margins (`--min-margin`) conservatively when false positives carry high impact.
  4. Always keep a **non-biometric fallback workflow** and **human reviewer** for rejected or flagged matches.

---

## Usage Reference & Testing

### Common CLI Commands

```bash
# Register from 1 photo, folder, or live webcam (SPACE=capture, q=quit)
python cli.py register --name "Alice" --input path/to/alice.jpg
python cli.py register --name "Bob" --input path/to/bob_photos/
python cli.py register --name "Alice" --camera 0 --samples 3

# Manage gallery
python cli.py list
python cli.py remove --name "Alice"

# Recognize faces (single image, JSON export, or live webcam with FPS HUD)
python cli.py recognize --image group.jpg --output output/result.jpg --landmarks
python cli.py recognize --image group.jpg --json
python cli.py recognize --camera 0 --threshold 0.363 --min-margin 0.05

# Benchmark CPU latency & FPS
python cli.py benchmark --image path/to/photo.jpg --iterations 30 --report reports/bench.json

# Evaluate open-set accuracy (dataset/<person_name>/*.jpg and dataset/unknown/*.jpg)
python cli.py evaluate --dataset eval_dataset/ --sweep --report reports/eval.json
```

### Legacy Baseline (`TRAIL/`)

```bash
python TRAIL/face_detection.py --no-gui
python TRAIL/face_crop.py --augment
python TRAIL/recog.py --threshold 50
```

### Repository Structure

```text
.
├── .github/workflows/ci.yml      # GitHub Actions CI (syntax check + unit tests)
├── docs/assets/                  # Verified demo screenshots
├── face_engine/                  # Pretrained YuNet + SFace engine
│   ├── exceptions.py             # Custom exception hierarchy
│   ├── models.py                 # OpenCV Zoo ONNX download & validation
│   ├── gallery.py                # Persistent NPZ gallery & unknown rejection
│   ├── metrics.py                # LatencyTracker, StageTimer, rolling FPS
│   ├── pipeline.py               # FaceEngine + multi-face HUD rendering
│   └── evaluate.py               # Open-set evaluation (FAR/FRR/F1/sweep)
├── cli.py                        # Unified CLI
├── TRAIL/                        # Legacy Haar Cascade + LBPH baseline
├── tests/                        # 24 headless unit & integration tests
├── IBVAP(documentation)/         # Problem background & architecture docs
├── .gitignore
├── requirements.txt
└── README.md
```

### Running Tests

All tests run offline and headlessly with Python's standard library:

```bash
python -m compileall -q face_engine cli.py TRAIL tests
python -m unittest discover -s tests -v
```
