"""Management and downloading of OpenCV Zoo pretrained ONNX face models."""

from __future__ import annotations

import shutil
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Dict

from .exceptions import ModelDownloadError, ModelNotFoundError

DEFAULT_MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


@dataclass(frozen=True)
class ModelSpec:
    """Metadata for a downloadable OpenCV Zoo ONNX model."""

    key: str
    filename: str
    url: str
    min_bytes: int
    description: str


MODEL_SPECS: Dict[str, ModelSpec] = {
    "yunet": ModelSpec(
        key="yunet",
        filename="face_detection_yunet_2023mar.onnx",
        url=(
            "https://github.com/opencv/opencv_zoo/raw/main/models/"
            "face_detection_yunet/face_detection_yunet_2023mar.onnx"
        ),
        min_bytes=100_000,
        description="YuNet lightweight face detector with 5 facial landmarks",
    ),
    "sface": ModelSpec(
        key="sface",
        filename="face_recognition_sface_2021dec.onnx",
        url=(
            "https://github.com/opencv/opencv_zoo/raw/main/models/"
            "face_recognition_sface/face_recognition_sface_2021dec.onnx"
        ),
        min_bytes=10_000_000,
        description="SFace 128-D face embedding recognizer (cosine similarity)",
    ),
}


def validate_model_file(path: Path, spec: ModelSpec) -> Path:
    """Ensure a model file exists and is not a truncated or Git LFS pointer file."""
    if not path.is_file():
        raise ModelNotFoundError(
            f"Missing {spec.key} model at {path}. "
            "Run `python cli.py download-models` to fetch pretrained weights."
        )
    size = path.stat().st_size
    if size < spec.min_bytes:
        raise ModelNotFoundError(
            f"Model file {path} looks invalid or incomplete ({size} bytes; "
            f"expected >= {spec.min_bytes} bytes). Re-run `python cli.py download-models --force`."
        )
    return path


def resolve_model_path(key: str, models_dir: Path | str = DEFAULT_MODELS_DIR) -> Path:
    """Return a validated local path for a known model key."""
    if key not in MODEL_SPECS:
        raise ValueError(f"Unknown model key '{key}'. Expected one of: {sorted(MODEL_SPECS)}")
    spec = MODEL_SPECS[key]
    return validate_model_file(Path(models_dir) / spec.filename, spec)


def download_model(
    key: str,
    models_dir: Path | str = DEFAULT_MODELS_DIR,
    *,
    force: bool = False,
    timeout: int = 120,
) -> Path:
    """Download an official OpenCV Zoo ONNX model into models_dir safely."""
    if key not in MODEL_SPECS:
        raise ValueError(f"Unknown model key '{key}'. Expected one of: {sorted(MODEL_SPECS)}")

    spec = MODEL_SPECS[key]
    target_dir = Path(models_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    target_path = target_dir / spec.filename

    if target_path.is_file() and not force:
        try:
            return validate_model_file(target_path, spec)
        except ModelNotFoundError:
            pass  # Re-download if existing file is corrupted or incomplete.

    tmp_path = target_path.with_suffix(target_path.suffix + ".part")
    request = urllib.request.Request(
        spec.url,
        headers={"User-Agent": "face-recognition-model/1.0"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response, tmp_path.open("wb") as out:
            shutil.copyfileobj(response, out)
        validate_model_file(tmp_path, spec)
        tmp_path.replace(target_path)
    except (urllib.error.URLError, TimeoutError, OSError, ModelNotFoundError) as exc:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise ModelDownloadError(
            f"Failed to download {spec.key} from {spec.url}: {exc}"
        ) from exc

    return target_path


def download_all_models(
    models_dir: Path | str = DEFAULT_MODELS_DIR,
    *,
    force: bool = False,
) -> Dict[str, Path]:
    """Download both YuNet and SFace models and return their local paths."""
    return {key: download_model(key, models_dir, force=force) for key in MODEL_SPECS}
