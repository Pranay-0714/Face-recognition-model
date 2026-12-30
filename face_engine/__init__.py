"""Pretrained OpenCV YuNet + SFace face recognition engine."""

from .evaluate import (
    EvaluationReport,
    EvaluationSample,
    collect_labeled_embeddings,
    evaluate_embeddings,
    sweep_thresholds,
)
from .exceptions import (
    CameraError,
    FaceEngineError,
    GalleryError,
    IdentityNotFoundError,
    InvalidImageError,
    ModelDownloadError,
    ModelNotFoundError,
    MultipleFacesError,
    NoFaceDetectedError,
)
from .gallery import DEFAULT_GALLERY_PATH, DEFAULT_THRESHOLD, UNKNOWN_LABEL, FaceGallery, MatchResult
from .metrics import FrameTiming, LatencyTracker, StageSummary, StageTimer
from .models import DEFAULT_MODELS_DIR, MODEL_SPECS, download_all_models, download_model, resolve_model_path
from .pipeline import DetectedFace, FaceEngine, RecognitionResult, draw_results, load_image

__all__ = [
    "CameraError",
    "DEFAULT_GALLERY_PATH",
    "DEFAULT_MODELS_DIR",
    "DEFAULT_THRESHOLD",
    "DetectedFace",
    "EvaluationReport",
    "EvaluationSample",
    "FaceEngine",
    "FaceEngineError",
    "FaceGallery",
    "FrameTiming",
    "GalleryError",
    "IdentityNotFoundError",
    "InvalidImageError",
    "LatencyTracker",
    "MODEL_SPECS",
    "MatchResult",
    "ModelDownloadError",
    "ModelNotFoundError",
    "MultipleFacesError",
    "NoFaceDetectedError",
    "RecognitionResult",
    "StageSummary",
    "StageTimer",
    "UNKNOWN_LABEL",
    "collect_labeled_embeddings",
    "download_all_models",
    "download_model",
    "draw_results",
    "evaluate_embeddings",
    "load_image",
    "resolve_model_path",
    "sweep_thresholds",
]
