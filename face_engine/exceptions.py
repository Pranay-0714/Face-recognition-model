"""Custom exception hierarchy for clear, actionable error handling."""

from __future__ import annotations


class FaceEngineError(Exception):
    """Base exception for all face engine errors."""


class ModelNotFoundError(FaceEngineError):
    """Raised when a required ONNX model file is missing or unreadable."""


class ModelDownloadError(FaceEngineError):
    """Raised when downloading or validating a pretrained model fails."""


class InvalidImageError(FaceEngineError):
    """Raised when an image file is missing, unreadable, or empty."""


class NoFaceDetectedError(FaceEngineError):
    """Raised when an image expected to contain a face has none."""


class MultipleFacesError(FaceEngineError):
    """Raised when single-face enrollment encounters multiple faces."""


class GalleryError(FaceEngineError):
    """Raised for invalid or corrupted face gallery operations."""


class IdentityNotFoundError(GalleryError):
    """Raised when removing or querying an identity absent from the gallery."""


class CameraError(FaceEngineError):
    """Raised when a webcam or video stream cannot be opened or read."""
