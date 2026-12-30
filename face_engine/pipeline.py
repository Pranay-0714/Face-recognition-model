"""YuNet + SFace pretrained face detection, embedding, and multi-face recognition pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Protocol, Sequence, Tuple

import cv2
import numpy as np

from .exceptions import (
    InvalidImageError,
    ModelNotFoundError,
    MultipleFacesError,
    NoFaceDetectedError,
)
from .gallery import DEFAULT_THRESHOLD, FaceGallery, MatchResult, l2_normalize
from .metrics import FrameTiming, StageTimer
from .models import DEFAULT_MODELS_DIR, resolve_model_path

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class DetectorProtocol(Protocol):
    def setInputSize(self, size: Tuple[int, int]) -> None: ...
    def detect(self, image: np.ndarray) -> Tuple[int, np.ndarray | None]: ...


class RecognizerProtocol(Protocol):
    def alignCrop(self, image: np.ndarray, face_box: np.ndarray) -> np.ndarray: ...
    def feature(self, aligned_face: np.ndarray) -> np.ndarray: ...


@dataclass(frozen=True)
class DetectedFace:
    """Single face detection returned by YuNet."""

    bbox: Tuple[int, int, int, int]  # (x, y, w, h)
    confidence: float
    landmarks: np.ndarray  # shape (5, 2)
    raw: np.ndarray  # raw 15-element YuNet row for alignCrop


@dataclass(frozen=True)
class RecognitionResult:
    """Combined detection + embedding match result for one face."""

    face: DetectedFace
    match: MatchResult
    embedding: np.ndarray

    def as_dict(self) -> dict:
        return {
            "bbox": list(self.face.bbox),
            "detection_confidence": round(self.face.confidence, 4),
            "match": self.match.as_dict(),
        }


def load_image(image_path: Path | str) -> np.ndarray:
    """Load a BGR image from disk with clean error reporting."""
    path = Path(image_path)
    if not path.is_file():
        raise InvalidImageError(f"Image file not found: {path}")
    image = cv2.imread(str(path))
    if image is None or image.size == 0:
        raise InvalidImageError(f"Failed to decode image file: {path}")
    return image


class FaceEngine:
    """High-level multi-face detection, embedding extraction, and recognition engine."""

    def __init__(
        self,
        detector: DetectorProtocol,
        recognizer: RecognizerProtocol,
    ) -> None:
        self.detector = detector
        self.recognizer = recognizer

    @classmethod
    def from_models(
        cls,
        models_dir: Path | str = DEFAULT_MODELS_DIR,
        *,
        yunet_path: Path | str | None = None,
        sface_path: Path | str | None = None,
        score_threshold: float = 0.85,
        nms_threshold: float = 0.3,
        top_k: int = 5000,
    ) -> "FaceEngine":
        """Create a FaceEngine from OpenCV Zoo YuNet and SFace ONNX model files."""
        det_path = Path(yunet_path) if yunet_path else resolve_model_path("yunet", models_dir)
        rec_path = Path(sface_path) if sface_path else resolve_model_path("sface", models_dir)

        if not det_path.is_file():
            raise ModelNotFoundError(f"YuNet model not found: {det_path}")
        if not rec_path.is_file():
            raise ModelNotFoundError(f"SFace model not found: {rec_path}")

        detector = cv2.FaceDetectorYN.create(
            str(det_path),
            "",
            (320, 320),
            score_threshold,
            nms_threshold,
            top_k,
        )
        recognizer = cv2.FaceRecognizerSF.create(str(rec_path), "")
        return cls(detector=detector, recognizer=recognizer)

    def _validate_frame(self, image: np.ndarray) -> np.ndarray:
        if image is None or not isinstance(image, np.ndarray) or image.size == 0:
            raise InvalidImageError("Input image is empty or invalid.")
        if image.ndim != 3 or image.shape[2] != 3:
            raise InvalidImageError(
                f"Expected a 3-channel BGR image, got shape {image.shape}."
            )
        return image

    def detect(self, image: np.ndarray) -> List[DetectedFace]:
        """Detect all faces in a BGR image and return them sorted left-to-right."""
        frame = self._validate_frame(image)
        h, w = frame.shape[:2]
        self.detector.setInputSize((w, h))
        _, raw_faces = self.detector.detect(frame)

        if raw_faces is None or len(raw_faces) == 0:
            return []

        detections: List[DetectedFace] = []
        for row in raw_faces:
            arr = np.asarray(row, dtype=np.float32).reshape(-1)
            x, y, bw, bh = arr[:4]
            x1 = max(0, int(round(x)))
            y1 = max(0, int(round(y)))
            w_clamped = max(1, min(w - x1, int(round(bw))))
            h_clamped = max(1, min(h - y1, int(round(bh))))
            landmarks = arr[4:14].reshape(5, 2)
            confidence = float(arr[14]) if arr.size >= 15 else 1.0
            detections.append(
                DetectedFace(
                    bbox=(x1, y1, w_clamped, h_clamped),
                    confidence=confidence,
                    landmarks=landmarks,
                    raw=arr,
                )
            )

        detections.sort(key=lambda d: (d.bbox[0], d.bbox[1]))
        return detections

    def extract_embedding(self, image: np.ndarray, face: DetectedFace) -> np.ndarray:
        """Align a detected face using its 5 landmarks and compute an L2-normalized embedding."""
        aligned = self.recognizer.alignCrop(image, face.raw)
        feature = self.recognizer.feature(aligned)
        return l2_normalize(feature)

    def extract_single_embedding(
        self,
        image: np.ndarray,
        *,
        allow_multiple: bool = False,
    ) -> np.ndarray:
        """Extract one embedding for registration; enforces single-face clarity by default."""
        faces = self.detect(image)
        if not faces:
            raise NoFaceDetectedError("No face detected in the provided image.")
        if len(faces) > 1 and not allow_multiple:
            raise MultipleFacesError(
                f"Expected 1 face for registration, but detected {len(faces)}. "
                "Provide a photo with a single person or pass --allow-largest."
            )
        target = max(faces, key=lambda f: f.bbox[2] * f.bbox[3])
        return self.extract_embedding(image, target)

    def recognize(
        self,
        image: np.ndarray,
        gallery: FaceGallery,
        *,
        threshold: float = DEFAULT_THRESHOLD,
        min_margin: float = 0.0,
    ) -> Tuple[List[RecognitionResult], FrameTiming]:
        """Detect, embed, and recognize all faces in an image with per-stage timing."""
        frame = self._validate_frame(image)

        with StageTimer() as detect_timer:
            faces = self.detect(frame)

        embed_ms = 0.0
        match_ms = 0.0
        results: List[RecognitionResult] = []

        for face in faces:
            with StageTimer() as emb_timer:
                embedding = self.extract_embedding(frame, face)
            embed_ms += emb_timer.elapsed_ms

            with StageTimer() as match_timer:
                match = gallery.match(embedding, threshold=threshold, min_margin=min_margin)
            match_ms += match_timer.elapsed_ms

            results.append(RecognitionResult(face=face, match=match, embedding=embedding))

        timing = FrameTiming(
            detect_ms=detect_timer.elapsed_ms,
            embed_ms=embed_ms,
            match_ms=match_ms,
            total_ms=detect_timer.elapsed_ms + embed_ms + match_ms,
        )
        return results, timing


def draw_results(
    frame: np.ndarray,
    results: Sequence[RecognitionResult],
    *,
    fps: float | None = None,
    timing: FrameTiming | None = None,
    draw_landmarks: bool = False,
) -> np.ndarray:
    """Annotate a BGR frame with recognition boxes, confidence scores, and optional HUD."""
    annotated = frame.copy()

    for res in results:
        x, y, w, h = res.face.bbox
        is_known = res.match.is_known
        color = (0, 200, 0) if is_known else (0, 0, 230)
        label = f"{res.match.name} ({res.match.similarity:.2f})"

        cv2.rectangle(annotated, (x, y), (x + w, y + h), color, 2)
        text_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        text_y = max(y - 8, text_size[1] + 6)
        cv2.rectangle(
            annotated,
            (x, text_y - text_size[1] - 6),
            (x + text_size[0] + 6, text_y + 2),
            color,
            cv2.FILLED,
        )
        cv2.putText(
            annotated,
            label,
            (x + 3, text_y - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        if draw_landmarks:
            for lx, ly in res.face.landmarks:
                cv2.circle(annotated, (int(lx), int(ly)), 2, (255, 220, 0), -1)

    hud_parts: List[str] = []
    if fps is not None:
        hud_parts.append(f"FPS: {fps:.1f}")
    if timing is not None:
        hud_parts.append(
            f"Total: {timing.total_ms:.1f}ms "
            f"(det {timing.detect_ms:.1f} / emb {timing.embed_ms:.1f} / mat {timing.match_ms:.1f})"
        )
    hud_parts.append(f"Faces: {len(results)}")

    hud_text = " | ".join(hud_parts)
    cv2.rectangle(annotated, (8, 8), (min(annotated.shape[1] - 8, 16 + len(hud_text) * 8), 36), (20, 20, 20), -1)
    cv2.putText(
        annotated,
        hud_text,
        (14, 27),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (240, 240, 240),
        1,
        cv2.LINE_AA,
    )
    return annotated
