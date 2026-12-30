"""Headless unit tests for FaceEngine (multi-face, registration errors, CLI, drawing)."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import cli
from face_engine.exceptions import (
    InvalidImageError,
    ModelNotFoundError,
    MultipleFacesError,
    NoFaceDetectedError,
)
from face_engine.gallery import UNKNOWN_LABEL, FaceGallery, l2_normalize
from face_engine.models import MODEL_SPECS, validate_model_file
from face_engine.pipeline import FaceEngine, draw_results


class _FakeDetector:
    def __init__(self, rows: np.ndarray | None) -> None:
        self._rows = rows
        self.last_size: Tuple[int, int] | None = None

    def setInputSize(self, size: Tuple[int, int]) -> None:
        self.last_size = size

    def detect(self, image: np.ndarray) -> Tuple[int, np.ndarray | None]:
        if self._rows is None:
            return 1, None
        return 1, self._rows


class _FakeRecognizer:
    def __init__(self, embeddings_by_x: Dict[int, np.ndarray]) -> None:
        self._embeddings_by_x = embeddings_by_x

    def alignCrop(self, image: np.ndarray, face_box: np.ndarray) -> np.ndarray:
        x = int(round(float(face_box[0])))
        crop = np.zeros((112, 112, 3), dtype=np.uint8)
        crop[0, 0, 0] = x % 256
        return crop

    def feature(self, aligned_face: np.ndarray) -> np.ndarray:
        key = int(aligned_face[0, 0, 0])
        return self._embeddings_by_x[key]


def _fake_row(x: int, y: int, w: int, h: int, score: float = 0.95) -> np.ndarray:
    row = np.zeros(15, dtype=np.float32)
    row[0:4] = [x, y, w, h]
    row[4:14] = [x + 10, y + 10, x + 20, y + 10, x + 15, y + 20, x + 10, y + 30, x + 20, y + 30]
    row[14] = score
    return row


class FaceEngineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.frame = np.zeros((240, 320, 3), dtype=np.uint8)
        self.alice_emb = l2_normalize(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))
        self.bob_emb = l2_normalize(np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32))
        self.unknown_emb = l2_normalize(np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32))

        self.gallery = FaceGallery()
        self.gallery.register("Alice", self.alice_emb)
        self.gallery.register("Bob", self.bob_emb)

    def test_multi_face_recognition_with_unknown_rejection(self) -> None:
        rows = np.stack(
            [
                _fake_row(180, 40, 60, 60),
                _fake_row(20, 40, 60, 60),
                _fake_row(100, 40, 60, 60),
            ],
            axis=0,
        )
        engine = FaceEngine(
            detector=_FakeDetector(rows),
            recognizer=_FakeRecognizer(
                {20: self.alice_emb, 100: self.unknown_emb, 180: self.bob_emb}
            ),
        )

        results, timing = engine.recognize(self.frame, self.gallery, threshold=0.5)
        self.assertEqual(len(results), 3)
        # Sorted left-to-right by x coordinate.
        self.assertEqual([r.match.name for r in results], ["Alice", UNKNOWN_LABEL, "Bob"])
        self.assertEqual([r.match.is_known for r in results], [True, False, True])
        self.assertGreaterEqual(timing.total_ms, 0.0)

        annotated = draw_results(self.frame, results, fps=30.0, timing=timing, draw_landmarks=True)
        self.assertEqual(annotated.shape, self.frame.shape)

    def test_extract_single_embedding_errors(self) -> None:
        no_face_engine = FaceEngine(_FakeDetector(None), _FakeRecognizer({}))
        with self.assertRaises(NoFaceDetectedError):
            no_face_engine.extract_single_embedding(self.frame)

        two_faces = np.stack([_fake_row(10, 10, 40, 40), _fake_row(100, 10, 80, 80)], axis=0)
        multi_engine = FaceEngine(
            _FakeDetector(two_faces),
            _FakeRecognizer({10: self.alice_emb, 100: self.bob_emb}),
        )
        with self.assertRaises(MultipleFacesError):
            multi_engine.extract_single_embedding(self.frame, allow_multiple=False)

        # allow_multiple selects the largest face (x=100, 80x80 -> Bob)
        emb = multi_engine.extract_single_embedding(self.frame, allow_multiple=True)
        self.assertTrue(np.allclose(emb, self.bob_emb))

    def test_invalid_frame_raises(self) -> None:
        engine = FaceEngine(_FakeDetector(None), _FakeRecognizer({}))
        with self.assertRaises(InvalidImageError):
            engine.detect(np.zeros((0, 0, 3), dtype=np.uint8))
        with self.assertRaises(InvalidImageError):
            engine.detect(np.zeros((100, 100), dtype=np.uint8))

    def test_model_validation_catches_lfs_pointer(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pointer = Path(tmp) / "fake.onnx"
            pointer.write_text("version https://git-lfs.github.com/spec/v1\n", encoding="utf-8")
            with self.assertRaises(ModelNotFoundError):
                validate_model_file(pointer, MODEL_SPECS["yunet"])

    def test_cli_list_and_error_exit_code(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            gallery_path = Path(tmp) / "gallery.npz"
            exit_code = cli.main(["list", "--gallery", str(gallery_path)])
            self.assertEqual(exit_code, 0)

            # Removing non-existent identity exits cleanly with code 1.
            err_code = cli.main(["remove", "--name", "Ghost", "--gallery", str(gallery_path)])
            self.assertEqual(err_code, 1)


if __name__ == "__main__":
    unittest.main()
