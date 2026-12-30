"""Unit tests for FaceGallery, unknown rejection, persistence, and latency metrics."""

from __future__ import annotations

import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from face_engine.exceptions import GalleryError, IdentityNotFoundError
from face_engine.gallery import UNKNOWN_LABEL, FaceGallery, l2_normalize
from face_engine.metrics import FrameTiming, LatencyTracker, StageTimer


def _unit_vec(*values: float) -> np.ndarray:
    return l2_normalize(np.array(values, dtype=np.float32))


class FaceGalleryTests(unittest.TestCase):
    def test_register_list_and_remove(self) -> None:
        gallery = FaceGallery()
        count = gallery.register("Alice", _unit_vec(1.0, 0.0, 0.0), source="img1.jpg")
        self.assertEqual(count, 1)
        count = gallery.register("Alice", _unit_vec(0.95, 0.05, 0.0), source="img2.jpg")
        self.assertEqual(count, 2)
        gallery.register("Bob", _unit_vec(0.0, 1.0, 0.0))

        self.assertEqual(gallery.identities, ["Alice", "Bob"])
        self.assertEqual(gallery.total_embeddings, 3)

        # Replace existing samples
        replaced = gallery.register("Alice", _unit_vec(1.0, 0.0, 0.0), replace=True)
        self.assertEqual(replaced, 1)

        gallery.remove("Bob")
        self.assertEqual(gallery.identities, ["Alice"])

        with self.assertRaises(IdentityNotFoundError):
            gallery.remove("Charlie")

    def test_invalid_registration_errors(self) -> None:
        gallery = FaceGallery()
        with self.assertRaises(GalleryError):
            gallery.register("   ", _unit_vec(1.0, 0.0))
        with self.assertRaises(GalleryError):
            gallery.register("Unknown", _unit_vec(1.0, 0.0))
        with self.assertRaises(GalleryError):
            gallery.register("Alice", [])
        with self.assertRaises(GalleryError):
            gallery.register("Alice", np.zeros(4, dtype=np.float32))
        with self.assertRaises(GalleryError):
            gallery.register("Alice", np.array([1.0, float("nan"), 0.0], dtype=np.float32))

        gallery.register("Alice", _unit_vec(1.0, 0.0, 0.0))
        with self.assertRaises(GalleryError):
            gallery.register("Bob", _unit_vec(1.0, 0.0))  # dim mismatch

    def test_unknown_face_rejection_and_margin(self) -> None:
        gallery = FaceGallery()
        empty_match = gallery.match(_unit_vec(1.0, 0.0, 0.0))
        self.assertFalse(empty_match.is_known)
        self.assertEqual(empty_match.name, UNKNOWN_LABEL)
        self.assertEqual(empty_match.reason, "empty_gallery")

        gallery.register("Alice", _unit_vec(1.0, 0.0, 0.0))
        gallery.register("Bob", _unit_vec(0.0, 1.0, 0.0))

        # Exact match
        known = gallery.match(_unit_vec(0.99, 0.05, 0.0), threshold=0.5)
        self.assertTrue(known.is_known)
        self.assertEqual(known.name, "Alice")
        self.assertEqual(known.reason, "matched")

        # Orthogonal unknown vector
        unknown = gallery.match(_unit_vec(0.0, 0.0, 1.0), threshold=0.5)
        self.assertFalse(unknown.is_known)
        self.assertEqual(unknown.name, UNKNOWN_LABEL)
        self.assertEqual(unknown.reason, "below_threshold")

        # Ambiguous probe equidistant between Alice and Bob
        ambiguous = gallery.match(_unit_vec(0.7, 0.7, 0.0), threshold=0.5, min_margin=0.1)
        self.assertFalse(ambiguous.is_known)
        self.assertEqual(ambiguous.name, UNKNOWN_LABEL)
        self.assertEqual(ambiguous.reason, "ambiguous_margin")

    def test_save_and_load_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "gallery.npz"
            gallery = FaceGallery()
            gallery.register("Alice", [_unit_vec(1.0, 0.0, 0.0), _unit_vec(0.9, 0.1, 0.0)])
            gallery.register("Bob", _unit_vec(0.0, 1.0, 0.0))
            gallery.save(path)

            loaded = FaceGallery.load(path)
            self.assertEqual(loaded.identities, ["Alice", "Bob"])
            self.assertEqual(loaded.total_embeddings, 3)

            res = loaded.match(_unit_vec(0.0, 0.99, 0.05), threshold=0.5)
            self.assertTrue(res.is_known)
            self.assertEqual(res.name, "Bob")

            # Missing path returns empty gallery cleanly.
            missing = FaceGallery.load(Path(tmp) / "missing.npz")
            self.assertEqual(len(missing), 0)

    def test_load_corrupted_gallery_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad.npz"
            bad.write_bytes(b"not a valid npz file")
            with self.assertRaises(GalleryError):
                FaceGallery.load(bad)


class LatencyMetricsTests(unittest.TestCase):
    def test_tracker_summary_and_fps(self) -> None:
        tracker = LatencyTracker(window_size=5)
        self.assertEqual(tracker.summary()["frames"], 0)

        for ms in (10.0, 20.0, 30.0):
            tracker.record(
                FrameTiming(detect_ms=ms * 0.5, embed_ms=ms * 0.4, match_ms=ms * 0.1, total_ms=ms)
            )
        summary = tracker.summary()
        self.assertEqual(summary["frames"], 3)
        self.assertAlmostEqual(summary["stages"]["total_ms"]["mean_ms"], 20.0, places=2)
        self.assertAlmostEqual(summary["estimated_fps"], 50.0, places=2)

        tracker.tick()
        time.sleep(0.01)
        fps = tracker.tick()
        self.assertGreater(fps, 0.0)

        with StageTimer() as timer:
            time.sleep(0.005)
        self.assertGreaterEqual(timer.elapsed_ms, 0.0)


if __name__ == "__main__":
    unittest.main()
