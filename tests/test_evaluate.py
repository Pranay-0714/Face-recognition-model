"""Unit tests for open-set recognition accuracy evaluation and threshold sweeping."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from face_engine.evaluate import EvaluationSample, evaluate_embeddings, sweep_thresholds
from face_engine.gallery import UNKNOWN_LABEL, FaceGallery, l2_normalize


def _vec(*values: float) -> np.ndarray:
    return l2_normalize(np.array(values, dtype=np.float32))


class EvaluationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.gallery = FaceGallery()
        self.gallery.register("Alice", _vec(1.0, 0.0, 0.0, 0.0))
        self.gallery.register("Bob", _vec(0.0, 1.0, 0.0, 0.0))

    def test_perfect_separation_metrics(self) -> None:
        samples = [
            EvaluationSample("Alice", _vec(0.98, 0.05, 0.0, 0.0)),
            EvaluationSample("Bob", _vec(0.02, 0.99, 0.0, 0.0)),
            EvaluationSample(UNKNOWN_LABEL, _vec(0.0, 0.0, 1.0, 0.0)),
            EvaluationSample("Charlie", _vec(0.0, 0.0, 0.0, 1.0)),  # Unregistered -> Unknown
        ]
        report = evaluate_embeddings(self.gallery, samples, threshold=0.5)
        self.assertEqual(report.total_samples, 4)
        self.assertEqual(report.known_samples, 2)
        self.assertEqual(report.unknown_samples, 2)
        self.assertAlmostEqual(report.accuracy, 1.0)
        self.assertAlmostEqual(report.known_identification_rate, 1.0)
        self.assertAlmostEqual(report.unknown_rejection_rate, 1.0)
        self.assertAlmostEqual(report.far, 0.0)
        self.assertAlmostEqual(report.frr, 0.0)
        self.assertAlmostEqual(report.macro_f1, 1.0)

    def test_far_and_frr_calculation(self) -> None:
        samples = [
            EvaluationSample("Alice", _vec(0.4, 0.0, 0.9, 0.0)),  # sim ~0.406 -> FRR at 0.5
            EvaluationSample("Bob", _vec(0.0, 0.99, 0.1, 0.0)),  # matched
            EvaluationSample(UNKNOWN_LABEL, _vec(0.6, 0.0, 0.8, 0.0)),  # sim 0.6 -> FAR at 0.5
            EvaluationSample(UNKNOWN_LABEL, _vec(0.0, 0.0, 1.0, 0.0)),  # rejected
        ]
        report = evaluate_embeddings(self.gallery, samples, threshold=0.5)
        self.assertAlmostEqual(report.frr, 0.5)
        self.assertAlmostEqual(report.far, 0.5)
        self.assertAlmostEqual(report.accuracy, 0.5)

    def test_threshold_sweep_selects_best_point(self) -> None:
        samples = [
            EvaluationSample("Alice", _vec(0.9, 0.0, 0.43, 0.0)),  # sim ~0.90
            EvaluationSample("Bob", _vec(0.0, 0.9, 0.43, 0.0)),  # sim ~0.90
            EvaluationSample(UNKNOWN_LABEL, _vec(0.35, 0.0, 0.93, 0.0)),  # sim ~0.35
        ]
        reports, best = sweep_thresholds(self.gallery, samples, thresholds=[0.2, 0.5, 0.99])
        self.assertEqual(len(reports), 3)
        self.assertEqual(best.threshold, 0.5)
        self.assertAlmostEqual(best.macro_f1, 1.0)

    def test_empty_samples_raises(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_embeddings(self.gallery, [])


if __name__ == "__main__":
    unittest.main()
