"""Open-set recognition accuracy evaluation and threshold sweeping."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

from .exceptions import FaceEngineError
from .gallery import DEFAULT_THRESHOLD, UNKNOWN_LABEL, FaceGallery
from .pipeline import IMAGE_EXTENSIONS, FaceEngine, load_image


@dataclass(frozen=True)
class EvaluationSample:
    """One labeled probe embedding for open-set evaluation."""

    true_label: str  # Registered identity name, or UNKNOWN_LABEL for impostors.
    embedding: np.ndarray


@dataclass(frozen=True)
class EvaluationReport:
    """Aggregate open-set face recognition metrics at a specific threshold."""

    threshold: float
    total_samples: int
    known_samples: int
    unknown_samples: int
    accuracy: float
    known_identification_rate: float
    unknown_rejection_rate: float
    far: float  # False Accept Rate: unknown accepted as some known identity
    frr: float  # False Reject Rate: known rejected as Unknown
    misidentification_rate: float  # Known accepted as the wrong known identity
    macro_precision: float
    macro_recall: float
    macro_f1: float
    confusion: Dict[str, Dict[str, int]]

    def as_dict(self) -> Dict[str, object]:
        return {
            "threshold": round(self.threshold, 4),
            "total_samples": self.total_samples,
            "known_samples": self.known_samples,
            "unknown_samples": self.unknown_samples,
            "accuracy": round(self.accuracy, 4),
            "known_identification_rate": round(self.known_identification_rate, 4),
            "unknown_rejection_rate": round(self.unknown_rejection_rate, 4),
            "far": round(self.far, 4),
            "frr": round(self.frr, 4),
            "misidentification_rate": round(self.misidentification_rate, 4),
            "macro_precision": round(self.macro_precision, 4),
            "macro_recall": round(self.macro_recall, 4),
            "macro_f1": round(self.macro_f1, 4),
            "confusion": self.confusion,
        }


def _safe_div(num: float, den: float) -> float:
    return num / den if den > 0 else 0.0


def evaluate_embeddings(
    gallery: FaceGallery,
    samples: Sequence[EvaluationSample],
    *,
    threshold: float = DEFAULT_THRESHOLD,
    min_margin: float = 0.0,
) -> EvaluationReport:
    """Evaluate open-set recognition accuracy on labeled probe embeddings."""
    if not samples:
        raise ValueError("Evaluation requires at least one labeled sample.")

    known_set = set(gallery.identities)
    known_total = 0
    unknown_total = 0
    correct_total = 0
    known_correct = 0
    unknown_rejected = 0
    false_accepts = 0
    false_rejects = 0
    misidentifications = 0

    confusion: Dict[str, Dict[str, int]] = {}
    classes: set[str] = set()

    for sample in samples:
        true_name = sample.true_label if sample.true_label in known_set else UNKNOWN_LABEL
        match = gallery.match(sample.embedding, threshold=threshold, min_margin=min_margin)
        pred_name = match.name

        classes.add(true_name)
        classes.add(pred_name)
        row = confusion.setdefault(true_name, {})
        row[pred_name] = row.get(pred_name, 0) + 1

        if pred_name == true_name:
            correct_total += 1

        if true_name == UNKNOWN_LABEL:
            unknown_total += 1
            if not match.is_known:
                unknown_rejected += 1
            else:
                false_accepts += 1
        else:
            known_total += 1
            if pred_name == true_name:
                known_correct += 1
            elif not match.is_known:
                false_rejects += 1
            else:
                misidentifications += 1

    # Macro precision / recall / F1 across observed classes.
    precisions: List[float] = []
    recalls: List[float] = []
    f1s: List[float] = []
    for cls in sorted(classes):
        tp = confusion.get(cls, {}).get(cls, 0)
        fp = sum(confusion.get(other, {}).get(cls, 0) for other in classes if other != cls)
        fn = sum(confusion.get(cls, {}).get(other, 0) for other in classes if other != cls)
        p = _safe_div(tp, tp + fp)
        r = _safe_div(tp, tp + fn)
        f1 = _safe_div(2 * p * r, p + r)
        precisions.append(p)
        recalls.append(r)
        f1s.append(f1)

    total = len(samples)
    return EvaluationReport(
        threshold=threshold,
        total_samples=total,
        known_samples=known_total,
        unknown_samples=unknown_total,
        accuracy=_safe_div(correct_total, total),
        known_identification_rate=_safe_div(known_correct, known_total),
        unknown_rejection_rate=_safe_div(unknown_rejected, unknown_total),
        far=_safe_div(false_accepts, unknown_total),
        frr=_safe_div(false_rejects, known_total),
        misidentification_rate=_safe_div(misidentifications, known_total),
        macro_precision=float(np.mean(precisions)) if precisions else 0.0,
        macro_recall=float(np.mean(recalls)) if recalls else 0.0,
        macro_f1=float(np.mean(f1s)) if f1s else 0.0,
        confusion=confusion,
    )


def sweep_thresholds(
    gallery: FaceGallery,
    samples: Sequence[EvaluationSample],
    thresholds: Sequence[float] | None = None,
    *,
    min_margin: float = 0.0,
) -> Tuple[List[EvaluationReport], EvaluationReport]:
    """Evaluate a range of similarity thresholds and return all reports plus the best one."""
    if thresholds is None:
        thresholds = [round(t, 2) for t in np.arange(0.15, 0.81, 0.05)]
    if not thresholds:
        raise ValueError("thresholds must not be empty.")

    reports = [
        evaluate_embeddings(gallery, samples, threshold=float(t), min_margin=min_margin)
        for t in thresholds
    ]
    # Prefer highest macro F1, breaking ties by highest accuracy and then lowest FAR.
    best = max(reports, key=lambda r: (r.macro_f1, r.accuracy, -r.far))
    return reports, best


def collect_labeled_embeddings(
    engine: FaceEngine,
    dataset_dir: Path | str,
    *,
    allow_multiple: bool = True,
) -> Tuple[List[EvaluationSample], int]:
    """Extract evaluation embeddings from folders structured as dataset/<identity>/*.jpg.

    Folders named 'unknown' (case-insensitive) are treated as impostor probes.
    Returns (samples, skipped_count).
    """
    root = Path(dataset_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Evaluation dataset directory not found: {root}")

    samples: List[EvaluationSample] = []
    skipped = 0

    for person_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        raw_name = person_dir.name
        label = UNKNOWN_LABEL if raw_name.lower() == UNKNOWN_LABEL.lower() else raw_name
        for img_path in sorted(person_dir.iterdir()):
            if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            try:
                image = load_image(img_path)
                embedding = engine.extract_single_embedding(image, allow_multiple=allow_multiple)
                samples.append(EvaluationSample(true_label=label, embedding=embedding))
            except FaceEngineError:
                skipped += 1

    if not samples:
        raise ValueError(f"No usable labeled face images found in {root}")
    return samples, skipped
