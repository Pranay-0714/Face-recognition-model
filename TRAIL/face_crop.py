"""Train an OpenCV LBPH face recognizer from a folder of reference photos.

Supports both:
- Flat directory layout (backwards compatible): Photos/*.jpg -> single label (1: "Person 1")
- Multi-person layout: Photos/<person_name>/*.jpg -> one label per subfolder

Pass --augment to generate lightweight variations (horizontal flip, brightness/contrast,
and slight rotation) so fewer raw photos per person are needed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_PHOTOS_DIR = BASE_DIR / "Photos"
DEFAULT_CASCADE = BASE_DIR / "haarcascade_frontalface_default.xml"
DEFAULT_MODEL_PATH = BASE_DIR / "trained.yml"
DEFAULT_LABELS_PATH = BASE_DIR / "labels.json"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DEFAULT_FACE_SIZE = (200, 200)


def load_cascade(cascade_path: Path | str) -> cv2.CascadeClassifier:
    """Load a Haar cascade classifier and raise if it fails."""
    path = Path(cascade_path)
    if not path.is_file():
        raise FileNotFoundError(f"Cascade file not found: {path}")
    cascade = cv2.CascadeClassifier(str(path))
    if cascade.empty():
        raise ValueError(f"Failed to load cascade classifier: {path}")
    return cascade


def augment_face(face: np.ndarray) -> List[np.ndarray]:
    """Generate deterministic grayscale augmentations for a cropped face image."""
    h, w = face.shape[:2]
    center = (w / 2.0, h / 2.0)

    variants: List[np.ndarray] = [
        face,
        cv2.flip(face, 1),
        cv2.convertScaleAbs(face, alpha=1.15, beta=12),
        cv2.convertScaleAbs(face, alpha=0.85, beta=-12),
    ]

    for angle in (-8.0, 8.0):
        matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(
            face,
            matrix,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        variants.append(rotated)

    return variants


def _discover_person_images(photos_dir: Path) -> List[Tuple[int, str, List[Path]]]:
    """Discover images grouped by person label ID and name."""
    if not photos_dir.is_dir():
        raise FileNotFoundError(f"Photos directory not found: {photos_dir}")

    subdirs = sorted(p for p in photos_dir.iterdir() if p.is_dir())
    if subdirs:
        groups: List[Tuple[int, str, List[Path]]] = []
        label_id = 1
        for subdir in subdirs:
            images = sorted(
                p for p in subdir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
            )
            if images:
                groups.append((label_id, subdir.name, images))
                label_id += 1
        return groups

    flat_images = sorted(
        p for p in photos_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not flat_images:
        return []
    return [(1, "Person 1", flat_images)]


def collect_training_samples(
    photos_dir: Path | str,
    cascade: cv2.CascadeClassifier,
    *,
    augment: bool = False,
    face_size: Tuple[int, int] = DEFAULT_FACE_SIZE,
    scale_factor: float = 1.1,
    min_neighbors: int = 5,
    min_size: Tuple[int, int] = (30, 30),
) -> Tuple[List[np.ndarray], List[int], Dict[int, str]]:
    """Detect, crop, normalize, and optionally augment faces for LBPH training."""
    groups = _discover_person_images(Path(photos_dir))
    if not groups:
        raise ValueError(f"No supported image files found in {photos_dir}")

    faces_list: List[np.ndarray] = []
    labels: List[int] = []
    label_names: Dict[int, str] = {}
    skipped_unreadable = 0
    skipped_no_face = 0

    for label_id, person_name, image_paths in groups:
        person_samples = 0
        for img_path in image_paths:
            image = cv2.imread(str(img_path))
            if image is None:
                skipped_unreadable += 1
                continue

            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            detected = cascade.detectMultiScale(
                gray,
                scaleFactor=scale_factor,
                minNeighbors=min_neighbors,
                minSize=min_size,
            )
            if len(detected) == 0:
                skipped_no_face += 1
                continue

            for (x, y, w, h) in detected:
                crop = gray[y : y + h, x : x + w]
                normalized = cv2.resize(crop, face_size, interpolation=cv2.INTER_AREA)
                normalized = cv2.equalizeHist(normalized)
                samples = augment_face(normalized) if augment else [normalized]
                for sample in samples:
                    faces_list.append(sample)
                    labels.append(label_id)
                    person_samples += 1

        if person_samples > 0:
            label_names[label_id] = person_name

    if skipped_unreadable:
        print(f"Skipped {skipped_unreadable} unreadable file(s).")
    if skipped_no_face:
        print(f"Skipped {skipped_no_face} image(s) with no detected face.")

    if not faces_list:
        raise ValueError(f"No faces detected in any image under {photos_dir}")

    return faces_list, labels, label_names


def train_model(
    photos_dir: Path | str,
    cascade_path: Path | str,
    output_model_path: Path | str,
    output_labels_path: Path | str | None = None,
    *,
    augment: bool = False,
    face_size: Tuple[int, int] = DEFAULT_FACE_SIZE,
    scale_factor: float = 1.1,
    min_neighbors: int = 5,
) -> Dict[int, str]:
    """Train an LBPH face recognizer and save the model and optional label map."""
    cascade = load_cascade(cascade_path)
    faces_list, labels, label_names = collect_training_samples(
        photos_dir,
        cascade,
        augment=augment,
        face_size=face_size,
        scale_factor=scale_factor,
        min_neighbors=min_neighbors,
    )

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.train(faces_list, np.array(labels, dtype=np.int32))

    model_path = Path(output_model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    recognizer.save(str(model_path))

    if output_labels_path is not None:
        labels_path = Path(output_labels_path)
        labels_path.parent.mkdir(parents=True, exist_ok=True)
        with labels_path.open("w", encoding="utf-8") as handle:
            json.dump({str(k): v for k, v in label_names.items()}, handle, indent=2)

    print(
        f"Trained LBPH model on {len(faces_list)} sample(s) "
        f"across {len(label_names)} identity/identities -> {model_path}"
    )
    return label_names


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train LBPH face recognizer from photos.")
    parser.add_argument("--photos", type=Path, default=DEFAULT_PHOTOS_DIR, help="Photos directory.")
    parser.add_argument("--cascade", type=Path, default=DEFAULT_CASCADE, help="Haar cascade XML path.")
    parser.add_argument("--output", type=Path, default=DEFAULT_MODEL_PATH, help="Output model path (.yml).")
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS_PATH, help="Output label map (.json).")
    parser.add_argument(
        "--augment",
        action="store_true",
        help="Generate flips, brightness/contrast shifts, and slight rotations per face.",
    )
    parser.add_argument("--min-neighbors", type=int, default=5, help="Haar cascade minNeighbors.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_model(
        photos_dir=args.photos,
        cascade_path=args.cascade,
        output_model_path=args.output,
        output_labels_path=args.labels,
        augment=args.augment,
        min_neighbors=args.min_neighbors,
    )


if __name__ == "__main__":
    main()
