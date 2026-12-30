"""Detect faces in a single image using OpenCV's Haar cascade classifier."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_IMAGE = BASE_DIR / "Photos" / "WIN_20260907_22_15_10_Pro.jpg"
DEFAULT_CASCADE = BASE_DIR / "haarcascade_frontalface_default.xml"


def load_cascade(cascade_path: Path | str) -> cv2.CascadeClassifier:
    """Load a Haar cascade classifier and raise if it fails."""
    path = Path(cascade_path)
    if not path.is_file():
        raise FileNotFoundError(f"Cascade file not found: {path}")
    cascade = cv2.CascadeClassifier(str(path))
    if cascade.empty():
        raise ValueError(f"Failed to load cascade classifier: {path}")
    return cascade


def detect_faces(
    image: np.ndarray,
    cascade: cv2.CascadeClassifier,
    scale_factor: float = 1.1,
    min_neighbors: int = 5,
    min_size: Tuple[int, int] = (30, 30),
) -> np.ndarray:
    """Return bounding boxes (x, y, w, h) for detected faces in an image."""
    if image is None or image.size == 0:
        raise ValueError("Input image is empty or invalid.")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    faces = cascade.detectMultiScale(
        gray,
        scaleFactor=scale_factor,
        minNeighbors=min_neighbors,
        minSize=min_size,
    )
    return faces


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Detect faces in an image.")
    parser.add_argument("--image", type=Path, default=DEFAULT_IMAGE, help="Path to input image.")
    parser.add_argument("--cascade", type=Path, default=DEFAULT_CASCADE, help="Path to Haar cascade XML.")
    parser.add_argument("--output", type=Path, default=None, help="Optional path to save annotated image.")
    parser.add_argument("--scale-factor", type=float, default=1.1, help="Haar cascade scaleFactor.")
    parser.add_argument("--min-neighbors", type=int, default=5, help="Haar cascade minNeighbors.")
    parser.add_argument("--no-gui", action="store_true", help="Skip displaying OpenCV windows.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.image.is_file():
        raise FileNotFoundError(f"Image file not found: {args.image}")

    image = cv2.imread(str(args.image))
    if image is None:
        raise ValueError(f"Could not read image: {args.image}")

    cascade = load_cascade(args.cascade)
    faces = detect_faces(
        image,
        cascade,
        scale_factor=args.scale_factor,
        min_neighbors=args.min_neighbors,
    )
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    print(f"Detected {len(faces)} face(s) in {args.image.name}")
    for (x, y, w, h) in faces:
        cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 2)
        face = gray[y : y + h, x : x + w]
        if not args.no_gui:
            cv2.imshow("Cropped Face", face)

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(args.output), image)
        print(f"Saved annotated image to {args.output}")

    if not args.no_gui:
        cv2.imshow("Face Detection", image)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
