"""Real-time face recognition using a trained OpenCV LBPH model and webcam."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Tuple

import cv2
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = BASE_DIR / "trained.yml"
DEFAULT_CASCADE = BASE_DIR / "haarcascade_frontalface_default.xml"
DEFAULT_LABELS_PATH = BASE_DIR / "labels.json"
DEFAULT_NAMES: Dict[int, str] = {1: "Person 1"}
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


def load_labels(labels_path: Path | str) -> Dict[int, str]:
    """Load integer label-to-name mapping from JSON, falling back to DEFAULT_NAMES."""
    path = Path(labels_path)
    if not path.is_file():
        return dict(DEFAULT_NAMES)
    with path.open("r", encoding="utf-8") as handle:
        raw = json.load(handle)
    return {int(k): str(v) for k, v in raw.items()}


def predict_face(
    recognizer: cv2.face.LBPHFaceRecognizer,
    face_gray: np.ndarray,
    names: Dict[int, str],
    *,
    threshold: float = 50.0,
    face_size: Tuple[int, int] = DEFAULT_FACE_SIZE,
) -> Tuple[str, int, float]:
    """Predict identity for a cropped grayscale face region.

    Lower LBPH confidence values indicate a closer match.
    """
    normalized = cv2.resize(face_gray, face_size, interpolation=cv2.INTER_AREA)
    normalized = cv2.equalizeHist(normalized)
    label, confidence = recognizer.predict(normalized)
    if confidence < threshold:
        person_name = names.get(label, "Unknown")
    else:
        person_name = "Unknown"
    return person_name, int(label), float(confidence)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run live webcam face recognition.")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH, help="Path to trained .yml model.")
    parser.add_argument("--cascade", type=Path, default=DEFAULT_CASCADE, help="Path to Haar cascade XML.")
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS_PATH, help="Path to labels.json map.")
    parser.add_argument("--camera", type=int, default=0, help="OpenCV camera index.")
    parser.add_argument(
        "--threshold",
        type=float,
        default=50.0,
        help="LBPH confidence threshold (lower is stricter).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.model.is_file():
        raise FileNotFoundError(
            f"Trained model not found: {args.model}. Run face_crop.py first to train it."
        )

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(str(args.model))

    cascade = load_cascade(args.cascade)
    names = load_labels(args.labels)

    camera = cv2.VideoCapture(args.camera)
    if not camera.isOpened():
        raise RuntimeError(f"Could not open camera index {args.camera}.")

    print("Press 'q' to quit.")
    try:
        while True:
            ret, frame = camera.read()
            if not ret or frame is None:
                print("Failed to read frame from camera; exiting.")
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = cascade.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
            )
            for (x, y, w, h) in faces:
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                face = gray[y : y + h, x : x + w]
                person_name, label, confidence = predict_face(
                    recognizer,
                    face,
                    names,
                    threshold=args.threshold,
                )
                print(f"label={label} confidence={confidence:.2f} -> {person_name}")
                cv2.putText(
                    frame,
                    f"{person_name} ({confidence:.0f})",
                    (x, max(y - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 0, 255),
                    2,
                )

            cv2.imshow("Face Recognition", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
