"""Headless unit and integration tests for the TRAIL face recognition pipeline."""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
TRAIL_DIR = REPO_ROOT / "TRAIL"
if str(TRAIL_DIR) not in sys.path:
    sys.path.insert(0, str(TRAIL_DIR))

import face_crop  # noqa: E402
import face_detection  # noqa: E402
import recog  # noqa: E402

SAMPLE_CASCADE = TRAIL_DIR / "haarcascade_frontalface_default.xml"
SAMPLE_PHOTOS_DIR = TRAIL_DIR / "Photos"


class FacePipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cascade = face_detection.load_cascade(SAMPLE_CASCADE)
        # Find one sample photo with a detectable face for integration tests.
        cls.sample_with_face: Path | None = None
        for img_path in sorted(SAMPLE_PHOTOS_DIR.iterdir()):
            if img_path.suffix.lower() not in face_crop.IMAGE_EXTENSIONS:
                continue
            image = cv2.imread(str(img_path))
            if image is None:
                continue
            faces = face_detection.detect_faces(image, cls.cascade)
            if len(faces) > 0:
                cls.sample_with_face = img_path
                break
        if cls.sample_with_face is None:
            raise unittest.SkipTest("No sample image with a detectable face found.")

    def test_load_cascade_missing_file_raises(self) -> None:
        with self.assertRaises(FileNotFoundError):
            face_detection.load_cascade(TRAIL_DIR / "does_not_exist.xml")

    def test_detect_faces_blank_image_returns_empty(self) -> None:
        blank = np.zeros((240, 320, 3), dtype=np.uint8)
        faces = face_detection.detect_faces(blank, self.cascade)
        self.assertEqual(len(faces), 0)

    def test_detect_faces_on_sample_photo(self) -> None:
        image = cv2.imread(str(self.sample_with_face))
        self.assertIsNotNone(image)
        faces = face_detection.detect_faces(image, self.cascade)
        self.assertGreaterEqual(len(faces), 1)
        x, y, w, h = faces[0]
        self.assertGreater(w, 0)
        self.assertGreater(h, 0)

    def test_augment_face_generates_matching_variants(self) -> None:
        face = np.full((120, 120), 128, dtype=np.uint8)
        variants = face_crop.augment_face(face)
        self.assertGreater(len(variants), 1)
        for variant in variants:
            self.assertEqual(variant.shape, face.shape)
            self.assertEqual(variant.dtype, face.dtype)

    def test_collect_samples_flat_and_augmented(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            photos_dir = Path(tmp) / "Photos"
            photos_dir.mkdir()
            shutil.copy2(self.sample_with_face, photos_dir / self.sample_with_face.name)
            (photos_dir / "notes.txt").write_text("ignore me", encoding="utf-8")

            raw_faces, raw_labels, raw_names = face_crop.collect_training_samples(
                photos_dir, self.cascade, augment=False
            )
            aug_faces, aug_labels, aug_names = face_crop.collect_training_samples(
                photos_dir, self.cascade, augment=True
            )

            self.assertEqual(raw_names, {1: "Person 1"})
            self.assertEqual(aug_names, {1: "Person 1"})
            self.assertEqual(len(raw_faces), len(raw_labels))
            self.assertEqual(len(aug_faces), len(aug_labels))
            self.assertGreater(len(aug_faces), len(raw_faces))
            self.assertEqual(raw_faces[0].shape, face_crop.DEFAULT_FACE_SIZE)

    def test_collect_samples_multi_person_subdirs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            photos_dir = Path(tmp) / "Photos"
            for person in ("alice", "bob"):
                person_dir = photos_dir / person
                person_dir.mkdir(parents=True)
                shutil.copy2(self.sample_with_face, person_dir / "img1.jpg")

            faces, labels, names = face_crop.collect_training_samples(
                photos_dir, self.cascade, augment=False
            )
            self.assertEqual(names, {1: "alice", 2: "bob"})
            self.assertEqual(set(labels), {1, 2})
            self.assertEqual(len(faces), len(labels))

    def test_collect_samples_raises_when_no_faces(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            photos_dir = Path(tmp) / "Photos"
            photos_dir.mkdir()
            blank = np.zeros((240, 320, 3), dtype=np.uint8)
            cv2.imwrite(str(photos_dir / "blank.jpg"), blank)

            with self.assertRaises(ValueError):
                face_crop.collect_training_samples(photos_dir, self.cascade)

    def test_train_save_reload_and_predict_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            photos_dir = tmp_path / "Photos" / "sample_user"
            photos_dir.mkdir(parents=True)
            shutil.copy2(self.sample_with_face, photos_dir / "img1.jpg")

            model_path = tmp_path / "trained.yml"
            labels_path = tmp_path / "labels.json"

            label_names = face_crop.train_model(
                photos_dir=tmp_path / "Photos",
                cascade_path=SAMPLE_CASCADE,
                output_model_path=model_path,
                output_labels_path=labels_path,
                augment=True,
            )

            self.assertTrue(model_path.is_file())
            self.assertTrue(labels_path.is_file())
            self.assertEqual(label_names, {1: "sample_user"})

            loaded_labels = recog.load_labels(labels_path)
            self.assertEqual(loaded_labels, {1: "sample_user"})

            recognizer = cv2.face.LBPHFaceRecognizer_create()
            recognizer.read(str(model_path))

            image = cv2.imread(str(self.sample_with_face))
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            x, y, w, h = face_detection.detect_faces(image, self.cascade)[0]
            face = gray[y : y + h, x : x + w]

            name, label, confidence = recog.predict_face(
                recognizer, face, loaded_labels, threshold=50.0
            )
            self.assertEqual(label, 1)
            self.assertEqual(name, "sample_user")
            self.assertLess(confidence, 50.0)

            # High strictness threshold and missing label should both return "Unknown" safely.
            unknown_name, _, _ = recog.predict_face(
                recognizer, face, {}, threshold=100.0
            )
            self.assertEqual(unknown_name, "Unknown")

            strict_name, _, _ = recog.predict_face(
                recognizer, face, loaded_labels, threshold=-1.0
            )
            self.assertEqual(strict_name, "Unknown")

    def test_load_labels_fallback_when_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "missing.json"
            self.assertEqual(recog.load_labels(missing), recog.DEFAULT_NAMES)

            valid = Path(tmp) / "labels.json"
            valid.write_text(json.dumps({"3": "Charlie"}), encoding="utf-8")
            self.assertEqual(recog.load_labels(valid), {3: "Charlie"})


if __name__ == "__main__":
    unittest.main()
