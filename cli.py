"""Unified CLI for the pretrained YuNet + SFace face recognition engine.

Subcommands:
  download-models  Download official OpenCV Zoo YuNet & SFace ONNX weights
  register         Enroll a person from an image, folder, or live webcam
  list             Show registered identities in the gallery
  remove           Delete an identity from the gallery
  recognize        Recognize one or more faces in an image or webcam stream
  benchmark        Measure per-stage latency (mean/p95/min/max) and FPS
  evaluate         Evaluate open-set accuracy, FAR/FRR, and threshold sweep
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List

import cv2

from face_engine import (
    DEFAULT_GALLERY_PATH,
    DEFAULT_MODELS_DIR,
    DEFAULT_THRESHOLD,
    CameraError,
    FaceEngine,
    FaceEngineError,
    FaceGallery,
    LatencyTracker,
    collect_labeled_embeddings,
    download_all_models,
    draw_results,
    evaluate_embeddings,
    load_image,
    sweep_thresholds,
)
from face_engine.pipeline import IMAGE_EXTENSIONS


def _open_camera(camera_index: int) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise CameraError(f"Could not open camera index {camera_index}.")
    return cap


def cmd_download_models(args: argparse.Namespace) -> int:
    paths = download_all_models(args.models_dir, force=args.force)
    for key, path in paths.items():
        size_mb = path.stat().st_size / (1024 * 1024)
        print(f"Downloaded {key}: {path} ({size_mb:.2f} MB)")
    return 0


def cmd_register(args: argparse.Namespace) -> int:
    engine = FaceEngine.from_models(args.models_dir, score_threshold=args.score_threshold)
    gallery = FaceGallery.load(args.gallery)
    embeddings = []
    skipped = 0

    if args.camera is not None:
        cap = _open_camera(args.camera)
        print(
            f"Capturing {args.samples} sample(s) for '{args.name}'. "
            "Press SPACE to capture or 'q' to cancel."
        )
        try:
            while len(embeddings) < args.samples:
                ret, frame = cap.read()
                if not ret or frame is None:
                    raise CameraError("Failed to read frame from camera.")
                faces = engine.detect(frame)
                preview = frame.copy()
                for face in faces:
                    x, y, w, h = face.bbox
                    color = (0, 200, 0) if len(faces) == 1 else (0, 165, 255)
                    cv2.rectangle(preview, (x, y), (x + w, y + h), color, 2)
                status = f"Enroll '{args.name}': {len(embeddings)}/{args.samples} | SPACE=capture, q=quit"
                cv2.putText(preview, status, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
                cv2.imshow("Face Registration", preview)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord(" "):
                    try:
                        emb = engine.extract_single_embedding(
                            frame, allow_multiple=args.allow_largest
                        )
                        embeddings.append(emb)
                        print(f"Captured sample {len(embeddings)}/{args.samples}")
                    except FaceEngineError as exc:
                        print(f"Skipped capture: {exc}")
        finally:
            cap.release()
            cv2.destroyAllWindows()
        source_label = f"camera:{args.camera}"
    else:
        input_path = Path(args.input)
        if input_path.is_file():
            img_paths: List[Path] = [input_path]
        elif input_path.is_dir():
            img_paths = sorted(
                p for p in input_path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
            )
            if not img_paths:
                raise FaceEngineError(f"No supported image files found in {input_path}.")
        else:
            raise FaceEngineError(f"Input path not found: {input_path}")

        for img_path in img_paths:
            try:
                image = load_image(img_path)
                emb = engine.extract_single_embedding(image, allow_multiple=args.allow_largest)
                embeddings.append(emb)
            except FaceEngineError as exc:
                if len(img_paths) == 1:
                    raise
                skipped += 1
                print(f"Skipped {img_path.name}: {exc}")
        source_label = str(input_path)

    if not embeddings:
        raise FaceEngineError(f"No valid face samples captured for '{args.name}'.")

    total = gallery.register(args.name, embeddings, replace=args.replace, source=source_label)
    saved_path = gallery.save(args.gallery)
    print(
        f"Registered '{args.name}' with {len(embeddings)} new sample(s) "
        f"(total: {total}, skipped: {skipped}) -> {saved_path}"
    )
    return 0


def cmd_list(args: argparse.Namespace) -> int:
    gallery = FaceGallery.load(args.gallery)
    items = gallery.info()
    if not items:
        print(f"Gallery is empty ({args.gallery}).")
        return 0
    print(f"Gallery: {args.gallery} ({len(items)} identity/identities, {gallery.total_embeddings} embeddings)")
    for item in items:
        print(f"  - {item['name']}: {item['samples']} sample(s), dim={item['embedding_dim']}")
    return 0


def cmd_remove(args: argparse.Namespace) -> int:
    gallery = FaceGallery.load(args.gallery)
    gallery.remove(args.name)
    gallery.save(args.gallery)
    print(f"Removed '{args.name}' from {args.gallery}.")
    return 0


def cmd_recognize(args: argparse.Namespace) -> int:
    engine = FaceEngine.from_models(args.models_dir, score_threshold=args.score_threshold)
    gallery = FaceGallery.load(args.gallery)

    if args.image is not None:
        image = load_image(args.image)
        results, timing = engine.recognize(
            image,
            gallery,
            threshold=args.threshold,
            min_margin=args.min_margin,
        )
        if args.json:
            payload = {
                "image": str(args.image),
                "timing": timing.as_dict(),
                "faces": [r.as_dict() for r in results],
            }
            print(json.dumps(payload, indent=2))
        else:
            print(
                f"Detected {len(results)} face(s) in {timing.total_ms:.1f} ms "
                f"(detect={timing.detect_ms:.1f}, embed={timing.embed_ms:.1f}, match={timing.match_ms:.1f})"
            )
            for idx, res in enumerate(results, start=1):
                print(
                    f"  [{idx}] {res.match.name} | sim={res.match.similarity:.3f} "
                    f"| reason={res.match.reason} | bbox={res.face.bbox}"
                )

        if args.output is not None:
            annotated = draw_results(
                image,
                results,
                timing=timing,
                draw_landmarks=args.landmarks,
            )
            out_path = Path(args.output)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out_path), annotated)
            print(f"Saved annotated image to {out_path}")
        return 0

    cap = _open_camera(args.camera)
    tracker = LatencyTracker(window_size=30)
    print("Press 'q' to quit live recognition.")
    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                raise CameraError("Failed to read frame from camera.")
            results, timing = engine.recognize(
                frame,
                gallery,
                threshold=args.threshold,
                min_margin=args.min_margin,
            )
            tracker.record(timing)
            fps = tracker.tick()
            annotated = draw_results(
                frame,
                results,
                fps=fps,
                timing=timing,
                draw_landmarks=args.landmarks,
            )
            cv2.imshow("Face Recognition (YuNet + SFace)", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()

    summary = tracker.summary()
    if summary["frames"] > 0:
        print(json.dumps(summary, indent=2))
    return 0


def cmd_benchmark(args: argparse.Namespace) -> int:
    engine = FaceEngine.from_models(args.models_dir, score_threshold=args.score_threshold)
    gallery = FaceGallery.load(args.gallery)
    tracker = LatencyTracker(window_size=args.iterations)

    if args.image is not None:
        image = load_image(args.image)
        # Warm-up pass so ONNX runtime initialization doesn't skew latency stats.
        engine.recognize(image, gallery, threshold=args.threshold)
        for _ in range(args.iterations):
            _, timing = engine.recognize(image, gallery, threshold=args.threshold)
            tracker.record(timing)
    else:
        cap = _open_camera(args.camera)
        try:
            for _ in range(args.iterations):
                ret, frame = cap.read()
                if not ret or frame is None:
                    raise CameraError("Failed to read frame from camera.")
                _, timing = engine.recognize(frame, gallery, threshold=args.threshold)
                tracker.record(timing)
        finally:
            cap.release()

    summary = tracker.summary()
    print(json.dumps(summary, indent=2))
    if args.report:
        report_path = Path(args.report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    engine = FaceEngine.from_models(args.models_dir, score_threshold=args.score_threshold)
    gallery = FaceGallery.load(args.gallery)
    if len(gallery) == 0:
        raise FaceEngineError(
            f"Gallery at {args.gallery} is empty. Register at least one identity before evaluating."
        )

    samples, skipped = collect_labeled_embeddings(
        engine,
        args.dataset,
        allow_multiple=args.allow_largest,
    )
    report = evaluate_embeddings(
        gallery,
        samples,
        threshold=args.threshold,
        min_margin=args.min_margin,
    )

    payload: dict = {
        "skipped_images": skipped,
        "report": report.as_dict(),
    }

    if args.sweep:
        sweep_reports, best = sweep_thresholds(gallery, samples, min_margin=args.min_margin)
        payload["best_threshold"] = best.as_dict()
        payload["sweep"] = [r.as_dict() for r in sweep_reports]

    print(json.dumps(payload, indent=2))
    if args.report:
        out_path = Path(args.report)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Saved evaluation report to {out_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Pretrained YuNet + SFace face recognition CLI.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_dl = sub.add_parser("download-models", help="Download YuNet and SFace ONNX models.")
    p_dl.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    p_dl.add_argument("--force", action="store_true", help="Re-download existing model files.")
    p_dl.set_defaults(func=cmd_download_models)

    p_reg = sub.add_parser("register", help="Register a face identity into the gallery.")
    p_reg.add_argument("--name", required=True, help="Identity name to enroll.")
    src = p_reg.add_mutually_exclusive_group(required=True)
    src.add_argument("--input", type=Path, help="Single image file or directory of images.")
    src.add_argument("--camera", type=int, help="Enroll interactively from webcam index.")
    p_reg.add_argument("--samples", type=int, default=3, help="Number of webcam samples to capture.")
    p_reg.add_argument("--replace", action="store_true", help="Replace existing embeddings for this identity.")
    p_reg.add_argument("--allow-largest", action="store_true", help="Use largest face if multiple appear.")
    p_reg.add_argument("--gallery", type=Path, default=DEFAULT_GALLERY_PATH)
    p_reg.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    p_reg.add_argument("--score-threshold", type=float, default=0.85)
    p_reg.set_defaults(func=cmd_register)

    p_list = sub.add_parser("list", help="List identities stored in the gallery.")
    p_list.add_argument("--gallery", type=Path, default=DEFAULT_GALLERY_PATH)
    p_list.set_defaults(func=cmd_list)

    p_rm = sub.add_parser("remove", help="Remove an identity from the gallery.")
    p_rm.add_argument("--name", required=True)
    p_rm.add_argument("--gallery", type=Path, default=DEFAULT_GALLERY_PATH)
    p_rm.set_defaults(func=cmd_remove)

    p_rec = sub.add_parser("recognize", help="Recognize faces in an image or webcam stream.")
    p_rec.add_argument("--image", type=Path, default=None, help="Input image path (omit for live webcam).")
    p_rec.add_argument("--output", type=Path, default=None, help="Optional annotated image output path.")
    p_rec.add_argument("--camera", type=int, default=0, help="Webcam index when --image is omitted.")
    p_rec.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    p_rec.add_argument("--min-margin", type=float, default=0.0, help="Reject ambiguous top-1 vs top-2 matches.")
    p_rec.add_argument("--landmarks", action="store_true", help="Draw 5 facial landmarks.")
    p_rec.add_argument("--json", action="store_true", help="Emit JSON output for image recognition.")
    p_rec.add_argument("--gallery", type=Path, default=DEFAULT_GALLERY_PATH)
    p_rec.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    p_rec.add_argument("--score-threshold", type=float, default=0.85)
    p_rec.set_defaults(func=cmd_recognize)

    p_bench = sub.add_parser("benchmark", help="Measure latency and FPS statistics.")
    p_bench.add_argument("--image", type=Path, default=None, help="Benchmark repeatedly on one image.")
    p_bench.add_argument("--camera", type=int, default=0, help="Camera index when --image is omitted.")
    p_bench.add_argument("--iterations", type=int, default=20)
    p_bench.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    p_bench.add_argument("--report", type=Path, default=None, help="Optional JSON output path.")
    p_bench.add_argument("--gallery", type=Path, default=DEFAULT_GALLERY_PATH)
    p_bench.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    p_bench.add_argument("--score-threshold", type=float, default=0.85)
    p_bench.set_defaults(func=cmd_benchmark)

    p_eval = sub.add_parser("evaluate", help="Evaluate open-set recognition accuracy.")
    p_eval.add_argument("--dataset", type=Path, required=True, help="Labeled folder: dataset/<person_or_unknown>/*.jpg")
    p_eval.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    p_eval.add_argument("--min-margin", type=float, default=0.0)
    p_eval.add_argument("--sweep", action="store_true", help="Sweep thresholds and report best F1 operating point.")
    p_eval.add_argument("--allow-largest", action="store_true")
    p_eval.add_argument("--report", type=Path, default=None, help="Optional JSON output path.")
    p_eval.add_argument("--gallery", type=Path, default=DEFAULT_GALLERY_PATH)
    p_eval.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    p_eval.add_argument("--score-threshold", type=float, default=0.85)
    p_eval.set_defaults(func=cmd_evaluate)

    return parser


def main(argv: List[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except FaceEngineError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
