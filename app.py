"""One-click Streamlit web interface for the YuNet + SFace face recognition engine.

Launch with:
    python -m streamlit run app.py
or double-click run.bat on Windows.
"""

from __future__ import annotations

import cv2
import numpy as np
import streamlit as st

from face_engine import (
    DEFAULT_GALLERY_PATH,
    DEFAULT_MODELS_DIR,
    DEFAULT_THRESHOLD,
    FaceEngine,
    FaceEngineError,
    FaceGallery,
    LatencyTracker,
    download_all_models,
    draw_results,
)

st.set_page_config(
    page_title="Face Recognition Studio (IBVAP)",
    page_icon="🎯",
    layout="wide",
)


def _decode_upload(uploaded_file) -> np.ndarray | None:
    if uploaded_file is None:
        return None
    data = np.frombuffer(uploaded_file.getvalue(), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    return image


def _bgr_to_rgb(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


@st.cache_resource(show_spinner="Loading YuNet + SFace models...")
def load_engine() -> FaceEngine:
    return FaceEngine.from_models(DEFAULT_MODELS_DIR)


def _ensure_engine() -> FaceEngine | None:
    try:
        return load_engine()
    except FaceEngineError as exc:
        st.warning(str(exc))
        if st.button("Download pretrained models (~37 MB)", type="primary"):
            with st.spinner("Downloading YuNet & SFace ONNX weights..."):
                download_all_models(DEFAULT_MODELS_DIR)
            st.cache_resource.clear()
            st.rerun()
        return None


def main() -> None:
    st.title("🎯 Face Recognition Studio")
    st.caption(
        "IBVAP local CPU engine · Pretrained OpenCV Zoo **YuNet** (5 landmarks) + "
        "**SFace** (128-D embeddings) · Zero cloud uploads"
    )

    engine = _ensure_engine()
    if engine is None:
        return

    gallery = FaceGallery.load(DEFAULT_GALLERY_PATH)

    with st.sidebar:
        st.header("Matching Settings")
        threshold = st.slider(
            "Cosine similarity threshold",
            min_value=0.10,
            max_value=0.80,
            value=float(DEFAULT_THRESHOLD),
            step=0.01,
            help="Higher = stricter matching and more Unknown rejections.",
        )
        min_margin = st.slider(
            "Top-1 vs Top-2 ambiguity margin",
            min_value=0.00,
            max_value=0.30,
            value=0.00,
            step=0.01,
            help="Reject as Unknown when the top two identities are too close.",
        )
        draw_landmarks = st.checkbox("Draw 5 facial landmarks", value=True)

        st.divider()
        st.header("Enrolled Gallery")
        st.metric("Identities", len(gallery))
        st.metric("Stored embeddings", gallery.total_embeddings)
        if gallery.info():
            for item in gallery.info():
                col_name, col_del = st.columns([3, 1])
                col_name.write(f"**{item['name']}** ({item['samples']})")
                if col_del.button("🗑️", key=f"del_{item['name']}", help=f"Delete {item['name']}"):
                    gallery.remove(item["name"])
                    gallery.save(DEFAULT_GALLERY_PATH)
                    st.rerun()
            if st.button("Delete entire gallery", type="secondary"):
                if DEFAULT_GALLERY_PATH.is_file():
                    DEFAULT_GALLERY_PATH.unlink()
                st.rerun()
        else:
            st.info("No identities registered yet. Open the **Register** tab.")

    tab_rec, tab_reg, tab_bench = st.tabs(["Recognize", "Register", "Benchmark"])

    # --- Tab 1: Recognize ---
    with tab_rec:
        st.subheader("Recognize One or More Faces")
        source = st.radio("Input source", ["Webcam snapshot", "Upload image"], horizontal=True)
        uploaded = (
            st.camera_input("Take a photo")
            if source == "Webcam snapshot"
            else st.file_uploader("Upload JPG / PNG", type=["jpg", "jpeg", "png", "bmp", "webp"])
        )
        image = _decode_upload(uploaded)
        if image is not None:
            try:
                results, timing = engine.recognize(
                    image, gallery, threshold=threshold, min_margin=min_margin
                )
                annotated = draw_results(
                    image, results, timing=timing, draw_landmarks=draw_landmarks
                )
                c1, c2 = st.columns([3, 2])
                with c1:
                    st.image(_bgr_to_rgb(annotated), use_container_width=True)
                with c2:
                    st.metric("Faces detected", len(results))
                    st.metric("Total latency", f"{timing.total_ms:.1f} ms")
                    st.caption(
                        f"Detect: `{timing.detect_ms:.1f} ms` · "
                        f"Embed: `{timing.embed_ms:.1f} ms` · "
                        f"Match: `{timing.match_ms:.2f} ms`"
                    )
                    if results:
                        rows = [
                            {
                                "Identity": r.match.name,
                                "Known": "Yes" if r.match.is_known else "No",
                                "Similarity": round(r.match.similarity, 3),
                                "Reason": r.match.reason,
                            }
                            for r in results
                        ]
                        st.dataframe(rows, use_container_width=True, hide_index=True)
                    else:
                        st.info("No faces detected in this image.")
            except FaceEngineError as exc:
                st.error(str(exc))

    # --- Tab 2: Register ---
    with tab_reg:
        st.subheader("Register a New Identity (1-Shot or Multi-Photo)")
        name = st.text_input("Person's name", placeholder="e.g., Alice")
        reg_source = st.radio(
            "Enrollment source", ["Webcam snapshot", "Upload photo(s)"], horizontal=True
        )
        if reg_source == "Webcam snapshot":
            cam_photo = st.camera_input("Capture clear front-facing photo", key="reg_cam")
            files = [cam_photo] if cam_photo is not None else []
        else:
            files = (
                st.file_uploader(
                    "Upload 1 or more clear photos",
                    type=["jpg", "jpeg", "png", "bmp", "webp"],
                    accept_multiple_files=True,
                )
                or []
            )

        col_opt1, col_opt2 = st.columns(2)
        allow_largest = col_opt1.checkbox("Use largest face if multiple appear", value=False)
        replace_existing = col_opt2.checkbox("Replace existing samples for this name", value=False)
        consent = st.checkbox(
            "I confirm informed consent to store this person's 128-D face embedding locally."
        )

        if st.button("Register identity", type="primary", disabled=not (name.strip() and files and consent)):
            embeddings = []
            errors = []
            for f in files:
                img = _decode_upload(f)
                if img is None:
                    errors.append(f"{f.name}: unreadable image")
                    continue
                try:
                    embeddings.append(
                        engine.extract_single_embedding(img, allow_multiple=allow_largest)
                    )
                except FaceEngineError as exc:
                    errors.append(f"{f.name}: {exc}")

            if embeddings:
                total = gallery.register(
                    name, embeddings, replace=replace_existing, source="streamlit-ui"
                )
                gallery.save(DEFAULT_GALLERY_PATH)
                st.success(
                    f"Registered **{name.strip()}** with {len(embeddings)} new sample(s) "
                    f"(total: {total}). Stored locally in `{DEFAULT_GALLERY_PATH.name}`."
                )
                if errors:
                    st.warning("Some files were skipped:\n- " + "\n- ".join(errors))
                st.rerun()
            else:
                st.error("No usable faces found:\n- " + "\n- ".join(errors))

    # --- Tab 3: Benchmark ---
    with tab_bench:
        st.subheader("CPU Latency & Throughput Benchmark")
        bench_file = st.file_uploader(
            "Upload a test image (optional — uses a sample frame if empty)",
            type=["jpg", "jpeg", "png", "bmp", "webp"],
            key="bench_upload",
        )
        iterations = st.slider("Iterations", min_value=5, max_value=50, value=15, step=5)
        if st.button("Run benchmark", type="primary"):
            sample_img = _decode_upload(bench_file)
            if sample_img is None:
                from pathlib import Path

                sample_path = Path("TRAIL/Photos/WIN_20260907_22_15_12_Pro.jpg")
                sample_img = cv2.imread(str(sample_path)) if sample_path.is_file() else None
            if sample_img is None:
                st.error("Upload an image to benchmark.")
            else:
                with st.spinner(f"Running {iterations} iterations on CPU..."):
                    engine.recognize(sample_img, gallery, threshold=threshold)
                    tracker = LatencyTracker(window_size=iterations)
                    for _ in range(iterations):
                        _, timing = engine.recognize(sample_img, gallery, threshold=threshold)
                        tracker.record(timing)
                summary = tracker.summary()
                m1, m2, m3 = st.columns(3)
                m1.metric("Estimated FPS", f"{summary['estimated_fps']:.1f}")
                m2.metric("Mean latency", f"{summary['stages']['total_ms']['mean_ms']:.1f} ms")
                m3.metric("p95 latency", f"{summary['stages']['total_ms']['p95_ms']:.1f} ms")
                st.json(summary)


if __name__ == "__main__":
    main()
