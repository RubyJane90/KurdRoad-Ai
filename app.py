import streamlit as st
from PIL import Image
from detector import detect_potholes, process_road_image
from ultralytics import YOLO
import tempfile
import subprocess
import cv2
import os
import traceback

st.set_page_config(
    page_title="KurdRoad-AI",
    page_icon="🛣️",
    layout="centered"
)

st.title("🛣️ KurdRoad-AI")
st.subheader("AI-Powered Pothole Detection")

st.write(
    "Upload a road image or video and let AI identify potholes."
)

# Model path (relative to this file, so it works on any computer or server)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VIDEO_MODEL_PATH = os.path.join(
    BASE_DIR, "runs", "pothole_v4", "weights", "best.pt"
)


@st.cache_resource
def load_video_model():
    return YOLO(VIDEO_MODEL_PATH)


def make_browser_friendly(src_path, dst_path):
    """Re-encode the video to H.264 so browsers can play it.
    If anything fails, the original file is used instead."""
    try:
        import imageio_ffmpeg

        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        subprocess.run(
            [
                ffmpeg_exe, "-y", "-i", src_path,
                "-vcodec", "libx264",
                "-pix_fmt", "yuv420p",
                "-preset", "veryfast",
                dst_path,
            ],
            check=True,
            capture_output=True,
        )
        return dst_path
    except Exception:
        return src_path


# =========================================================
# IMAGE DETECTION
# =========================================================

st.header("📷 Image Detection")

uploaded_image = st.file_uploader(
    "Upload a road image",
    type=["jpg", "jpeg", "png"],
    key="image_upload"
)


if uploaded_image is not None:

    try:
        # Read uploaded image
        image_bytes = uploaded_image.getvalue()

        # Apply DIP
        enhanced, blurred, edges = process_road_image(
            image_bytes
        )

        st.success("DIP Processing Completed Successfully!")

        # Display DIP results
        st.subheader("Digital Image Processing Results")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.image(
                cv2.cvtColor(enhanced, cv2.COLOR_BGR2RGB),
                caption="Enhanced Image"
            )

        with col2:
            st.image(
                cv2.cvtColor(blurred, cv2.COLOR_BGR2RGB),
                caption="Gaussian Blur"
            )

        with col3:
            st.image(
                edges,
                caption="Canny Edge Detection"
            )

    except Exception as e:
        st.error(f"DIP Processing Failed: {e}")

        with st.expander("Show Error Details"):
            st.code(traceback.format_exc())


if uploaded_image is not None:

    image = Image.open(uploaded_image)

    st.subheader("Original Image")
    st.image(image, use_container_width=True)

    if st.button("🔍 Detect Potholes", key="image_button"):

        with open("temp_image.jpg", "wb") as f:
            f.write(uploaded_image.getbuffer())

        with st.spinner("AI is analyzing the road..."):

            result, pothole_count, confidence, severity = (
                detect_potholes("temp_image.jpg")
            )

        result_image = result.plot()

        st.subheader("🤖 Detection Result")

        st.image(
            result_image,
            channels="BGR",
            use_container_width=True
        )

        st.divider()

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "🕳️ Potholes",
                pothole_count
            )

        with col2:
            st.metric(
                "🎯 Confidence",
                f"{confidence * 100:.1f}%"
            )

        with col3:
            st.metric(
                "⚠️ Severity",
                severity
            )

        if pothole_count == 0:
            st.success("No potholes detected.")

        elif severity == "High":
            st.error("High pothole density detected.")

        elif severity == "Medium":
            st.warning("Medium pothole density detected.")

        else:
            st.info("Low pothole density detected.")


# =========================================================
# VIDEO DETECTION
# =========================================================

st.divider()

st.header("🎥 Video Detection")

st.caption(
    "Tip: use a short video (under 30 seconds). "
    "The free server is slow with long videos."
)

uploaded_video = st.file_uploader(
    "Upload a road video",
    type=["mp4", "webm", "avi", "mov", "mkv"],
    key="video_upload"
)

if uploaded_video is not None:

    if st.button("🎬 Detect Potholes in Video", key="video_button"):

        with st.spinner("AI is analyzing the video..."):

            # Save uploaded video temporarily
            video_extension = os.path.splitext(
                uploaded_video.name
            )[1]

            input_file = tempfile.NamedTemporaryFile(
                delete=False,
                suffix=video_extension
            )

            input_file.write(uploaded_video.getbuffer())
            input_file.close()

            input_path = input_file.name

            # Open video
            cap = cv2.VideoCapture(input_path)

            if not cap.isOpened():
                st.error("❌ Could not open the video.")
                st.stop()

            fps = cap.get(cv2.CAP_PROP_FPS)

            if fps <= 0:
                fps = 30

            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

            # Output video
            output_file = tempfile.NamedTemporaryFile(
                delete=False,
                suffix=".mp4"
            )

            raw_output_path = output_file.name
            output_file.close()

            fourcc = cv2.VideoWriter_fourcc(*"mp4v")

            out = cv2.VideoWriter(
                raw_output_path,
                fourcc,
                fps,
                (width, height)
            )

            # Load model (cached, loads only once)
            model = load_video_model()

            total_potholes = 0
            max_confidence = 0

            # Process video
            while True:

                ret, frame = cap.read()

                if not ret:
                    break

                results = model.predict(
                    source=frame,
                    conf=0.15,
                    device="cpu",
                    verbose=False
                )

                result = results[0]

                # Count potholes
                if result.boxes is not None:
                    count = len(result.boxes)

                    total_potholes += count

                    if count > 0:
                        frame_confidence = float(
                            result.boxes.conf.max()
                        )

                        max_confidence = max(
                            max_confidence,
                            frame_confidence
                        )

                # Draw detections
                annotated_frame = result.plot()

                out.write(annotated_frame)

            cap.release()
            out.release()

            # Make the video playable in the browser
            output_path = make_browser_friendly(
                raw_output_path,
                raw_output_path.replace(".mp4", "_web.mp4")
            )

            # Clean input file
            try:
                os.remove(input_path)
            except Exception:
                pass

        st.success("✅ Video detection completed!")

        st.subheader("🤖 Detection Result")

        with open(output_path, "rb") as video_file:
            st.video(video_file.read())

        st.divider()

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "🕳️ Detected Potholes",
                total_potholes
            )

        with col2:
            st.metric(
                "🎯 Best Confidence",
                f"{max_confidence * 100:.1f}%"
            )

        if total_potholes == 0:
            st.success("No potholes detected in the video.")

        elif max_confidence >= 0.70:
            st.error("⚠️ Strong pothole detection.")

        elif max_confidence >= 0.40:
            st.warning("⚠️ Moderate pothole detection.")

        else:
            st.info("ℹ️ Low-confidence pothole detection.")
