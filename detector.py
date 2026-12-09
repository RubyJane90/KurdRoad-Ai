import os

from ultralytics import YOLO

import cv2
import numpy as np


def process_road_image(image):
    """
    Apply Digital Image Processing to a road image.
    Returns enhanced, blurred and edge-detected images.
    """

    # Convert image to OpenCV format if necessary
    if isinstance(image, bytes):
        image = cv2.imdecode(
            np.frombuffer(image, np.uint8),
            cv2.IMREAD_COLOR
        )

    if image is None:
        raise ValueError("Could not read the image.")

    # 1. Image Enhancement
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    enhanced_l = clahe.apply(l)
    enhanced = cv2.merge((enhanced_l, a, b))
    enhanced = cv2.cvtColor(
        enhanced, cv2.COLOR_LAB2BGR
    )

    # 2. Gaussian Blur
    blurred = cv2.GaussianBlur(
        enhanced, (5, 5), 0
    )

    # 3. Canny Edge Detection
    gray = cv2.cvtColor(
        blurred, cv2.COLOR_BGR2GRAY
    )

    edges = cv2.Canny(gray, 50, 150)

    return enhanced, blurred, edges


# Model path (relative to this file, so it works on any computer or server)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(
    BASE_DIR, "runs", "pothole_v1", "weights", "best.pt"
)

model = YOLO(MODEL_PATH)


def detect_potholes(image_path):
    results = model.predict(
        source=image_path,
        conf=0.25,
        device="cpu",
        verbose=False
    )

    result = results[0]

    pothole_count = len(result.boxes)

    confidences = [
        float(box.conf[0])
        for box in result.boxes
    ]

    if confidences:
        average_confidence = sum(confidences) / len(confidences)
    else:
        average_confidence = 0

    if pothole_count == 0:
        severity = "No potholes detected"
    elif pothole_count <= 2:
        severity = "Low"
    elif pothole_count <= 5:
        severity = "Medium"
    else:
        severity = "High"

    return result, pothole_count, average_confidence, severity
