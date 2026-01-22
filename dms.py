import cv2
import mediapipe as mp
import numpy as np

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

import time
from collections import deque

# ==============================
# CONFIG
# ==============================
MODEL_PATH = "face_landmarker.task"

EYE_CLOSED_THRESHOLD = 0.18
MAX_MISSING_FRAMES = 15

# ==============================
# EYE LANDMARK INDICES
# ==============================
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

# ==============================
# UTILITY FUNCTIONS
# ==============================
def eye_openness(landmarks, indices):
    try:
        p = [landmarks[i] for i in indices]
    except IndexError:
        return None

    v1 = np.linalg.norm([p[1].x - p[5].x, p[1].y - p[5].y])
    v2 = np.linalg.norm([p[2].x - p[4].x, p[2].y - p[4].y])
    h = np.linalg.norm([p[0].x - p[3].x, p[0].y - p[3].y])

    if h < 1e-6:
        return None

    return (v1 + v2) / (2.0 * h)

# ==============================
# MEDIAPIPE SETUP
# ==============================
base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.FaceLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_faces=1
)
landmarker = vision.FaceLandmarker.create_from_options(options)

# ==============================
# VIDEO INPUT (CHANGE ONLY THIS)
# ==============================
cap = cv2.VideoCapture('drowsy_driver.mp4')     # Change path or pass 0 as parameter for webcam

fps = cap.get(cv2.CAP_PROP_FPS)
if fps <= 0 or np.isnan(fps):
    fps = 30.0  # webcam or unknown FPS fallback

# ==============================
# STATE
# ==============================
frame_idx = 0
missing_counter = 0
alert_type = None

latency_history = deque(maxlen=30)   # last 30 frames
fps_history = deque(maxlen=30)

prev_time = time.perf_counter()

timestamp_ms = 0
FRAME_TIME_MS = int(1000 / fps)

# ==============================
# MAIN LOOP
# ==============================
while cap.isOpened():
    start_time = time.perf_counter()
    ret, frame = cap.read()
    if not ret:
        break

    timestamp_ms += FRAME_TIME_MS

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb
    )

    result = landmarker.detect_for_video(mp_image, timestamp_ms)
    alert_type = None

    # --------------------------
    # FACE NOT FOUND
    # --------------------------
    if not result.face_landmarks:
        missing_counter += 1
        alert_type = "FACE NOT FOUND"

    else:
        landmarks = result.face_landmarks[0]

        left_open = eye_openness(landmarks, LEFT_EYE)
        right_open = eye_openness(landmarks, RIGHT_EYE)

        # --------------------------
        # EYES NOT FOUND
        # --------------------------
        if left_open is None or right_open is None:
            missing_counter += 1
            alert_type = "EYES NOT FOUND"

        # --------------------------
        # EYES CLOSED
        # --------------------------
        # elif left_open < EYE_CLOSED_THRESHOLD and right_open < EYE_CLOSED_THRESHOLD:
        #     missing_counter += 1
        #     alert_type = "EYES CLOSED"

        else:
            missing_counter = 0

    # --------------------------
    # ALERT DISPLAY
    # --------------------------
    if missing_counter >= MAX_MISSING_FRAMES and alert_type:
        cv2.putText(
            frame,
            f"ALERT: {alert_type}",
            (30, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.4,
            (0, 0, 255),
            3
        )

    end_time = time.perf_counter()

    # End-to-end latency (ms)
    latency_ms = (end_time - start_time) * 1000
    latency_history.append(latency_ms)

    # FPS (based on wall-clock)
    fps = 1.0 / (end_time - prev_time)
    prev_time = end_time
    fps_history.append(fps)

    avg_latency = sum(latency_history) / len(latency_history)
    avg_fps = sum(fps_history) / len(fps_history)

    cv2.putText(
        frame,
        f"Latency: {avg_latency:.1f} ms",
        (30, frame.shape[0] - 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    cv2.putText(
        frame,
        f"FPS: {avg_fps:.1f}",
        (30, frame.shape[0] - 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )


    cv2.imshow("Alertness Monitor", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
