"""
predict.py
==========
Module 3 — Real-Time Webcam Prediction
---------------------------------------
1. Opens the default webcam (or index set in config.py)
2. Runs MediaPipe Hands on every frame to detect 21 hand keypoints
3. Normalises the 63-d landmark vector
4. Feeds it to the trained Dense model → softmax class probabilities
5. Displays the predicted Kannada Unicode character live on screen
6. Accumulates stable predictions into a growing text buffer

Controls
--------
  Q / ESC  — quit
  C        — clear text buffer
  SPACE    — append a space to the text buffer

Usage
-----
    python predict.py
"""

import time
import sys
import cv2
import numpy as np
import tensorflow as tf
import mediapipe as mp

from config import (
    MODEL_PATH, LABELS_JSON_PATH, CAMERA_INDEX,
    CONFIDENCE_THRESHOLD, STABLE_FRAMES, APPEND_COOLDOWN_SEC,
    NUM_LANDMARKS,
)
from utils import (
    load_label_map,
    normalize_landmarks,
    put_kannada_text,
    draw_semi_transparent_rect,
    confidence_bar,
    log,
)

# ─────────────────────────────────────────────────────────────────────────────
# Load model and labels
# ─────────────────────────────────────────────────────────────────────────────

def load_assets() -> tuple[tf.keras.Model, dict[int, str]]:
    """Load trained Keras model and label mapping from disk."""
    import os
    if not os.path.exists(MODEL_PATH):
        log("PREDICT", f"ERROR: model not found at '{MODEL_PATH}'. Run train.py first.")
        sys.exit(1)
    if not os.path.exists(LABELS_JSON_PATH):
        log("PREDICT", f"ERROR: labels not found at '{LABELS_JSON_PATH}'. Run train.py first.")
        sys.exit(1)

    log("PREDICT", f"Loading model from '{MODEL_PATH}' …")
    model = tf.keras.models.load_model(MODEL_PATH)

    log("PREDICT", f"Loading labels from '{LABELS_JSON_PATH}' …")
    labels = load_label_map(LABELS_JSON_PATH)

    log("PREDICT", f"Ready — {len(labels)} classes loaded.")
    return model, labels


# ─────────────────────────────────────────────────────────────────────────────
# MediaPipe setup
# ─────────────────────────────────────────────────────────────────────────────

_mp_hands   = mp.solutions.hands
_mp_drawing = mp.solutions.drawing_utils
_mp_styles  = mp.solutions.drawing_styles


def create_hand_detector() -> mp.solutions.hands.Hands:
    """
    Create a MediaPipe Hands detector tuned for real-time (non-static) use.
    Lower confidence thresholds trade precision for fewer dropped frames.
    """
    return _mp_hands.Hands(
        static_image_mode=False,           # Tracking mode — faster for video
        max_num_hands=1,
        min_detection_confidence=0.60,
        min_tracking_confidence=0.55,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Per-frame inference
# ─────────────────────────────────────────────────────────────────────────────

def get_prediction(
    result,                              # MediaPipe Hands result object
    model: tf.keras.Model,
    labels: dict[int, str],
) -> tuple[str, float] | tuple[None, None]:
    """
    Extract landmarks from a MediaPipe result, run the model, and return
    (predicted_label, confidence).

    Returns (None, None) when no hand is detected.
    """
    if not result.multi_hand_landmarks:
        return None, None

    # Extract (x, y, z) × 21 keypoints
    hand_lm = result.multi_hand_landmarks[0]
    raw = []
    for lm in hand_lm.landmark:
        raw.extend([lm.x, lm.y, lm.z])

    features  = normalize_landmarks(np.array(raw, dtype=np.float32))   # (63,)
    tensor    = features[np.newaxis, :]                                  # (1, 63)

    proba     = model.predict(tensor, verbose=0)[0]                      # (C,)
    class_idx = int(np.argmax(proba))
    confidence = float(proba[class_idx])

    label = labels.get(class_idx, "?")
    return label, confidence


# ─────────────────────────────────────────────────────────────────────────────
# HUD (heads-up display) drawing helpers
# ─────────────────────────────────────────────────────────────────────────────

def draw_hud(
    frame: np.ndarray,
    label: str | None,
    confidence: float | None,
    stable_count: int,
    text_buffer: str,
) -> np.ndarray:
    """
    Draw all overlay UI elements on a single frame.

    Layout:
      ┌─────────────────────────────────────────┐
      │ TOP BAR: current prediction + confidence│
      │          stability progress bar         │
      ├─────────────────────────────────────────┤
      │             live webcam feed            │
      │    (hand skeleton drawn by MediaPipe)   │
      ├─────────────────────────────────────────┤
      │ BOTTOM BAR: accumulated text buffer     │
      │             controls hint               │
      └─────────────────────────────────────────┘
    """
    h, w = frame.shape[:2]

    # ── Top panel ──────────────────────────────────────────────────────────
    draw_semi_transparent_rect(frame, (0, 0), (w, 130), color=(0, 0, 0), alpha=0.60)

    if label and confidence is not None and confidence >= CONFIDENCE_THRESHOLD:
        # Large Kannada character
        frame = put_kannada_text(
            frame,
            f"Prediction: {label}",
            position=(12, 4),
            font_size=46,
            color=(0, 255, 100),
        )
        # Confidence percentage
        cv2.putText(
            frame,
            f"Confidence: {confidence * 100:.1f}%",
            (12, 82),
            cv2.FONT_HERSHEY_SIMPLEX, 0.70, (200, 255, 200), 2,
        )
        confidence_bar(frame, confidence, origin=(12, 100), width=220, height=14)
    else:
        no_hand_msg = "No hand detected" if label is None else "Low confidence …"
        cv2.putText(
            frame, no_hand_msg,
            (12, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (80, 80, 255), 2,
        )

    # Stability bar (how close we are to appending the character)
    bar_filled = int((stable_count / STABLE_FRAMES) * 180)
    cv2.putText(frame, "Stable:", (240, 116),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)
    cv2.rectangle(frame, (300, 103), (480, 117), (60, 60, 60), -1)
    cv2.rectangle(frame, (300, 103), (300 + bar_filled, 117), (0, 220, 220), -1)
    cv2.rectangle(frame, (300, 103), (480, 117), (130, 130, 130), 1)

    # ── Bottom panel ───────────────────────────────────────────────────────
    draw_semi_transparent_rect(frame, (0, h - 75), (w, h), color=(10, 10, 10), alpha=0.65)

    frame = put_kannada_text(
        frame,
        f"Text: {text_buffer}▌",
        position=(10, h - 72),
        font_size=28,
        color=(255, 255, 100),
    )

    cv2.putText(
        frame,
        "Q/ESC = Quit   |   C = Clear   |   SPACE = Space",
        (10, h - 8),
        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (140, 140, 140), 1,
    )

    return frame


# ─────────────────────────────────────────────────────────────────────────────
# Main loop
# ─────────────────────────────────────────────────────────────────────────────

def run_prediction() -> None:
    """Open webcam and run real-time Kannada sign language recognition."""
    model, labels = load_assets()

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        log("PREDICT", f"ERROR: Cannot open webcam at index {CAMERA_INDEX}.")
        sys.exit(1)

    # Improve frame rate by setting a reasonable resolution
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT,  720)

    detector = create_hand_detector()

    # ── State variables ────────────────────────────────────────────────────
    text_buffer      = ""
    last_label       = None
    stable_count     = 0
    last_append_time = 0.0

    log("PREDICT", "Webcam open — starting recognition loop.")
    log("PREDICT", "Controls: Q/ESC = quit | C = clear | SPACE = add space")

    while True:
        ret, frame = cap.read()
        if not ret:
            log("PREDICT", "Failed to grab frame — retrying …")
            continue

        frame = cv2.flip(frame, 1)   # Mirror so it feels natural

        # ── MediaPipe inference ───────────────────────────────────────────
        rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = detector.process(rgb)

        # ── Draw hand skeleton ────────────────────────────────────────────
        if result.multi_hand_landmarks:
            for hand_lm in result.multi_hand_landmarks:
                _mp_drawing.draw_landmarks(
                    frame, hand_lm, _mp_hands.HAND_CONNECTIONS,
                    _mp_styles.get_default_hand_landmarks_style(),
                    _mp_styles.get_default_hand_connections_style(),
                )

        # ── Model prediction ──────────────────────────────────────────────
        label, confidence = get_prediction(result, model, labels)

        # ── Stable gesture detection ──────────────────────────────────────
        now = time.time()
        if (label is not None
                and confidence >= CONFIDENCE_THRESHOLD
                and label == last_label
                and (now - last_append_time) >= APPEND_COOLDOWN_SEC):
            stable_count += 1
            if stable_count >= STABLE_FRAMES:
                text_buffer     += label
                last_append_time = now
                stable_count     = 0
                log("PREDICT", f"Appended '{label}'  →  Buffer: '{text_buffer}'")
        else:
            # Decay the counter smoothly when gesture changes
            stable_count = max(0, stable_count - 2)

        last_label = label

        # ── Draw HUD ──────────────────────────────────────────────────────
        frame = draw_hud(frame, label, confidence, stable_count, text_buffer)

        cv2.imshow("Kannada Sign Language Recognition", frame)

        # ── Key handling ──────────────────────────────────────────────────
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), ord("Q"), 27):   # Q or ESC
            break
        elif key in (ord("c"), ord("C")):
            text_buffer = ""
            log("PREDICT", "Text buffer cleared.")
        elif key == ord(" "):
            text_buffer += " "

    cap.release()
    cv2.destroyAllWindows()
    log("PREDICT", f"Session ended.  Final text: '{text_buffer}'")


if __name__ == "__main__":
    run_prediction()
