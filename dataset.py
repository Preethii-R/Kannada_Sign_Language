"""
dataset.py — Fixed for Unicode folder names (Kannada letters) on Windows
=========================================================================
OpenCV's cv2.imread() fails silently on Windows when the file path contains
non-ASCII characters (like Kannada Unicode letters ಕ, ಖ, ಗ ...).

Fix: Use numpy + cv2.imdecode() instead, which works with any Unicode path.
"""

import os
import sys
import cv2
import numpy as np
import mediapipe as mp

from config import DATASET_DIR, NUM_CLASSES, KANNADA_LABELS, FEATURE_SIZE
from utils import normalize_landmarks, log

# ── MediaPipe Hands ────────────────────────────────────────────────────────────
_mp_hands = mp.solutions.hands
_HANDS = _mp_hands.Hands(
    static_image_mode=True,
    max_num_hands=1,
    min_detection_confidence=0.3,   # Lowered to catch more hand images
)


def read_image_unicode(path: str) -> np.ndarray | None:
    """
    Read an image from a Unicode path (including Kannada folder names).

    cv2.imread() fails silently on Windows with non-ASCII paths.
    This function uses numpy to read raw bytes first, then decodes with OpenCV.

    Returns:
        BGR numpy array or None if the file cannot be read.
    """
    try:
        raw = np.fromfile(path, dtype=np.uint8)
        img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        return img
    except Exception:
        return None


def extract_landmarks_from_image(image_bgr: np.ndarray) -> np.ndarray | None:
    """
    Run MediaPipe Hands on a BGR image.
    Returns normalised 63-d landmark vector or None if no hand detected.
    """
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    result = _HANDS.process(rgb)

    if not result.multi_hand_landmarks:
        return None

    hand_lm = result.multi_hand_landmarks[0]
    raw = []
    for lm in hand_lm.landmark:
        raw.extend([lm.x, lm.y, lm.z])

    return normalize_landmarks(np.array(raw, dtype=np.float32))


def build_dataset(dataset_dir: str = DATASET_DIR):
    """
    Load images from Kannada-named folders using Unicode-safe file reading.

    Returns:
        X : float32 array (N, 63)
        y : int32 array   (N,)
    """
    if not os.path.isdir(dataset_dir):
        log("DATASET", f"ERROR: '{dataset_dir}' folder not found!")
        sys.exit(1)

    VALID_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    X_list, y_list = [], []

    log("DATASET", f"Scanning '{dataset_dir}' for {NUM_CLASSES} class folders...")
    log("DATASET", "-" * 55)

    total_ok   = 0
    total_skip = 0

    for class_idx, label in enumerate(KANNADA_LABELS):
        class_folder = os.path.join(dataset_dir, label)

        if not os.path.isdir(class_folder):
            log("DATASET", f"  [WARN] Class {class_idx:2d} ({label}): "
                           f"folder not found → skipping")
            continue

        files = [
            f for f in sorted(os.listdir(class_folder))
            if os.path.splitext(f)[1].lower() in VALID_EXT
        ]

        ok, skip = 0, 0

        for fname in files:
            img_path = os.path.join(class_folder, fname)

            # ✅ Unicode-safe image reading (fixes Windows Kannada path issue)
            img = read_image_unicode(img_path)

            if img is None:
                skip += 1
                continue

            features = extract_landmarks_from_image(img)

            if features is None:
                skip += 1
                continue

            X_list.append(features)
            y_list.append(class_idx)
            ok += 1

        total_ok   += ok
        total_skip += skip
        pct = (skip / max(len(files), 1)) * 100
        log("DATASET", f"  [{class_idx:2d}] {label:4s} : "
                       f"{ok:4d} ok  |  {skip:3d} skipped ({pct:.0f}%)")

    log("DATASET", "-" * 55)
    log("DATASET", f"Total extracted : {total_ok}")
    log("DATASET", f"Total skipped   : {total_skip}")

    if total_ok == 0:
        log("DATASET", "ERROR: 0 landmarks extracted.")
        log("DATASET", "Possible reasons:")
        log("DATASET", "  1. Images do not show a clear hand gesture")
        log("DATASET", "  2. Images are too dark or blurry")
        log("DATASET", "  3. Hand is too small in the frame")
        sys.exit(1)

    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list,  dtype=np.int32)

    log("DATASET", f"Feature matrix : {X.shape}  |  Labels : {y.shape}")
    return X, y


# ── Self-test ──────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    X, y = build_dataset()

    unique, counts = np.unique(y, return_counts=True)
    print("\nClass distribution:")
    for cls, cnt in zip(unique, counts):
        print(f"  {KANNADA_LABELS[cls]:4s}  →  {cnt} images")