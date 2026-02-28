"""
check_image.py — Diagnostic script to test if MediaPipe detects hands
Run this BEFORE dataset.py to verify your images load and detect correctly.
"""

import cv2
import numpy as np
import mediapipe as mp
import os

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=True,
    max_num_hands=1,
    min_detection_confidence=0.3,
)

# ── Unicode-safe image reader ──────────────────────────────────────────────────
def read_image_unicode(path):
    raw = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(raw, cv2.IMREAD_COLOR)

# ── Pick first image from first class folder ───────────────────────────────────
dataset_dir = "dataset"
folders = sorted(os.listdir(dataset_dir))
first_folder = folders[0]
folder_path = os.path.join(dataset_dir, first_folder)
first_image = sorted(os.listdir(folder_path))[0]
img_path = os.path.join(folder_path, first_image)

print(f"\nTesting image : {img_path}")

# ── Load with Unicode-safe method ─────────────────────────────────────────────
img = read_image_unicode(img_path)

if img is None:
    print("❌ Image failed to load even with Unicode-safe reader!")
else:
    print(f"✅ Image loaded  →  shape: {img.shape}  size: {img.shape[1]}x{img.shape[0]}")

    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        print("✅ Hand detected by MediaPipe!")
        lm = result.multi_hand_landmarks[0].landmark
        print(f"   Wrist position: x={lm[0].x:.3f}, y={lm[0].y:.3f}")
    else:
        print("❌ No hand detected — MediaPipe could not find a hand in this image")
        print("   Possible reasons:")
        print("   • Image is too dark or blurry")
        print("   • Hand is too small or at edge of frame")
        print("   • Background is too complex")

    # Show the image
    cv2.imshow(f"Sample: {first_folder}/{first_image}", img)
    print("\nImage window opened. Press any key to close it.")
    cv2.waitKey(0)
    cv2.destroyAllWindows()