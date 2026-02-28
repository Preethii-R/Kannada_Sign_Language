"""
config.py — Updated for Kaggle Kannada Vyanjanagalu dataset
Folder names = Kannada consonant letters directly (ಕ, ಖ, ಗ, ...)
"""

import os

# ── Kannada CONSONANTS only (Vyanjanagalu) ─────────────────────────────────
# These must match your folder names EXACTLY (copy-paste safe)
KANNADA_LABELS = [
    "ಕ", "ಖ", "ಗ", "ಘ", "ಙ",   # Ka-varga
    "ಚ", "ಛ", "ಜ", "ಝ", "ಞ",   # Cha-varga
    "ಟ", "ಠ", "ಡ", "ಢ", "ಣ",   # Ta-varga
    "ತ", "ಥ", "ದ", "ಧ", "ನ",   # Tha-varga
    "ಪ", "ಫ", "ಬ", "ಭ", "ಮ",   # Pa-varga
    "ಯ", "ರ", "ಲ", "ವ", "ಶ",   # Others
    "ಷ", "ಸ", "ಹ", "ಳ", 
]

NUM_CLASSES   = len(KANNADA_LABELS)   # 36

# ── Paths ──────────────────────────────────────────────────────────────────
DATASET_DIR      = "dataset"
MODEL_DIR        = "model"
MODEL_PATH       = os.path.join(MODEL_DIR, "kannada_landmark_model.h5")
LABELS_JSON_PATH = os.path.join(MODEL_DIR, "labels.json")
HISTORY_PLOT     = os.path.join(MODEL_DIR, "training_history.png")
CONFUSION_PLOT   = os.path.join(MODEL_DIR, "confusion_matrix.png")

# ── MediaPipe ──────────────────────────────────────────────────────────────
NUM_LANDMARKS    = 21
COORDS_PER_POINT = 3
FEATURE_SIZE     = NUM_LANDMARKS * COORDS_PER_POINT   # 63

# ── Training ───────────────────────────────────────────────────────────────
TEST_SIZE     = 0.15
VAL_SIZE      = 0.15
RANDOM_SEED   = 42
BATCH_SIZE    = 32
EPOCHS        = 100
LEARNING_RATE = 0.001

# ── Prediction ─────────────────────────────────────────────────────────────
CAMERA_INDEX         = 0
CONFIDENCE_THRESHOLD = 0.75
STABLE_FRAMES        = 20
APPEND_COOLDOWN_SEC  = 1.5
FONT_PATH = os.path.join("assets", "NotoSansKannada-Regular.ttf")

# ── Mappings ───────────────────────────────────────────────────────────────
INDEX_TO_LABEL = {i: lbl for i, lbl in enumerate(KANNADA_LABELS)}
LABEL_TO_INDEX = {lbl: i for i, lbl in enumerate(KANNADA_LABELS)}