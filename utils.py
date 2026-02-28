"""
utils.py
========
Shared helper functions used across dataset.py, train.py, and predict.py.

Responsibilities:
  • Kannada Unicode text rendering on OpenCV frames (via Pillow)
  • Landmark normalisation
  • Saving / loading label mappings
  • Pretty console logging
"""

import json
import os
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from config import FONT_PATH, INDEX_TO_LABEL, LABELS_JSON_PATH


# ─────────────────────────────────────────────────────────────────────────────
# Logging
# ─────────────────────────────────────────────────────────────────────────────

def log(tag: str, msg: str) -> None:
    """Simple coloured-style console log: [TAG] message."""
    print(f"[{tag}] {msg}")


# ─────────────────────────────────────────────────────────────────────────────
# Kannada font rendering
# ─────────────────────────────────────────────────────────────────────────────

def _load_font(size: int) -> ImageFont.FreeTypeFont:
    """
    Load the Noto Sans Kannada TTF at `size` pt.
    Falls back to PIL's built-in bitmap font if the TTF is unavailable
    (built-in font cannot render Kannada — install the TTF for correct output).
    """
    if os.path.exists(FONT_PATH):
        return ImageFont.truetype(FONT_PATH, size)
    # Warn once per process
    if not getattr(_load_font, "_warned", False):
        print(f"[WARN] Kannada font not found at '{FONT_PATH}'. "
              "Unicode characters may not display correctly.\n"
              "Download from https://fonts.google.com/noto/specimen/Noto+Sans+Kannada")
        _load_font._warned = True
    return ImageFont.load_default()


# Cache fonts to avoid re-loading every frame
_FONT_CACHE: dict[int, ImageFont.FreeTypeFont] = {}


def get_font(size: int) -> ImageFont.FreeTypeFont:
    if size not in _FONT_CACHE:
        _FONT_CACHE[size] = _load_font(size)
    return _FONT_CACHE[size]


def put_kannada_text(
    frame: np.ndarray,
    text: str,
    position: tuple[int, int],
    font_size: int = 40,
    color: tuple[int, int, int] = (0, 255, 0),
) -> np.ndarray:
    """
    Draw a Kannada Unicode string onto an OpenCV BGR frame.

    OpenCV's `putText` cannot render Indic scripts.  This function converts
    the frame to a Pillow image, draws the text, then converts back.

    Args:
        frame    : BGR numpy array (H, W, 3)
        text     : Kannada Unicode string
        position : (x, y) top-left corner in pixels
        font_size: TTF point size
        color    : BGR colour tuple (matches OpenCV convention)

    Returns:
        Modified BGR numpy array.
    """
    # BGR → RGB for Pillow
    pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_img)
    font = get_font(font_size)

    # Pillow uses RGB, so reverse the BGR tuple
    rgb_color = color[::-1]
    draw.text(position, text, font=font, fill=rgb_color)

    # RGB → BGR for OpenCV
    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)


# ─────────────────────────────────────────────────────────────────────────────
# Landmark normalisation
# ─────────────────────────────────────────────────────────────────────────────

def normalize_landmarks(landmarks: np.ndarray) -> np.ndarray:
    """
    Normalise a (63,) landmark feature vector so that the hand position
    is translation-invariant and scale-invariant.

    Steps:
      1. Reshape to (21, 3) — one (x, y, z) per keypoint.
      2. Subtract the wrist keypoint (index 0) to make translation-invariant.
      3. Divide by the maximum absolute value to scale to [-1, 1].

    Args:
        landmarks : Raw (63,) float array from MediaPipe.

    Returns:
        Normalised (63,) float32 array.
    """
    pts = landmarks.reshape(21, 3).copy()   # (21, 3)

    # 1. Translate so wrist is at origin
    pts -= pts[0]

    # 2. Scale to [-1, 1]
    max_val = np.abs(pts).max()
    if max_val > 0:
        pts /= max_val

    return pts.flatten().astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# Label map persistence
# ─────────────────────────────────────────────────────────────────────────────

def save_label_map(index_to_label: dict, path: str = LABELS_JSON_PATH) -> None:
    """Serialise {int_index: unicode_char} mapping to JSON."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    serialisable = {str(k): v for k, v in index_to_label.items()}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(serialisable, f, ensure_ascii=False, indent=2)
    log("UTILS", f"Label map saved → '{path}'")


def load_label_map(path: str = LABELS_JSON_PATH) -> dict[int, str]:
    """Load {int_index: unicode_char} mapping from JSON."""
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    return {int(k): v for k, v in raw.items()}


# ─────────────────────────────────────────────────────────────────────────────
# Overlay helpers for predict.py
# ─────────────────────────────────────────────────────────────────────────────

def draw_semi_transparent_rect(
    frame: np.ndarray,
    pt1: tuple[int, int],
    pt2: tuple[int, int],
    color: tuple[int, int, int] = (0, 0, 0),
    alpha: float = 0.55,
) -> np.ndarray:
    """
    Draw a semi-transparent filled rectangle on `frame` (in-place).

    Args:
        frame : BGR numpy array
        pt1   : top-left corner (x, y)
        pt2   : bottom-right corner (x, y)
        color : fill BGR colour
        alpha : opacity of the rectangle (0 = transparent, 1 = opaque)
    """
    overlay = frame.copy()
    cv2.rectangle(overlay, pt1, pt2, color, -1)
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
    return frame


def confidence_bar(
    frame: np.ndarray,
    confidence: float,
    origin: tuple[int, int],
    width: int = 200,
    height: int = 14,
) -> None:
    """
    Draw a horizontal progress bar representing prediction confidence.

    Args:
        frame      : BGR numpy array (modified in place)
        confidence : float in [0, 1]
        origin     : (x, y) top-left of the bar
        width      : total bar width in pixels
        height     : bar height in pixels
    """
    x, y = origin
    filled = int(width * confidence)

    # Background track
    cv2.rectangle(frame, (x, y), (x + width, y + height), (80, 80, 80), -1)
    # Filled portion (green → yellow → red based on confidence)
    bar_color = (
        0,
        int(255 * confidence),
        int(255 * (1 - confidence)),
    )
    cv2.rectangle(frame, (x, y), (x + filled, y + height), bar_color, -1)
    # Border
    cv2.rectangle(frame, (x, y), (x + width, y + height), (180, 180, 180), 1)
