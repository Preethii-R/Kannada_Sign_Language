# Kannada Sign Language Recognition — Landmark-Based System

End-to-end recognition of **49 Kannada alphabet characters** from hand gestures
using **MediaPipe hand landmarks** + a **Dense neural network**.
No raw pixel CNN — only 63 keypoint coordinates are used as features,
making the model lightweight, fast, and highly generalisable.

---

## How It Works

```
Webcam / Image
      │
      ▼
MediaPipe Hands ──► 21 keypoints × (x, y, z) = 63 floats
      │
      ▼
Normalisation (translation + scale invariant)
      │
      ▼
Dense Neural Network (256 → 256 → 128 → 128 → 64 → 49)
      │
      ▼
Softmax → Predicted Kannada character (Unicode)
```

---

## Folder Structure

```
kannada_landmark_system/
│
├── config.py          ← All settings: labels, paths, hyperparams
├── dataset.py         ← Load images + extract MediaPipe landmarks
├── train.py           ← Build, train, evaluate, and save the model
├── predict.py         ← Real-time webcam recognition
├── utils.py           ← Shared helpers (text rendering, normalisation, logging)
├── requirements.txt
│
├── dataset/           ← YOUR dataset goes here
│   ├── 0/             ← Class 0 = ಅ  (put .jpg/.png images inside)
│   ├── 1/             ← Class 1 = ಆ
│   └── ...            ← up to 48/ = ಜ್ಞ
│
├── model/             ← Auto-created after training
│   ├── kannada_landmark_model.h5
│   ├── labels.json
│   ├── training_history.png
│   └── confusion_matrix.png
│
├── assets/
│   └── NotoSansKannada-Regular.ttf   ← Download separately (Step 3)
│
└── logs/              ← TensorBoard logs (auto-created)
```

---

## Step-by-Step Setup

### Step 1 — Create a virtual environment

```bash
python -m venv venv

# macOS / Linux:
source venv/bin/activate

# Windows:
venv\Scripts\activate
```

### Step 2 — Install dependencies

```bash
pip install -r requirements.txt
```

> **GPU users:** Replace `tensorflow==2.16.1` in requirements.txt with
> `tensorflow[and-cuda]==2.16.1` for GPU-accelerated training.

### Step 3 — Download the Kannada display font

1. Visit https://fonts.google.com/noto/specimen/Noto+Sans+Kannada
2. Click **Download family**
3. Extract and copy `NotoSansKannada-Regular.ttf` into the `assets/` folder

Without this font, OpenCV cannot render Kannada Unicode scripts correctly.

### Step 4 — Prepare your dataset

Organise images in numbered class folders matching `KANNADA_LABELS` in `config.py`:

```
dataset/
    0/   ← images of the gesture for ಅ
    1/   ← images of the gesture for ಆ
    ...
    48/  ← images of the gesture for ಜ್ಞ
```

Each folder should contain **at least 50 images** (200+ recommended).
Supported formats: `.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp`

**Important:** If your dataset uses different class names or a different order,
update `KANNADA_LABELS` in `config.py` to match exactly.

### Step 5 — Verify dataset loading (optional)

```bash
python dataset.py
```

This runs a self-test that shows how many images were extracted per class
and how many were skipped (no hand detected by MediaPipe).

### Step 6 — Train the model

```bash
python train.py
```

This will:
- Extract 63-d landmark feature vectors from all dataset images
- Split into train (70%) / val (15%) / test (15%)
- Train a Dense neural network with EarlyStopping
- Save `model/kannada_landmark_model.h5` and `model/labels.json`
- Generate `model/training_history.png` and `model/confusion_matrix.png`
- Print accuracy, F1-score, and top-5 confused pairs

### Step 7 — Run real-time recognition

```bash
python predict.py
```

| Key | Action |
|-----|--------|
| `Q` or `ESC` | Quit |
| `C` | Clear text buffer |
| `SPACE` | Add a space to the text |

The UI shows:
- **Top bar:** Predicted Kannada character + confidence + stability bar
- **Live feed:** Hand skeleton drawn by MediaPipe
- **Bottom bar:** Accumulated text and keyboard controls

---

## Model Architecture

```
Input (63,)                  ← 21 landmarks × (x, y, z)
Dense(256, relu) + BN + Dropout(0.40)
Dense(256, relu) + BN + Dropout(0.35)
Dense(128, relu) + BN + Dropout(0.30)
Dense(128, relu) + BN + Dropout(0.25)
Dense(64,  relu) + Dropout(0.20)
Dense(49,  softmax)          ← one output per Kannada class
```

**Why Dense, not CNN?**
Landmark features are already structured spatial descriptors — not raw pixels.
A Dense network trains faster, uses less memory, and avoids over-fitting to
background or lighting conditions that a pixel-based CNN would memorise.

**Why not LSTM?**
LSTM is used for *sequences* (e.g. 30 consecutive frames of a dynamic gesture).
Since each Kannada alphabet is a *static* hand shape, a single frame's 63
keypoints are sufficient for classification.

---

## Supported Characters (49 total)

| Group | Characters |
|-------|-----------|
| Vowels (13) | ಅ ಆ ಇ ಈ ಉ ಊ ಎ ಏ ಐ ಒ ಓ ಔ ಅಂ |
| Ka-varga (5) | ಕ ಖ ಗ ಘ ಙ |
| Cha-varga (5) | ಚ ಛ ಜ ಝ ಞ |
| Ta-varga (5) | ಟ ಠ ಡ ಢ ಣ |
| Tha-varga (5) | ತ ಥ ದ ಧ ನ |
| Pa-varga (5) | ಪ ಫ ಬ ಭ ಮ |
| Others (11) | ಯ ರ ಲ ವ ಶ ಷ ಸ ಹ ಳ ಕ್ಷ ಜ್ಞ |

---

## Tips for Better Accuracy

- Use at least **200 images per class** with varied hand angles and distances
- Ensure good lighting — MediaPipe struggles in low light
- Use a plain background to reduce false detections
- During prediction, keep your hand within the frame and centred
- If accuracy is low, increase `IMAGES_PER_CLASS` and retrain

---

## Monitoring Training

Launch TensorBoard during or after training:

```bash
tensorboard --logdir logs/
```

Then open http://localhost:6006 in your browser.
