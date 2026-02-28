"""
train.py
========
Module 2 — Model Building, Training & Evaluation
-------------------------------------------------
1. Loads landmark features via dataset.py
2. Splits into train / validation / test sets
3. Builds a Dense neural network (landmark-based features → class probabilities)
4. Trains with EarlyStopping and ModelCheckpoint
5. Plots accuracy & loss curves
6. Evaluates on held-out test set (accuracy, confusion matrix, classification report)
7. Saves the best model as an .h5 file

Usage
-----
    python train.py
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks, regularizers
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelBinarizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    top_k_accuracy_score,
)

from config import (
    NUM_CLASSES, FEATURE_SIZE, MODEL_PATH, LABELS_JSON_PATH,
    HISTORY_PLOT, CONFUSION_PLOT, MODEL_DIR,
    BATCH_SIZE, EPOCHS, LEARNING_RATE,
    TEST_SIZE, VAL_SIZE, RANDOM_SEED,
    INDEX_TO_LABEL, KANNADA_LABELS,
)
from dataset import build_dataset
from utils import save_label_map, log


# ─────────────────────────────────────────────────────────────────────────────
# 1. Model architecture
# ─────────────────────────────────────────────────────────────────────────────

def build_model(input_dim: int = FEATURE_SIZE, num_classes: int = NUM_CLASSES) -> tf.keras.Model:
    """
    Build a fully-connected (Dense) neural network for landmark classification.

    Architecture:
        Input (63,)
        │
        ├─ Dense(256, relu) + BatchNorm + Dropout(0.40)
        ├─ Dense(256, relu) + BatchNorm + Dropout(0.35)
        ├─ Dense(128, relu) + BatchNorm + Dropout(0.30)
        ├─ Dense(128, relu) + BatchNorm + Dropout(0.25)
        ├─ Dense(64,  relu) + Dropout(0.20)
        └─ Dense(num_classes, softmax)

    Dense layers are preferred over LSTM here because landmark feature vectors
    are not sequential within a single gesture frame — they are fixed-length
    spatial descriptors.  Using LSTM would require a *sequence* of frames.

    Args:
        input_dim   : Dimension of the input feature vector (default 63).
        num_classes : Number of output classes.

    Returns:
        Compiled Keras Model.
    """
    model = models.Sequential(name="KannadaLandmarkNet")

    # ── Layer 1 ────────────────────────────────────────────────────────────
    model.add(layers.Input(shape=(input_dim,)))

    model.add(layers.Dense(256, activation="relu",
                           kernel_regularizer=regularizers.l2(1e-4)))
    model.add(layers.BatchNormalization())
    model.add(layers.Dropout(0.40))

    # ── Layer 2 ────────────────────────────────────────────────────────────
    model.add(layers.Dense(256, activation="relu",
                           kernel_regularizer=regularizers.l2(1e-4)))
    model.add(layers.BatchNormalization())
    model.add(layers.Dropout(0.35))

    # ── Layer 3 ────────────────────────────────────────────────────────────
    model.add(layers.Dense(128, activation="relu",
                           kernel_regularizer=regularizers.l2(1e-4)))
    model.add(layers.BatchNormalization())
    model.add(layers.Dropout(0.30))

    # ── Layer 4 ────────────────────────────────────────────────────────────
    model.add(layers.Dense(128, activation="relu"))
    model.add(layers.BatchNormalization())
    model.add(layers.Dropout(0.25))

    # ── Layer 5 ────────────────────────────────────────────────────────────
    model.add(layers.Dense(64, activation="relu"))
    model.add(layers.Dropout(0.20))

    # ── Output ─────────────────────────────────────────────────────────────
    model.add(layers.Dense(num_classes, activation="softmax"))

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model


# ─────────────────────────────────────────────────────────────────────────────
# 2. Data preparation helpers
# ─────────────────────────────────────────────────────────────────────────────

def prepare_splits(
    X: np.ndarray, y: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray,
           np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Split dataset into train / validation / test and one-hot encode labels.

    Returns:
        X_train, X_val, X_test,
        y_train_oh, y_val_oh,   (one-hot encoded for Keras)
        y_test_raw              (integer labels for sklearn metrics)
    """
    lb = LabelBinarizer()
    Y  = lb.fit_transform(y)   # (N, num_classes)

    # Stratified split to preserve class balance
    X_tv, X_test, Y_tv, Y_test = train_test_split(
        X, Y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_SEED
    )
    y_test_raw = Y_test.argmax(axis=1)

    val_fraction = VAL_SIZE / (1.0 - TEST_SIZE)
    X_train, X_val, y_train_oh, y_val_oh = train_test_split(
        X_tv, Y_tv,
        test_size=val_fraction,
        stratify=Y_tv.argmax(axis=1),
        random_state=RANDOM_SEED,
    )

    log("TRAIN", f"Split sizes  →  train:{len(X_train)}  "
                 f"val:{len(X_val)}  test:{len(X_test)}")
    return X_train, X_val, X_test, y_train_oh, y_val_oh, y_test_raw


# ─────────────────────────────────────────────────────────────────────────────
# 3. Training callbacks
# ─────────────────────────────────────────────────────────────────────────────

def get_callbacks() -> list:
    """
    Returns:
        • ModelCheckpoint — saves the best weights (highest val_accuracy)
        • EarlyStopping   — halts training if val_loss does not improve for 15 epochs
        • ReduceLROnPlateau — halves LR when val_loss plateaus for 7 epochs
        • TensorBoard     — optional; launch with `tensorboard --logdir logs/`
    """
    os.makedirs(MODEL_DIR, exist_ok=True)

    return [
        callbacks.ModelCheckpoint(
            filepath=MODEL_PATH,
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        callbacks.EarlyStopping(
            monitor="val_loss",
            patience=15,
            restore_best_weights=True,
            verbose=1,
        ),
        callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=7,
            min_lr=1e-7,
            verbose=1,
        ),
        callbacks.TensorBoard(log_dir="logs/", histogram_freq=1),
    ]


# ─────────────────────────────────────────────────────────────────────────────
# 4. Plotting
# ─────────────────────────────────────────────────────────────────────────────

def plot_training_history(history: tf.keras.callbacks.History) -> None:
    """Plot accuracy and loss curves; save to MODEL_DIR."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))

    # ── Accuracy ────────────────────────────────────────────────────────────
    axes[0].plot(history.history["accuracy"],     label="Train", linewidth=2)
    axes[0].plot(history.history["val_accuracy"], label="Val",   linewidth=2, linestyle="--")
    axes[0].set_title("Model Accuracy", fontsize=14)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend(fontsize=11)
    axes[0].grid(True, alpha=0.4)

    # ── Loss ─────────────────────────────────────────────────────────────
    axes[1].plot(history.history["loss"],     label="Train", linewidth=2)
    axes[1].plot(history.history["val_loss"], label="Val",   linewidth=2, linestyle="--")
    axes[1].set_title("Model Loss", fontsize=14)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend(fontsize=11)
    axes[1].grid(True, alpha=0.4)

    plt.suptitle("Kannada Sign Language — Training History", fontsize=15, y=1.01)
    plt.tight_layout()
    plt.savefig(HISTORY_PLOT, dpi=150, bbox_inches="tight")
    plt.close()
    log("TRAIN", f"Training history plot saved → '{HISTORY_PLOT}'")


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray) -> None:
    """Compute and save a labelled confusion matrix heatmap."""
    class_names = [KANNADA_LABELS[i] for i in range(NUM_CLASSES)]
    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(24, 22))
    sns.heatmap(
        cm,
        annot=True, fmt="d", cmap="Blues",
        xticklabels=class_names, yticklabels=class_names,
        linewidths=0.4, linecolor="grey",
    )
    plt.title("Confusion Matrix — Kannada Sign Language", fontsize=16, pad=15)
    plt.ylabel("True Label",      fontsize=13)
    plt.xlabel("Predicted Label", fontsize=13)
    plt.xticks(rotation=45, ha="right", fontsize=9)
    plt.yticks(rotation=0,  fontsize=9)
    plt.tight_layout()
    plt.savefig(CONFUSION_PLOT, dpi=150, bbox_inches="tight")
    plt.close()
    log("EVAL", f"Confusion matrix saved → '{CONFUSION_PLOT}'")


# ─────────────────────────────────────────────────────────────────────────────
# 5. Evaluation
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_model(
    model: tf.keras.Model,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> None:
    """
    Run comprehensive evaluation on the held-out test set:
      • Top-1 and Top-5 accuracy
      • Full sklearn classification_report
      • Confusion matrix heatmap
      • Top-5 most confused class pairs
    """
    log("EVAL", f"Evaluating on {len(X_test)} test samples …")

    y_proba = model.predict(X_test, batch_size=BATCH_SIZE, verbose=0)  # (N, C)
    y_pred  = np.argmax(y_proba, axis=1)

    top1 = accuracy_score(y_test, y_pred)
    top5 = top_k_accuracy_score(y_test, y_proba, k=min(5, NUM_CLASSES))

    print("\n" + "═" * 60)
    print(f"  ✅  Top-1 Accuracy : {top1 * 100:.2f} %")
    print(f"  ✅  Top-5 Accuracy : {top5 * 100:.2f} %")
    print("═" * 60 + "\n")

    class_names = [KANNADA_LABELS[i] for i in range(NUM_CLASSES)]
    print(classification_report(
        y_test, y_pred,
        target_names=class_names,
        zero_division=0,
    ))

    plot_confusion_matrix(y_test, y_pred)

    # Top-5 confused pairs (off-diagonal confusion matrix entries)
    cm = confusion_matrix(y_test, y_pred)
    np.fill_diagonal(cm, 0)
    flat = np.argsort(cm.ravel())[::-1][:5]
    print("── Top-5 Most Confused Pairs ─────────────────────────")
    for idx in flat:
        true_cls = idx // NUM_CLASSES
        pred_cls = idx  % NUM_CLASSES
        count    = cm[true_cls, pred_cls]
        if count > 0:
            print(f"  True: {KANNADA_LABELS[true_cls]:6s}  "
                  f"→ Predicted: {KANNADA_LABELS[pred_cls]:6s}  "
                  f"({count} times)")
    print()


# ─────────────────────────────────────────────────────────────────────────────
# 6. Main training entry point
# ─────────────────────────────────────────────────────────────────────────────

def train() -> None:
    """End-to-end training pipeline."""
    print("\n" + "═" * 60)
    print("  Kannada Sign Language — Landmark-Based Training")
    print("═" * 60 + "\n")

    # ── Step 1: Load dataset ─────────────────────────────────────────────────
    log("TRAIN", "Step 1 — Loading and extracting landmarks from dataset …")
    X, y = build_dataset()

    # ── Step 2: Split data ───────────────────────────────────────────────────
    log("TRAIN", "Step 2 — Splitting into train / val / test …")
    X_train, X_val, X_test, y_train_oh, y_val_oh, y_test = prepare_splits(X, y)

    # ── Step 3: Build model ──────────────────────────────────────────────────
    log("TRAIN", "Step 3 — Building model …")
    model = build_model()
    model.summary()

    # ── Step 4: Train ────────────────────────────────────────────────────────
    log("TRAIN", f"Step 4 — Training for up to {EPOCHS} epochs (EarlyStopping active) …")
    history = model.fit(
        X_train, y_train_oh,
        validation_data=(X_val, y_val_oh),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=get_callbacks(),
        verbose=1,
    )

    # ── Step 5: Save label map ───────────────────────────────────────────────
    save_label_map(INDEX_TO_LABEL)

    # ── Step 6: Plot history ─────────────────────────────────────────────────
    log("TRAIN", "Step 5 — Plotting training history …")
    plot_training_history(history)

    # ── Step 7: Evaluate ─────────────────────────────────────────────────────
    log("TRAIN", "Step 6 — Evaluating on held-out test set …")
    evaluate_model(model, X_test, y_test)

    print("═" * 60)
    log("TRAIN", f"Model saved → '{MODEL_PATH}'")
    log("TRAIN", "Training complete! 🎉")
    print("═" * 60 + "\n")


if __name__ == "__main__":
    train()
