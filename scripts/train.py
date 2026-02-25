from pathlib import Path
import json
import random

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.utils.class_weight import compute_class_weight

from models.gru_model import build_gru_model


# =========================
# Config
# =========================
PROCESSED_DIR = Path("data/processed")
META_DIR = Path("data/meta")
CHECKPOINT_DIR = Path("checkpoints")
LOGS_DIR = Path("logs")

SEED = 42
BATCH_SIZE = 8
EPOCHS = 50
LEARNING_RATE = 1e-3


def set_seeds(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def ensure_dirs():
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)


def load_data():
    X_train = np.load(PROCESSED_DIR / "X_train.npy")
    y_train = np.load(PROCESSED_DIR / "y_train.npy")
    X_val = np.load(PROCESSED_DIR / "X_val.npy")
    y_val = np.load(PROCESSED_DIR / "y_val.npy")

    with open(META_DIR / "label_map.json", "r", encoding="utf-8") as f:
        label_map = json.load(f)

    return X_train, y_train, X_val, y_val, label_map


def print_class_distribution(y, label_map, split_name):
    inv_map = {v: k for k, v in label_map.items()}
    unique, counts = np.unique(y, return_counts=True)

    print(f"\n{split_name} class distribution:")
    for label, count in zip(unique, counts):
        print(f"  {inv_map[int(label)]:<12} ({int(label)}): {count}")


def compute_weights(y_train, num_classes):
    classes = np.arange(num_classes)
    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=y_train
    )
    class_weight = {int(c): float(w) for c, w in zip(classes, weights)}
    return class_weight


def plot_history(history):
    # Accuracy plot
    plt.figure(figsize=(8, 5))
    plt.plot(history.history["accuracy"], label="train_acc")
    plt.plot(history.history["val_accuracy"], label="val_acc")
    plt.title("Training Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(LOGS_DIR / "train_val_accuracy.png", dpi=150)
    plt.close()

    # Loss plot
    plt.figure(figsize=(8, 5))
    plt.plot(history.history["loss"], label="train_loss")
    plt.plot(history.history["val_loss"], label="val_loss")
    plt.title("Training Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(LOGS_DIR / "train_val_loss.png", dpi=150)
    plt.close()


def main():
    set_seeds()
    ensure_dirs()

    # Load processed data
    X_train, y_train, X_val, y_val, label_map = load_data()

    print(f"[INFO] X_train shape: {X_train.shape}")
    print(f"[INFO] y_train shape: {y_train.shape}")
    print(f"[INFO] X_val shape  : {X_val.shape}")
    print(f"[INFO] y_val shape  : {y_val.shape}")

    print_class_distribution(y_train, label_map, "Train")
    print_class_distribution(y_val, label_map, "Val")

    num_classes = len(label_map)
    input_shape = X_train.shape[1:]  # (30, 63)

    # Build model
    model = build_gru_model(input_shape=input_shape, num_classes=num_classes)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    model.summary()

    # Class weights help when classes are slightly imbalanced
    class_weight = compute_weights(y_train, num_classes)
    print(f"\n[INFO] class_weight = {class_weight}")

    # Callbacks
    checkpoint_path = CHECKPOINT_DIR / "best_gru_model.keras"

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(checkpoint_path),
            monitor="val_accuracy",
            mode="max",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            mode="max",
            patience=8,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            mode="min",
            factor=0.5,
            patience=4,
            min_lr=1e-5,
            verbose=1,
        ),
    ]

    # Train
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        class_weight=class_weight,
        callbacks=callbacks,
        verbose=1,
    )

    # Save final model too
    final_model_path = CHECKPOINT_DIR / "last_gru_model.keras"
    model.save(final_model_path)

    # Save training curves
    plot_history(history)

    print("\n[OK] Training complete.")
    print(f"[OK] Best model saved at: {checkpoint_path}")
    print(f"[OK] Last model saved at: {final_model_path}")
    print(f"[OK] Training plots saved in: {LOGS_DIR}")


if __name__ == "__main__":
    main()