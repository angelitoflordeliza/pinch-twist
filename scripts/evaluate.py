from pathlib import Path
import json

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay


# =========================
# Config
# =========================
PROCESSED_DIR = Path("data/processed")
META_DIR = Path("data/meta")
CHECKPOINT_DIR = Path("checkpoints")
LOGS_DIR = Path("logs")

MODEL_PATH = CHECKPOINT_DIR / "best_gru_model.keras"


def ensure_dirs():
    LOGS_DIR.mkdir(parents=True, exist_ok=True)


def load_data_and_labels():
    X_test = np.load(PROCESSED_DIR / "X_test.npy")
    y_test = np.load(PROCESSED_DIR / "y_test.npy")

    with open(META_DIR / "label_map.json", "r", encoding="utf-8") as f:
        label_map = json.load(f)

    inv_label_map = {v: k for k, v in label_map.items()}
    class_names = [inv_label_map[i] for i in range(len(inv_label_map))]

    return X_test, y_test, class_names


def plot_confusion_matrix(y_true, y_pred, class_names):
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))

    fig, ax = plt.subplots(figsize=(7, 6))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    plt.title("Confusion Matrix (Test Set)")
    plt.xticks(rotation=20)
    plt.tight_layout()
    out_path = LOGS_DIR / "confusion_matrix_test.png"
    plt.savefig(out_path, dpi=150)
    plt.close()

    return cm, out_path


def main():
    ensure_dirs()

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    # Load test data
    X_test, y_test, class_names = load_data_and_labels()
    print(f"[INFO] X_test shape: {X_test.shape}")
    print(f"[INFO] y_test shape: {y_test.shape}")
    print(f"[INFO] Classes: {class_names}")

    # Load model
    model = tf.keras.models.load_model(MODEL_PATH)
    print(f"[INFO] Loaded model: {MODEL_PATH}")

    # Evaluate
    loss, acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"\nTest Loss     : {loss:.4f}")
    print(f"Test Accuracy : {acc:.4f}")

    # Predict
    probs = model.predict(X_test, verbose=0)
    y_pred = np.argmax(probs, axis=1)

    # Classification report
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=class_names, digits=4))

    # Confusion matrix
    cm, cm_path = plot_confusion_matrix(y_test, y_pred, class_names)
    print("Confusion Matrix:")
    print(cm)
    print(f"\n[OK] Confusion matrix image saved to: {cm_path}")

    # Optional sample-by-sample output
    print("\nSample predictions:")
    for i in range(len(y_test)):
        true_label = class_names[int(y_test[i])]
        pred_label = class_names[int(y_pred[i])]
        conf = float(np.max(probs[i]))
        status = "OK" if y_test[i] == y_pred[i] else "WRONG"
        print(f"  [{i:02d}] true={true_label:<10} pred={pred_label:<10} conf={conf:.3f}  {status}")


if __name__ == "__main__":
    main()