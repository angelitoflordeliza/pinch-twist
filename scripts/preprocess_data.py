from pathlib import Path
import json
import numpy as np
from sklearn.model_selection import train_test_split

# =========================
# Config
# =========================
CLASS_NAMES = ["twist_cw", "twist_ccw", "pinch_hold", "idle_noise"]
LABEL_MAP = {name: i for i, name in enumerate(CLASS_NAMES)}

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
META_DIR = Path("data/meta")

EXPECTED_SHAPE = (30, 21, 3)

# Wrist landmark index in MediaPipe Hands
WRIST_IDX = 0
# Use wrist -> middle MCP (landmark 9) as hand size reference
MIDDLE_MCP_IDX = 9


def ensure_dirs():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    META_DIR.mkdir(parents=True, exist_ok=True)


def normalize_sequence(seq: np.ndarray) -> np.ndarray:
    """
    Normalize one sequence of shape (30, 21, 3):
    1) Translate all landmarks so wrist becomes origin
    2) Scale by wrist-to-middle_mcp distance per frame
    Returns normalized sequence with same shape.
    """
    seq = seq.astype(np.float32).copy()

    for t in range(seq.shape[0]):
        frame = seq[t]  # (21, 3)

        wrist = frame[WRIST_IDX].copy()
        middle_mcp = frame[MIDDLE_MCP_IDX].copy()

        # Translate (wrist to origin)
        frame = frame - wrist

        # Scale (avoid divide-by-zero)
        scale = np.linalg.norm(middle_mcp - wrist)
        if scale < 1e-6:
            scale = 1.0

        frame = frame / scale
        seq[t] = frame

    return seq


def load_samples():
    """
    Load all .npy samples from data/raw/<class>/ and return:
    X_list: list of arrays (30, 21, 3)
    y_list: list of int labels
    """
    X_list = []
    y_list = []
    file_paths = []

    for class_name in CLASS_NAMES:
        class_dir = RAW_DIR / class_name
        if not class_dir.exists():
            print(f"[WARN] Missing folder: {class_dir}")
            continue

        files = sorted(class_dir.glob("*.npy"))
        print(f"[INFO] {class_name}: found {len(files)} files")

        for f in files:
            try:
                arr = np.load(f)
            except Exception as e:
                print(f"[WARN] Could not load {f.name}: {e}")
                continue

            if arr.shape != EXPECTED_SHAPE:
                print(f"[WARN] Skipping bad shape {f.name}: {arr.shape}")
                continue

            X_list.append(arr)
            y_list.append(LABEL_MAP[class_name])
            file_paths.append(str(f))

    return X_list, y_list, file_paths


def build_dataset():
    X_list, y_list, file_paths = load_samples()

    if len(X_list) == 0:
        raise RuntimeError("No valid samples found in data/raw.")

    # Normalize + flatten each sequence from (30,21,3) -> (30,63)
    X_processed = []
    for seq in X_list:
        norm_seq = normalize_sequence(seq)
        flat_seq = norm_seq.reshape(norm_seq.shape[0], -1)  # (30, 63)
        X_processed.append(flat_seq)

    X = np.stack(X_processed, axis=0).astype(np.float32)  # (N, 30, 63)
    y = np.array(y_list, dtype=np.int64)

    print(f"[INFO] Full dataset shape: X={X.shape}, y={y.shape}")

    # Split: train 70%, val 15%, test 15%
    # First split off test (15%)
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y,
        test_size=0.15,
        random_state=42,
        stratify=y if len(np.unique(y)) > 1 else None
    )

    # Then split temp into train/val so val is 15% of total
    # 15 / 85 = ~0.1765
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp,
        test_size=0.1765,
        random_state=42,
        stratify=y_temp if len(np.unique(y_temp)) > 1 else None
    )

    print("[INFO] Split complete:")
    print(f"       X_train={X_train.shape}, y_train={y_train.shape}")
    print(f"       X_val  ={X_val.shape}, y_val  ={y_val.shape}")
    print(f"       X_test ={X_test.shape}, y_test ={y_test.shape}")

    return X_train, y_train, X_val, y_val, X_test, y_test


def save_processed_data(X_train, y_train, X_val, y_val, X_test, y_test):
    np.save(PROCESSED_DIR / "X_train.npy", X_train)
    np.save(PROCESSED_DIR / "y_train.npy", y_train)
    np.save(PROCESSED_DIR / "X_val.npy", X_val)
    np.save(PROCESSED_DIR / "y_val.npy", y_val)
    np.save(PROCESSED_DIR / "X_test.npy", X_test)
    np.save(PROCESSED_DIR / "y_test.npy", y_test)

    with open(META_DIR / "label_map.json", "w", encoding="utf-8") as f:
        json.dump(LABEL_MAP, f, indent=2)

    print("[OK] Saved processed arrays to data/processed/")
    print("[OK] Saved label_map.json to data/meta/")


def print_class_distribution(y, name):
    print(f"\n{name} class distribution:")
    unique, counts = np.unique(y, return_counts=True)
    for label, count in zip(unique, counts):
        class_name = [k for k, v in LABEL_MAP.items() if v == label][0]
        print(f"  {class_name:<10} ({label}): {count}")


def main():
    ensure_dirs()

    X_train, y_train, X_val, y_val, X_test, y_test = build_dataset()

    print_class_distribution(y_train, "Train")
    print_class_distribution(y_val, "Val")
    print_class_distribution(y_test, "Test")

    save_processed_data(X_train, y_train, X_val, y_val, X_test, y_test)


if __name__ == "__main__":
    main()