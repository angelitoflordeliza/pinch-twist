from pathlib import Path
import numpy as np
import random

# Expected classes and shape
CLASS_NAMES = ["twist_cw", "twist_ccw", "pinch_hold", "idle_noise"]
BASE_DATA_DIR = Path("data/raw")
EXPECTED_SHAPE = (30, 21, 3)


def inspect_class_folder(class_name: str):
    class_dir = BASE_DATA_DIR / class_name
    if not class_dir.exists():
        print(f"[WARN] Missing folder: {class_dir}")
        return {
            "class_name": class_name,
            "count": 0,
            "bad_shape": 0,
            "corrupt": 0,
            "samples": []
        }

    files = sorted(class_dir.glob("*.npy"))
    result = {
        "class_name": class_name,
        "count": len(files),
        "bad_shape": 0,
        "corrupt": 0,
        "samples": [],
    }

    # Check all files for shape/corruption
    for f in files:
        try:
            arr = np.load(f)
            if arr.shape != EXPECTED_SHAPE:
                result["bad_shape"] += 1
        except Exception:
            result["corrupt"] += 1

    # Pick up to 3 random files for quick stats preview
    preview_files = random.sample(files, min(3, len(files))) if files else []
    for f in preview_files:
        try:
            arr = np.load(f)
            result["samples"].append({
                "name": f.name,
                "shape": arr.shape,
                "dtype": str(arr.dtype),
                "min": float(arr.min()),
                "max": float(arr.max()),
                "mean": float(arr.mean()),
            })
        except Exception as e:
            result["samples"].append({
                "name": f.name,
                "error": str(e),
            })

    return result


def main():
    print("=" * 60)
    print("DATASET INSPECTION REPORT")
    print("=" * 60)

    all_results = []
    total_files = 0
    total_bad_shape = 0
    total_corrupt = 0

    for class_name in CLASS_NAMES:
        res = inspect_class_folder(class_name)
        all_results.append(res)

        total_files += res["count"]
        total_bad_shape += res["bad_shape"]
        total_corrupt += res["corrupt"]

        print(f"\nClass: {res['class_name']}")
        print(f"  Files      : {res['count']}")
        print(f"  Bad shape  : {res['bad_shape']}")
        print(f"  Corrupt    : {res['corrupt']}")

        if res["samples"]:
            print("  Sample previews:")
            for s in res["samples"]:
                if "error" in s:
                    print(f"    - {s['name']} -> ERROR: {s['error']}")
                else:
                    print(
                        f"    - {s['name']}: shape={s['shape']}, dtype={s['dtype']}, "
                        f"min={s['min']:.4f}, max={s['max']:.4f}, mean={s['mean']:.4f}"
                    )

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"Total files       : {total_files}")
    print(f"Total bad shapes  : {total_bad_shape}")
    print(f"Total corrupt     : {total_corrupt}")

    # Class balance check
    counts = [r["count"] for r in all_results]
    if any(c == 0 for c in counts):
        print("[WARN] One or more classes have zero samples.")
    elif max(counts) > 0:
        imbalance_ratio = max(counts) / max(1, min(counts))
        print(f"Class imbalance ratio (max/min): {imbalance_ratio:.2f}")
        if imbalance_ratio > 2.0:
            print("[WARN] Dataset is imbalanced. Try to keep class counts closer.")
        else:
            print("[OK] Class counts look reasonably balanced.")

    # Final verdict
    if total_files == 0:
        print("[WARN] No dataset files found. Record samples first.")
    elif total_bad_shape == 0 and total_corrupt == 0:
        print("[OK] Dataset structure looks good. You can proceed to preprocessing.")
    else:
        print("[WARN] Fix bad/corrupt samples before preprocessing.")


if __name__ == "__main__":
    main()