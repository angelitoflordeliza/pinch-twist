import cv2
import mediapipe as mp
import numpy as np
import time
from pathlib import Path
from datetime import datetime

# =========================
# Config (keep simple for now)
# =========================
SEQUENCE_LENGTH = 30
CLASS_KEYS = {
    ord("c"): "twist_cw",
    ord("x"): "twist_ccw",
    ord("h"): "pinch_hold",
    ord("n"): "idle_noise",
}
BASE_DATA_DIR = Path("data/raw")
META_DIR = Path("data/meta")
PINCH_THRESHOLD = 0.06  # normalized distance threshold (tune later)


def ensure_dirs():
    for class_name in CLASS_KEYS.values():
        (BASE_DATA_DIR / class_name).mkdir(parents=True, exist_ok=True)
    META_DIR.mkdir(parents=True, exist_ok=True)


def landmarks_to_array(hand_landmarks):
    """
    Convert MediaPipe landmarks to numpy array of shape (21, 3)
    """
    arr = np.zeros((21, 3), dtype=np.float32)
    for i, lm in enumerate(hand_landmarks.landmark):
        arr[i] = [lm.x, lm.y, lm.z]
    return arr


def calc_pinch(hand_landmarks):
    """
    Pinch = distance between thumb tip (4) and index tip (8)
    """
    thumb = hand_landmarks.landmark[4]
    index_ = hand_landmarks.landmark[8]
    dist = np.sqrt(
        (thumb.x - index_.x) ** 2 +
        (thumb.y - index_.y) ** 2 +
        (thumb.z - index_.z) ** 2
    )
    return dist, dist < PINCH_THRESHOLD


def next_filename(class_dir: Path, prefix: str):
    existing = sorted(class_dir.glob("*.npy"))
    next_idx = len(existing) + 1
    return class_dir / f"{prefix}_{next_idx:04d}.npy"


def append_metadata(sample_path: Path, class_name: str, num_frames: int):
    meta_file = META_DIR / "samples.csv"
    is_new = not meta_file.exists()
    with open(meta_file, "a", encoding="utf-8") as f:
        if is_new:
            f.write("timestamp,sample_file,class_name,num_frames\n")
        f.write(f"{datetime.now().isoformat()},{sample_path.as_posix()},{class_name},{num_frames}\n")


def main():
    ensure_dirs()

    mp_hands = mp.solutions.hands
    mp_draw = mp.solutions.drawing_utils
    mp_styles = mp.solutions.drawing_styles

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    prev_time = time.time()

    # Recording state
    is_recording = False
    record_class = None
    record_buffer = []

    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        model_complexity=1,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6,
    ) as hands:

        while True:
            success, frame = cap.read()
            if not success:
                print("Warning: Failed to read frame from webcam.")
                break

            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb_frame)

            hand_detected = False
            pinch_dist = None
            is_pinched = False
            current_landmarks_array = None

            if results.multi_hand_landmarks:
                hand_detected = True
                hand_landmarks = results.multi_hand_landmarks[0]

                # Draw landmarks
                mp_draw.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS,
                    mp_styles.get_default_hand_landmarks_style(),
                    mp_styles.get_default_hand_connections_style(),
                )

                # Convert landmarks + pinch info
                current_landmarks_array = landmarks_to_array(hand_landmarks)
                pinch_dist, is_pinched = calc_pinch(hand_landmarks)

            # Handle recording (store zeros if no hand is detected)
            if is_recording:
                if current_landmarks_array is None:
                    current_landmarks_array = np.zeros((21, 3), dtype=np.float32)

                record_buffer.append(current_landmarks_array)

                if len(record_buffer) >= SEQUENCE_LENGTH:
                    sample = np.stack(record_buffer, axis=0)  # (30, 21, 3)
                    class_dir = BASE_DATA_DIR / record_class
                    timestamp_prefix = datetime.now().strftime("%Y%m%d_%H%M%S")
                    sample_path = next_filename(class_dir, timestamp_prefix)

                    np.save(sample_path, sample)
                    append_metadata(sample_path, record_class, len(record_buffer))

                    print(f"Saved: {sample_path} | shape={sample.shape}")

                    # Reset recording state
                    is_recording = False
                    record_class = None
                    record_buffer = []

            # FPS
            current_time = time.time()
            fps = 1.0 / (current_time - prev_time) if current_time != prev_time else 0.0
            prev_time = current_time

            # Overlays
            cv2.putText(
                frame,
                f"Hand: {'YES' if hand_detected else 'NO'}",
                (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0) if hand_detected else (0, 0, 255),
                2,
            )

            pinch_text = "N/A" if pinch_dist is None else f"{pinch_dist:.3f}"
            cv2.putText(
                frame,
                f"Pinch: {'YES' if is_pinched else 'NO'} | Dist: {pinch_text}",
                (10, 55),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2,
            )

            cv2.putText(
                frame,
                f"FPS: {fps:.1f}",
                (10, 85),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 0),
                2,
            )

            if is_recording:
                cv2.putText(
                    frame,
                    f"RECORDING: {record_class} [{len(record_buffer)}/{SEQUENCE_LENGTH}]",
                    (10, 115),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 165, 255),
                    2,
                )
            else:
                cv2.putText(
                    frame,
                    "Keys: c=CW, x=CCW, h=HOLD, n=NOISE, q=QUIT",
                    (10, 115),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (200, 200, 200),
                    2,
                )

            cv2.imshow("Collect Data - Recorder", frame)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

            # Start recording only if not already recording
            if not is_recording and key in CLASS_KEYS:
                is_recording = True
                record_class = CLASS_KEYS[key]
                record_buffer = []
                print(f"Started recording: {record_class}")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()