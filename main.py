from pathlib import Path
import json
import time
from collections import deque, Counter

import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf

# =========================
# Config
# =========================
SEQUENCE_LENGTH = 30
PINCH_THRESHOLD = 0.06
CONF_THRESHOLD = 0.55
SMOOTHING_WINDOW = 5  # number of recent predictions to smooth

MODEL_PATH = Path("checkpoints/best_gru_model.keras")
LABEL_MAP_PATH = Path("data/meta/label_map.json")

WRIST_IDX = 0
MIDDLE_MCP_IDX = 9


def load_label_map():
    with open(LABEL_MAP_PATH, "r", encoding="utf-8") as f:
        label_map = json.load(f)
    inv_map = {int(v): k for k, v in label_map.items()}
    return label_map, inv_map


def landmarks_to_array(hand_landmarks):
    arr = np.zeros((21, 3), dtype=np.float32)
    for i, lm in enumerate(hand_landmarks.landmark):
        arr[i] = [lm.x, lm.y, lm.z]
    return arr


def normalize_frame(frame_21x3: np.ndarray) -> np.ndarray:
    """
    Same normalization logic as training:
    - translate relative to wrist
    - scale by wrist->middle_mcp distance
    """
    frame = frame_21x3.astype(np.float32).copy()

    wrist = frame[WRIST_IDX].copy()
    middle_mcp = frame[MIDDLE_MCP_IDX].copy()

    frame = frame - wrist

    scale = np.linalg.norm(middle_mcp - wrist)
    if scale < 1e-6:
        scale = 1.0

    frame = frame / scale
    return frame


def calc_pinch(hand_landmarks):
    thumb = hand_landmarks.landmark[4]
    index_ = hand_landmarks.landmark[8]
    dist = np.sqrt(
        (thumb.x - index_.x) ** 2 +
        (thumb.y - index_.y) ** 2 +
        (thumb.z - index_.z) ** 2
    )
    return dist, dist < PINCH_THRESHOLD


def draw_rotating_dial(frame, center, radius, angle_deg):
    """
    Draw a simple dial with a rotating pointer.
    """
    cx, cy = center
    cv2.circle(frame, (cx, cy), radius, (200, 200, 200), 2)

    # Pointer endpoint
    theta = np.deg2rad(angle_deg)
    x2 = int(cx + radius * 0.8 * np.cos(theta))
    y2 = int(cy - radius * 0.8 * np.sin(theta))  # minus because image y goes down

    cv2.line(frame, (cx, cy), (x2, y2), (0, 255, 255), 3)
    cv2.circle(frame, (cx, cy), 4, (0, 255, 255), -1)


def main():
    if not MODEL_PATH.exists():
        print(f"Model not found: {MODEL_PATH}")
        return
    if not LABEL_MAP_PATH.exists():
        print(f"Label map not found: {LABEL_MAP_PATH}")
        return

    # Load model + labels
    model = tf.keras.models.load_model(MODEL_PATH)
    _, inv_label_map = load_label_map()

    # MediaPipe setup
    mp_hands = mp.solutions.hands
    mp_draw = mp.solutions.drawing_utils
    mp_styles = mp.solutions.drawing_styles

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Could not open webcam.")
        return

    # Sequence buffer stores normalized flattened frames (63,)
    seq_buffer = deque(maxlen=SEQUENCE_LENGTH)

    # Prediction smoothing buffer
    pred_buffer = deque(maxlen=SMOOTHING_WINDOW)

    current_pred = "idle_noise"
    current_conf = 0.0
    angle_deg = 0.0

    prev_time = time.time()

    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        model_complexity=1,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6,
    ) as hands:

        while True:
            ret, frame = cap.read()
            if not ret:
                print("Failed to read webcam frame.")
                break

            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb)

            hand_detected = False
            pinched = False
            pinch_dist = None

            if results.multi_hand_landmarks:
                hand_detected = True
                hand_landmarks = results.multi_hand_landmarks[0]

                # Draw hand
                mp_draw.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS,
                    mp_styles.get_default_hand_landmarks_style(),
                    mp_styles.get_default_hand_connections_style(),
                )

                # Pinch detection
                pinch_dist, pinched = calc_pinch(hand_landmarks)

                # Build frame features
                arr = landmarks_to_array(hand_landmarks)
                norm = normalize_frame(arr)
                flat = norm.reshape(-1)  # (63,)

                # Always keep buffer warm while hand is visible
                seq_buffer.append(flat)

                # Predict only when pinched and buffer is full
                if pinched and len(seq_buffer) == SEQUENCE_LENGTH:
                    x = np.array(seq_buffer, dtype=np.float32)  # (30,63)
                    x = np.expand_dims(x, axis=0)               # (1,30,63)

                    probs = model.predict(x, verbose=0)[0]
                    pred_idx = int(np.argmax(probs))
                    conf = float(np.max(probs))
                    pred_name = inv_label_map[pred_idx]

                    # Confidence gate
                    if conf >= CONF_THRESHOLD:
                        pred_buffer.append(pred_name)

                    # Majority smoothing
                    if len(pred_buffer) > 0:
                        current_pred = Counter(pred_buffer).most_common(1)[0][0]
                        current_conf = conf
                    else:
                        current_pred = "idle_noise"
                        current_conf = conf
                else:
                    # If not pinched, bias toward hold/no action behavior
                    pred_buffer.clear()
                    current_pred = "idle_noise"
                    current_conf = 0.0

            else:
                # No hand: clear buffers so stale motion doesn't trigger
                seq_buffer.clear()
                pred_buffer.clear()
                current_pred = "idle_noise"
                current_conf = 0.0

            # Map prediction to visual rotation
            # Small angle step per frame for smooth motion
            if hand_detected and pinched:
                if current_pred == "twist_cw":
                    angle_deg += 4.0
                elif current_pred == "twist_ccw":
                    angle_deg -= 4.0
                elif current_pred == "pinch_hold":
                    pass
                # idle_noise => no action

            # Keep angle bounded
            if angle_deg > 360 or angle_deg < -360:
                angle_deg = angle_deg % 360

            # FPS
            now = time.time()
            fps = 1.0 / (now - prev_time) if now != prev_time else 0.0
            prev_time = now

            # Draw visual object (dial)
            draw_rotating_dial(frame, center=(w - 140, 140), radius=70, angle_deg=angle_deg)

            # HUD text
            cv2.putText(frame, f"Hand: {'YES' if hand_detected else 'NO'}", (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                        (0, 255, 0) if hand_detected else (0, 0, 255), 2)

            pinch_txt = "N/A" if pinch_dist is None else f"{pinch_dist:.3f}"
            cv2.putText(frame, f"Pinch: {'YES' if pinched else 'NO'}  Dist:{pinch_txt}", (10, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.60, (255, 255, 255), 2)

            cv2.putText(frame, f"Pred: {current_pred}", (10, 75),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.60, (255, 255, 0), 2)

            cv2.putText(frame, f"Conf: {current_conf:.3f}", (10, 100),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.60, (255, 255, 0), 2)

            cv2.putText(frame, f"Buffer: {len(seq_buffer)}/{SEQUENCE_LENGTH}", (10, 125),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.60, (200, 200, 200), 2)

            cv2.putText(frame, f"Angle: {angle_deg:.1f}", (10, 150),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.60, (0, 255, 255), 2)

            cv2.putText(frame, f"FPS: {fps:.1f}", (10, 175),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.60, (0, 255, 0), 2)

            cv2.putText(frame, "Press Q to quit", (10, 205),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.60, (180, 180, 180), 2)

            cv2.imshow("CNN+GRU Gesture Demo (GRU v1)", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()