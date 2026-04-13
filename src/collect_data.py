import cv2
import mediapipe as mp
import csv
import os

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

TOTAL_FRAMES = 100
VALID_LABELS = set('ABCDEFGHIJKLMNOPQRSTUVWXYZ')


def get_paths():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(base_dir, 'data')
    os.makedirs(data_dir, exist_ok=True)
    return os.path.join(data_dir, 'landmarks.csv')


def init_csv(csv_file):
    """Create CSV with header only if file doesn't already exist."""
    if not os.path.exists(csv_file):
        with open(csv_file, mode='w', newline='') as f:
            writer = csv.writer(f)
            header = (
                ['label']
                + [f'x{i}' for i in range(21)]
                + [f'y{i}' for i in range(21)]
                + [f'z{i}' for i in range(21)]
            )
            writer.writerow(header)
        print(f"Created new data file: {csv_file}")
    else:
        print(f"Appending to existing data file: {csv_file}")


def extract_landmarks(hand_landmarks):
    """Return a flat list of 63 floats (21 x, 21 y, 21 z).
    Coordinates are normalized relative to the wrist landmark so the
    model is position-invariant within the frame."""
    lms = hand_landmarks.landmark
    wrist = lms[0]

    xs = [lm.x - wrist.x for lm in lms]
    ys = [lm.y - wrist.y for lm in lms]
    zs = [lm.z - wrist.z for lm in lms]
    return xs + ys + zs


def draw_ui(frame, recording, current_label, frames_recorded, hand_detected):
    h, w = frame.shape[:2]

    if recording:
        progress = frames_recorded / TOTAL_FRAMES
        bar_w = int(w * 0.6)
        bar_x, bar_y = 10, h - 30
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + 16),
                      (50, 50, 50), -1)
        cv2.rectangle(frame, (bar_x, bar_y),
                      (bar_x + int(bar_w * progress), bar_y + 16),
                      (0, 200, 0), -1)

        status = (f"Recording '{current_label}': {frames_recorded}/{TOTAL_FRAMES}"
                  if hand_detected
                  else f"Recording '{current_label}' — SHOW YOUR HAND")
        color = (0, 200, 0) if hand_detected else (0, 60, 255)
        cv2.putText(frame, status, (10, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.85, color, 2)
    else:
        cv2.putText(frame, "Press A-Z to record  |  Q to quit", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 220, 0), 2)


def main():
    csv_file = get_paths()
    init_csv(csv_file)

    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.7,   # raised from 0.5 — fewer noisy frames
        min_tracking_confidence=0.6,
    )

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Cannot open webcam.")
        return

    recording = False
    current_label = ''
    frames_recorded = 0

    print("Press a letter key (A-Z) to start recording 100 frames for that gesture.")
    print("Press 'Q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Warning: Failed to grab frame.")
            break

        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb_frame)

        landmarks_flat = []
        hand_detected = False

        if results.multi_hand_landmarks:
            hand_detected = True
            # Only process the first hand (max_num_hands=1 guarantees one entry)
            hand_landmarks = results.multi_hand_landmarks[0]
            mp_drawing.draw_landmarks(
                frame, hand_landmarks, mp_hands.HAND_CONNECTIONS
            )
            landmarks_flat = extract_landmarks(hand_landmarks)

        if recording and current_label:
            if hand_detected and landmarks_flat:
                # Batch-open the file once per frame (low overhead, safe against crashes)
                with open(csv_file, mode='a', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow([current_label] + landmarks_flat)

                frames_recorded += 1

                if frames_recorded >= TOTAL_FRAMES:
                    recording = False
                    print(f"Done: {TOTAL_FRAMES} frames saved for '{current_label}'.")

        draw_ui(frame, recording, current_label, frames_recorded, hand_detected)
        cv2.imshow('HandSpeak — Data Collection', frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            break
        elif not recording and chr(key).upper() in VALID_LABELS:
            current_label = chr(key).upper()
            recording = True
            frames_recorded = 0
            print(f"Started recording for '{current_label}'…")

    cap.release()
    cv2.destroyAllWindows()
    hands.close()


if __name__ == "__main__":
    main()