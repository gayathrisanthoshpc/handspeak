import cv2
import mediapipe as mp
import numpy as np
import joblib
import os

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

CONSECUTIVE_THRESHOLD = 30   # frames of the same prediction before appending
CONFIDENCE_THRESHOLD  = 0.70  # minimum predict_proba score to accept a letter
MODEL_FILENAME        = 'sign_model.joblib'


def get_model_path():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base_dir, 'model', MODEL_FILENAME)


def load_model(model_path):
    """Load model; support both joblib and legacy pickle files."""
    if not os.path.exists(model_path):
        # Fallback: try legacy .pkl path
        pkl_path = model_path.replace('.joblib', '.pkl')
        if os.path.exists(pkl_path):
            import pickle
            with open(pkl_path, 'rb') as f:
                model = pickle.load(f)
            print(f"Loaded legacy model from {pkl_path}")
            return model
        print(f"Error: Model not found at {model_path}.")
        print("Please run src/train_model.py first.")
        return None
    model = joblib.load(model_path)
    print(f"Model loaded from {model_path}")
    return model


def extract_landmarks(hand_landmarks):
    """Return 63 wrist-relative floats (matches collect_data.py normalization)."""
    lms = hand_landmarks.landmark
    wrist = lms[0]
    xs = [lm.x - wrist.x for lm in lms]
    ys = [lm.y - wrist.y for lm in lms]
    zs = [lm.z - wrist.z for lm in lms]
    return xs + ys + zs


def draw_ui(frame, predicted_letter, confidence, word, frames_consistent):
    h, w = frame.shape[:2]

    # ── confidence bar (top-right) ──────────────────────────────────────────
    bar_w, bar_h = 120, 10
    bar_x = w - bar_w - 14
    bar_y = 14
    fill = int(bar_w * confidence)
    bar_color = (0, 200, 0) if confidence >= CONFIDENCE_THRESHOLD else (0, 140, 255)
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h),
                  (50, 50, 50), -1)
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill, bar_y + bar_h),
                  bar_color, -1)
    cv2.putText(frame, f"{confidence * 100:.0f}%",
                (bar_x + bar_w + 6, bar_y + bar_h),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, bar_color, 1)

    # ── progress bar for consecutive frames ─────────────────────────────────
    if predicted_letter:
        prog_w = int((frames_consistent / CONSECUTIVE_THRESHOLD) * 80)
        cv2.rectangle(frame, (10, 58), (90, 68), (50, 50, 50), -1)
        cv2.rectangle(frame, (10, 58), (10 + prog_w, 68), (0, 200, 255), -1)

    # ── main overlays ────────────────────────────────────────────────────────
    letter_color = (0, 220, 0) if confidence >= CONFIDENCE_THRESHOLD else (0, 140, 255)
    cv2.putText(frame, f"Letter: {predicted_letter or '—'}", (10, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.1, letter_color, 2)
    cv2.putText(frame, f"Word: {word}", (10, 105),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 200, 0), 2)
    cv2.putText(frame, "Q: quit  C: clear  SPACE: space", (10, h - 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (180, 180, 180), 1)


def main():
    model = load_model(get_model_path())
    if model is None:
        return

    has_proba = hasattr(model, 'predict_proba')

    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.6,
    )

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Cannot open webcam.")
        return

    word = ""
    last_prediction = ""
    frames_consistent = 0

    print("HandSpeak running.  Q = quit | C = clear word | SPACE = add space")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Warning: Failed to grab frame.")
            break

        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb_frame)

        predicted_letter = ""
        confidence = 0.0

        if results.multi_hand_landmarks:
            hand_landmarks = results.multi_hand_landmarks[0]
            mp_drawing.draw_landmarks(
                frame, hand_landmarks, mp_hands.HAND_CONNECTIONS
            )

            landmarks_flat = extract_landmarks(hand_landmarks)

            if has_proba:
                proba = model.predict_proba([landmarks_flat])[0]
                confidence = float(np.max(proba))
                if confidence >= CONFIDENCE_THRESHOLD:
                    predicted_letter = model.classes_[np.argmax(proba)]
            else:
                predicted_letter = model.predict([landmarks_flat])[0]
                confidence = 1.0  # no probability available

            # ── consistent-frame word builder ────────────────────────────────
            if predicted_letter and predicted_letter == last_prediction:
                frames_consistent += 1
            else:
                frames_consistent = 0
                last_prediction = predicted_letter

            if frames_consistent == CONSECUTIVE_THRESHOLD and predicted_letter:
                word += predicted_letter
                frames_consistent = 0

        else:
            # No hand → reset streak
            frames_consistent = 0
            last_prediction = ""

        draw_ui(frame, predicted_letter, confidence, word, frames_consistent)
        cv2.imshow('HandSpeak — Real-Time Detection', frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('c'):
            word = ""
            frames_consistent = 0
            last_prediction = ""
        elif key == ord(' '):
            word += ' '

    if word.strip():
        print(f"Final word/sentence: {word.strip()}")

    cap.release()
    cv2.destroyAllWindows()
    hands.close()


if __name__ == "__main__":
    main()