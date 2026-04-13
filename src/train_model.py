import csv
import numpy as np
import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

MIN_CLASSES = 2
EXPECTED_FEATURES = 63  # 21 landmarks × (x, y, z)
VALID_LABELS = set('ABCDEFGHIJKLMNOPQRSTUVWXYZ')


def get_paths():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(base_dir, 'data', 'landmarks.csv')
    model_dir = os.path.join(base_dir, 'model')
    model_path = os.path.join(model_dir, 'sign_model.joblib')
    return data_path, model_dir, model_path


def load_data(data_path):
    """Load and validate landmark data from CSV.

    Skips rows that:
      - have an unexpected number of columns
      - contain an invalid label (not A-Z)
      - contain non-numeric feature values
    Returns (X, y) as numpy arrays, or (None, None) on failure.
    """
    features, labels = [], []
    skipped = 0

    try:
        with open(data_path, 'r') as f:
            reader = csv.reader(f)
            next(reader, None)  # skip header
            for row in reader:
                if not row:
                    continue
                # Validate row length: 1 label + 63 features
                if len(row) != EXPECTED_FEATURES + 1:
                    skipped += 1
                    continue
                label = row[0].strip().upper()
                if label not in VALID_LABELS:
                    skipped += 1
                    continue
                try:
                    feat = [float(x) for x in row[1:]]
                except ValueError:
                    skipped += 1
                    continue
                labels.append(label)
                features.append(feat)
    except Exception as e:
        print(f"Error reading data: {e}")
        return None, None

    if skipped:
        print(f"Warning: Skipped {skipped} malformed/invalid rows.")

    return np.array(features), np.array(labels)


def main():
    data_path, model_dir, model_path = get_paths()

    if not os.path.exists(data_path):
        print("Error: data/landmarks.csv not found. Please run collect_data.py first.")
        return

    print("Loading data…")
    X, y = load_data(data_path)

    if X is None or len(X) == 0:
        print("Error: No valid data found. Please re-run collect_data.py.")
        return

    unique_classes = np.unique(y)
    print(f"Loaded {len(X)} samples across {len(unique_classes)} class(es): "
          f"{sorted(unique_classes)}")

    if len(unique_classes) >= MIN_CLASSES:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
    else:
        print("Warning: Only one class found. Using all data for training and testing.")
        X_train, X_test, y_train, y_test = X, X, y, y

    print(f"\nTraining Random Forest on {len(X_train)} samples "
          f"({EXPECTED_FEATURES} features each)…")

    model = RandomForestClassifier(
        n_estimators=200,       # more trees → more stable predictions
        max_depth=None,         # let trees grow fully (regularise via min_samples)
        min_samples_leaf=2,     # reduces overfitting on small datasets
        n_jobs=-1,              # use all CPU cores
        random_state=42,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    print("\n── Evaluation ──────────────────────────────")
    print(f"Overall accuracy : {accuracy * 100:.2f}%")
    print("\nPer-class report:")
    print(classification_report(y_test, y_pred, zero_division=0))

    # Show the 5 most-confused letter pairs
    confused = []
    for true, pred in zip(y_test, y_pred):
        if true != pred:
            confused.append((true, pred))
    if confused:
        from collections import Counter
        top = Counter(confused).most_common(5)
        print("Top confusions (true → predicted):")
        for (t, p), count in top:
            print(f"  {t} → {p}: {count}x")

    os.makedirs(model_dir, exist_ok=True)
    joblib.dump(model, model_path)
    print(f"\nModel saved to {model_path}")


if __name__ == "__main__":
    main()