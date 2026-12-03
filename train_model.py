"""
Kirlika starter chord-prediction model.

IMPORTANT:
This first training script creates labelled synthetic melody examples. It gives the
project a runnable, trainable baseline, but it is NOT a model trained on real songs.
For reliable musical harmony, replace this synthetic generator with aligned
melody/chord examples from a properly licensed dataset.
"""

from pathlib import Path
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

PITCH_NAMES = ["C", "C#", "D", "D#", "E", "F",
               "F#", "G", "G#", "A", "A#", "B"]

CHORD_LABELS = [
    f"{PITCH_NAMES[root]}:{quality}"
    for root in range(12)
    for quality in ("maj", "min")
]


def extract_features(midi_notes):
    """
    Build a 24-value feature vector from a short monophonic melody segment:
    - 12 pitch-class proportions
    - 12 melodic-interval-class proportions
    """
    notes = np.asarray(midi_notes, dtype=int)
    if notes.size == 0:
        return np.zeros(24, dtype=np.float32)

    pitch_hist = np.bincount(notes % 12, minlength=12).astype(np.float32)
    pitch_hist /= max(pitch_hist.sum(), 1.0)

    if notes.size >= 2:
        intervals = np.diff(notes) % 12
        interval_hist = np.bincount(intervals, minlength=12).astype(np.float32)
        interval_hist /= max(interval_hist.sum(), 1.0)
    else:
        interval_hist = np.zeros(12, dtype=np.float32)

    return np.concatenate([pitch_hist, interval_hist]).astype(np.float32)


def make_synthetic_melody(root, quality, rng):
    """
    Simulate a melody that mostly uses chord tones, with some scale and
    passing notes. This is only a bootstrap training source.
    """
    scale_major = [0, 2, 4, 5, 7, 9, 11]
    scale_minor = [0, 2, 3, 5, 7, 8, 10]
    scale = scale_major if quality == "maj" else scale_minor
    chord_tones = [0, 4, 7] if quality == "maj" else [0, 3, 7]

    count = int(rng.integers(24, 55))
    notes = []
    previous = 64 + root

    for _ in range(count):
        p = rng.random()
        if p < 0.68:
            interval = int(rng.choice(chord_tones))
        elif p < 0.95:
            interval = int(rng.choice(scale))
        else:
            interval = int(rng.integers(0, 12))

        pitch_class = (root + interval) % 12
        candidates = [m for m in range(52, 85) if m % 12 == pitch_class]
        if notes and rng.random() < 0.72:
            candidates.sort(key=lambda m: abs(m - previous))
            shortlist = candidates[:3]
            note = int(rng.choice(shortlist))
        else:
            note = int(rng.choice(candidates))

        notes.append(note)
        previous = note

    return notes


def train_model(output_path="chord_model.joblib", samples_per_chord=350):
    rng = np.random.default_rng(2026)
    features = []
    labels = []

    print("Creating synthetic training examples...")
    for root in range(12):
        for quality in ("maj", "min"):
            label = f"{PITCH_NAMES[root]}:{quality}"
            for _ in range(samples_per_chord):
                melody = make_synthetic_melody(root, quality, rng)
                features.append(extract_features(melody))
                labels.append(label)

    X = np.asarray(features, dtype=np.float32)
    y = np.asarray(labels)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=250,
        max_depth=18,
        min_samples_leaf=2,
        class_weight="balanced",
        n_jobs=-1,
        random_state=42,
    )
    print(f"Training on {len(X_train)} examples across 24 chord classes...")
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    print(f"Synthetic holdout accuracy: {accuracy:.3f}")
    print("This score measures performance on generated examples only.")
    print(classification_report(y_test, predictions, zero_division=0))

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": model,
            "feature_version": 1,
            "classes": CHORD_LABELS,
            "training_source": "synthetic_bootstrap_examples",
        },
        output_path,
    )
    print(f"Saved model to: {output_path.resolve()}")
    return model


if __name__ == "__main__":
    train_model()
