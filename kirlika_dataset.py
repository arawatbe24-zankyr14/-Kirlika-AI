"""Kirlika dataset preparation, musical feature extraction, and shared training utilities."""
from __future__ import annotations

from collections import Counter
import csv
import io
import re
import time
import warnings
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pretty_midi
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, classification_report,
    f1_score, precision_score, recall_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.utils.class_weight import compute_sample_weight

FRAME_RATE = 20  # One pitch frame every 50 ms, shared by training and inference.
FEATURE_VERSION = "pop909_melody_chord_features_v2_global_key"
PITCH_CLASS_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
ROOT_TO_PC = {
    "C": 0, "C#": 1, "Db": 1, "D": 2, "D#": 3, "Eb": 3,
    "E": 4, "Fb": 4, "E#": 5, "F": 5, "F#": 6, "Gb": 6,
    "G": 7, "G#": 8, "Ab": 8, "A": 9, "A#": 10, "Bb": 10,
    "B": 11, "Cb": 11, "B#": 0,
}


def normalize_chord_label(raw_label: str) -> str:
    """Map POP909 symbols to root + a learnable basic chord family.

    Supported model qualities: maj, min, sus2, sus4, dim, N.
    Augmented chords are mapped to major because they are very rare in this
    copy of POP909 (too few examples for a useful independent class).
    Inversion and extension suffixes are simplified to their base family.
    """
    label = str(raw_label).strip()
    if not label or label.upper() == "N":
        return "N"
    if ":" not in label:
        raise ValueError(f"Unrecognized POP909 chord label: {raw_label!r}")
    root, suffix = label.split(":", 1)
    if root not in ROOT_TO_PC:
        raise ValueError(f"Unrecognized chord root {root!r} in {raw_label!r}")
    q = suffix.lower()
    if "sus2" in q:
        quality = "sus2"
    elif "sus4" in q:
        quality = "sus4"
    elif "dim" in q or "hdim" in q:
        quality = "dim"
    elif "aug" in q:
        quality = "maj"
    elif "min" in q:
        quality = "min"
    else:
        quality = "maj"
    return f"{PITCH_CLASS_NAMES[ROOT_TO_PC[root]]}:{quality}"


def chord_symbol_to_notes(chord_label: str, base_midi: int = 48) -> list[int]:
    """Return a close-position triad for the model's simplified chord label."""
    if chord_label == "N":
        return []
    root_name, quality = chord_label.split(":", 1)
    root = ROOT_TO_PC[root_name]
    intervals = {
        "maj": [0, 4, 7],
        "min": [0, 3, 7],
        "sus2": [0, 2, 7],
        "sus4": [0, 5, 7],
        "dim": [0, 3, 6],
    }.get(quality, [0, 4, 7])
    return [base_midi + ((root + interval) % 12) for interval in intervals]


def midi_events_to_pitch_frames(notes, start: float, end: float,
                                frame_rate: int = FRAME_RATE) -> np.ndarray:
    """Sample a monophonic MIDI melody into fixed-rate MIDI-pitch frames.

    -1 means unvoiced/silent. Notes are sampled at frame centers.
    """
    duration = max(0.0, float(end) - float(start))
    count = int(np.ceil(duration * frame_rate))
    frames = np.full(count, -1, dtype=np.int16)
    if count == 0:
        return frames
    centers = start + (np.arange(count, dtype=np.float64) + 0.5) / frame_rate
    # POP909's MELODY track is monophonic in the source arrangement. If any
    # overlapping events occur, the later event overwrites the earlier one.
    for note in notes:
        left = int(np.searchsorted(centers, float(note.start), side="left"))
        right = int(np.searchsorted(centers, float(note.end), side="left"))
        left = max(0, min(count, left))
        right = max(left, min(count, right))
        if right > left:
            frames[left:right] = int(note.pitch)
    return frames


def melody_feature_vector(pitch_frames: np.ndarray, global_pitch_frames: np.ndarray | None = None) -> np.ndarray:
    """42 local features, plus 12 whole-song pitch-class context features.

    Local features: 12-bin pitch-class histogram + 25-bin signed interval
    histogram + mean register, register spread, voiced ratio, note-change
    density, and pitch range. When `global_pitch_frames` is supplied, a
    12-bin whole-song pitch-class profile is appended. The same function is
    used for POP909 and user audio.
    """
    p = np.asarray(pitch_frames, dtype=np.int16).reshape(-1)
    valid = p[p >= 0]
    if len(valid) < 4:
        raise ValueError("Too few voiced melody frames in this window")

    pitch_hist = np.bincount(valid % 12, minlength=12).astype(np.float32)
    pitch_hist /= max(float(pitch_hist.sum()), 1.0)

    # Compress repeated frames into note changes before measuring intervals.
    compressed = valid[np.r_[True, valid[1:] != valid[:-1]]]
    intervals = np.diff(compressed).astype(int)
    intervals = np.clip(intervals, -12, 12) + 12
    interval_hist = np.bincount(intervals, minlength=25).astype(np.float32)
    if interval_hist.sum() > 0:
        interval_hist /= interval_hist.sum()

    mean_register = float(np.mean(valid)) / 127.0
    register_spread = float(np.std(valid)) / 24.0
    voiced_ratio = float(len(valid)) / max(1, len(p))
    note_density = min(1.0, (len(compressed) / max(len(p) / FRAME_RATE, 0.05)) / 8.0)
    pitch_range = min(1.0, float(np.max(valid) - np.min(valid)) / 36.0)

    stats = np.asarray(
        [mean_register, register_spread, voiced_ratio, note_density, pitch_range],
        dtype=np.float32,
    )
    if global_pitch_frames is None:
        global_hist = np.zeros(12, dtype=np.float32)
    else:
        global_valid = np.asarray(global_pitch_frames, dtype=np.int16).reshape(-1)
        global_valid = global_valid[global_valid >= 0]
        global_hist = np.bincount(global_valid % 12, minlength=12).astype(np.float32)
        if global_hist.sum() > 0:
            global_hist /= global_hist.sum()

    return np.concatenate([pitch_hist, interval_hist, stats, global_hist]).astype(np.float32)


def dominant_chord_for_window(chord_events, start: float, end: float,
                              min_fraction: float = 0.65):
    """Find the chord covering the largest portion of a fixed training window.

    Ambiguous windows near chord changes are skipped instead of forcing a
    noisy target label.
    """
    overlap = Counter()
    for chord_start, chord_end, raw_label in chord_events:
        amount = max(0.0, min(end, chord_end) - max(start, chord_start))
        if amount > 0:
            overlap[normalize_chord_label(raw_label)] += amount
    if not overlap:
        return None
    label, covered = overlap.most_common(1)[0]
    window_duration = end - start
    if window_duration <= 0 or covered / window_duration < min_fraction:
        return None
    return label

SONG_MIDI_RE = re.compile(r"(?:^|/)POP909/(\d{3})/\1\.mid$")
SUPPORTED_MODELS = ("random_forest", "extra_trees", "hist_gradient_boosting")


def discover_songs(zf: zipfile.ZipFile):
    """Return (song_id, MIDI path) pairs from the POP909 archive."""
    songs = {}
    for name in zf.namelist():
        match = SONG_MIDI_RE.search(name)
        if match:
            songs[match.group(1)] = name
    return sorted(songs.items(), key=lambda item: int(item[0]))


def read_chord_annotations(zf: zipfile.ZipFile, midi_member: str):
    """Read start/end/chord rows from the song's chord_midi.txt."""
    parent = midi_member.rsplit("/", 1)[0]
    annotation_member = parent + "/chord_midi.txt"
    raw = zf.read(annotation_member).decode("utf-8-sig", errors="replace")
    events = []
    for line in raw.splitlines():
        parts = line.strip().split()
        if len(parts) < 3:
            continue
        try:
            start, end = float(parts[0]), float(parts[1])
        except ValueError:
            continue
        if end > start:
            events.append((start, end, parts[2]))
    if not events:
        raise ValueError(f"No valid chord annotations in {annotation_member}")
    return events


def collect_training_examples(
    dataset_zip: str,
    max_songs: int | None = None,
    window_seconds: float = 4.0,
    stride_seconds: float = 1.0,
    min_chord_fraction: float = 0.65,
):
    """Create feature/label windows from MELODY MIDI and chord_midi.txt."""
    X, y, groups = [], [], []
    processed_songs = 0
    skipped = Counter()

    with zipfile.ZipFile(dataset_zip, "r") as zf:
        songs = discover_songs(zf)
        if not songs:
            raise RuntimeError(
                "Could not find POP909/###/###.mid. Upload the original POP909 ZIP."
            )
        if max_songs is not None:
            songs = songs[:max_songs]
        print(f"Found {len(songs)} song MIDI files.")

        for song_id, midi_member in songs:
            try:
                midi = pretty_midi.PrettyMIDI(io.BytesIO(zf.read(midi_member)))
                melody_track = next(
                    (inst for inst in midi.instruments
                     if inst.name.strip().upper() == "MELODY"),
                    None,
                )
                if melody_track is None or not melody_track.notes:
                    skipped["missing melody notes"] += 1
                    continue

                chord_events = read_chord_annotations(zf, midi_member)
                song_end = min(
                    max(float(n.end) for n in melody_track.notes),
                    max(event[1] for event in chord_events),
                )
                if song_end < window_seconds:
                    skipped["song too short"] += 1
                    continue

                full_frames = midi_events_to_pitch_frames(
                    melody_track.notes, 0.0, song_end, FRAME_RATE
                )
                starts = np.arange(
                    0.0,
                    max(0.0, song_end - window_seconds) + 1e-8,
                    stride_seconds,
                )
                accepted = 0
                for start in starts:
                    end = min(float(start) + window_seconds, song_end)
                    if end - start < window_seconds * 0.95:
                        continue
                    label = dominant_chord_for_window(
                        chord_events, float(start), end,
                        min_fraction=min_chord_fraction,
                    )
                    if label is None:
                        skipped["ambiguous chord boundary"] += 1
                        continue

                    left = int(round(float(start) * FRAME_RATE))
                    right = min(len(full_frames), int(round(end * FRAME_RATE)))
                    frames = full_frames[left:right]
                    if len(frames) < int(window_seconds * FRAME_RATE * 0.7):
                        skipped["short melody frame window"] += 1
                        continue
                    if np.count_nonzero(frames >= 0) < 4:
                        skipped["insufficient melody notes"] += 1
                        continue
                    try:
                        features = melody_feature_vector(
                            frames, global_pitch_frames=full_frames
                        )
                    except ValueError:
                        skipped["feature extraction failure"] += 1
                        continue

                    X.append(features)
                    y.append(label)
                    groups.append(song_id)
                    accepted += 1

                if accepted:
                    processed_songs += 1
                if processed_songs and processed_songs % 100 == 0:
                    print(
                        f"Processed {processed_songs} songs with examples; "
                        f"collected {len(X):,} windows..."
                    )
            except Exception as exc:
                skipped["song read/parse error"] += 1
                print(f"Warning: skipped song {song_id}: {exc}")

    if not X:
        raise RuntimeError("No examples created. Check POP909 ZIP and annotation paths.")

    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=str)
    groups = np.asarray(groups, dtype=str)

    print("\nDATASET SUMMARY")
    print(f"Songs contributing examples: {len(set(groups))}")
    print(f"Labeled windows: {len(X):,}")
    print(f"Feature count: {X.shape[1]}")
    print(f"Chord classes: {len(np.unique(y))}")
    print("Most common labels:")
    for label, count in Counter(y).most_common(12):
        print(f"  {label:12s} {count:8,d}")
    print("Skipped cases:")
    for reason, count in skipped.most_common():
        print(f"  {reason:28s} {count:8,d}")
    return X, y, groups



def split_by_song(X, y, groups, random_state=42):
    """80/10/10 split by song ID, preventing windows from one song leaking."""
    first = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=random_state)
    train_idx, hold_idx = next(first.split(X, y, groups))
    second = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=random_state + 1)
    val_rel, test_rel = next(second.split(X[hold_idx], y[hold_idx], groups[hold_idx]))
    return train_idx, hold_idx[val_rel], hold_idx[test_rel]


def evaluate_model(model, X, y, train_idx, val_idx, test_idx, groups, model_name):
    """Train and evaluate one model on the shared song-independent split."""
    X_train, y_train = X[train_idx], y[train_idx]
    weights = None
    if model_name == "hist_gradient_boosting":
        weights = compute_sample_weight(class_weight="balanced", y=y_train)
    start = time.perf_counter()
    if weights is None:
        model.fit(X_train, y_train)
    else:
        model.fit(X_train, y_train, sample_weight=weights)
    train_seconds = time.perf_counter() - start

    start = time.perf_counter()
    val_pred = model.predict(X[val_idx])
    validation_predict_seconds = time.perf_counter() - start
    start = time.perf_counter()
    test_pred = model.predict(X[test_idx])
    test_predict_seconds = time.perf_counter() - start

    validation_labels = np.unique(np.concatenate([y[val_idx], val_pred]))
    test_labels = np.unique(np.concatenate([y[test_idx], test_pred]))
    metrics = {
        "model": model_name,
        "validation_accuracy": accuracy_score(y[val_idx], val_pred),
        "validation_balanced_accuracy": balanced_accuracy_score(y[val_idx], val_pred),
        "validation_macro_f1": f1_score(y[val_idx], val_pred, labels=validation_labels, average="macro", zero_division=0),
        "test_accuracy": accuracy_score(y[test_idx], test_pred),
        "test_balanced_accuracy": balanced_accuracy_score(y[test_idx], test_pred),
        "test_macro_f1": f1_score(y[test_idx], test_pred, labels=test_labels, average="macro", zero_division=0),
        "test_weighted_f1": f1_score(y[test_idx], test_pred, average="weighted", zero_division=0),
        "test_macro_precision": precision_score(y[test_idx], test_pred, labels=test_labels, average="macro", zero_division=0),
        "test_macro_recall": recall_score(y[test_idx], test_pred, labels=test_labels, average="macro", zero_division=0),
        "training_seconds": train_seconds,
        "validation_prediction_ms_per_window": 1000.0 * validation_predict_seconds / max(1, len(val_idx)),
        "test_prediction_ms_per_window": 1000.0 * test_predict_seconds / max(1, len(test_idx)),
        "train_windows": len(train_idx), "validation_windows": len(val_idx), "test_windows": len(test_idx),
        "train_songs": len(set(groups[train_idx])),
        "validation_songs": len(set(groups[val_idx])),
        "test_songs": len(set(groups[test_idx])),
    }
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true", category=UserWarning)
        report = classification_report(y[test_idx], test_pred, labels=test_labels,
                                       output_dict=True, zero_division=0)
    predictions = {"song_id": groups[test_idx], "actual": y[test_idx], "predicted": test_pred}
    return metrics, report, predictions


def save_report_csv(report, path: Path):
    rows = []
    for label, values in report.items():
        if isinstance(values, dict):
            rows.append({"class": label, **values})
        else:
            rows.append({"class": label, "value": values})
    columns = sorted({key for row in rows for key in row})
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def train_and_export(model, model_name, dataset_zip, output_model,
                     max_songs=None, window_seconds=4.0, stride_seconds=1.0,
                     min_chord_fraction=0.65, random_state=42):
    """Shared training/evaluation/export workflow used by the three model scripts."""
    print("Reading POP909 MELODY MIDI tracks and chord_midi.txt labels...")
    X, y, groups = collect_training_examples(
        dataset_zip, max_songs=max_songs, window_seconds=window_seconds,
        stride_seconds=stride_seconds, min_chord_fraction=min_chord_fraction,
    )
    train_idx, val_idx, test_idx = split_by_song(X, y, groups, random_state=random_state)
    print("\nSONG-INDEPENDENT SPLIT")
    for name, idx in (("Train", train_idx), ("Validation", val_idx), ("Test", test_idx)):
        print(f"{name:12s}: {len(idx):,} windows from {len(set(groups[idx]))} songs")

    metrics, report, predictions = evaluate_model(
        model, X, y, train_idx, val_idx, test_idx, groups, model_name
    )
    save_path = Path(output_model)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model": model, "model_name": model_name,
        "feature_version": FEATURE_VERSION, "frame_rate": FRAME_RATE,
        "window_seconds": window_seconds, "stride_seconds": stride_seconds,
        "classes": list(model.classes_), "dataset": "POP909",
        "split": "80/10/10 by song ID",
        "training_note": "Input: POP909 MELODY MIDI pitch features. Target: chord_midi.txt. Piano accompaniment is not used as an input.",
        "metrics": {k: float(v) if isinstance(v, (np.floating, float)) else int(v)
                    for k, v in metrics.items() if k != "model"},
    }
    joblib.dump(bundle, save_path)
    report_path = save_path.with_name(save_path.stem + "_classification_report.csv")
    save_report_csv(report, report_path)
    pred_path = save_path.with_name(save_path.stem + "_test_predictions.csv")
    with pred_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["song_id", "actual_chord", "predicted_chord"])
        writer.writerows(zip(predictions["song_id"], predictions["actual"], predictions["predicted"]))

    print(f"\nMODEL: {model_name}")
    print(f"Validation accuracy      : {metrics['validation_accuracy']:.4f}")
    print(f"Validation macro-F1      : {metrics['validation_macro_f1']:.4f}")
    print(f"Test accuracy            : {metrics['test_accuracy']:.4f}")
    print(f"Test balanced accuracy   : {metrics['test_balanced_accuracy']:.4f}")
    print(f"Test macro-F1            : {metrics['test_macro_f1']:.4f}")
    print(f"Test weighted-F1         : {metrics['test_weighted_f1']:.4f}")
    print(f"Training time            : {metrics['training_seconds']:.2f}s")
    print(f"Saved model              : {save_path}")
    print(f"Saved report             : {report_path}")
    print(f"Saved test predictions   : {pred_path}")
    return metrics
