"""Train Kirlika's melody-to-chord model from the user's POP909 ZIP archive.

The script reads the MELODY track from each song's MIDI and aligns it with
chord_midi.txt. It creates fixed 2-second windows, uses the dominant chord as
the target label, and splits by SONG (not by window) to prevent leakage.
"""
from __future__ import annotations

import argparse
import io
import re
import zipfile
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import pretty_midi
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report
from sklearn.model_selection import GroupShuffleSplit

from kirlika_features import (
    FRAME_RATE, FEATURE_VERSION, midi_events_to_pitch_frames,
    melody_feature_vector, dominant_chord_for_window,
)

SONG_MIDI_RE = re.compile(r"(?:^|/)POP909/(\d{3})/\1\.mid$")


def discover_songs(zf: zipfile.ZipFile):
    songs = {}
    for name in zf.namelist():
        match = SONG_MIDI_RE.search(name)
        if match:
            songs[match.group(1)] = name
    return sorted(songs.items(), key=lambda item: int(item[0]))


def read_chord_annotations(zf, midi_member: str):
    parent = midi_member.rsplit("/", 1)[0]
    annotation_member = parent + "/chord_midi.txt"
    raw = zf.read(annotation_member).decode("utf-8-sig", errors="replace")
    events = []
    for line_number, line in enumerate(raw.splitlines(), start=1):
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


def collect_training_examples(dataset_zip: str, max_songs: int | None = None,
                              window_seconds: float = 2.0,
                              stride_seconds: float = 1.0,
                              min_chord_fraction: float = 0.65):
    X, y, groups = [], [], []
    song_count = 0
    skipped = Counter()
    per_song_counts = {}

    with zipfile.ZipFile(dataset_zip, "r") as zf:
        songs = discover_songs(zf)
        if not songs:
            raise RuntimeError(
                "Could not find POP909/###/###.mid files. "
                "Upload the original POP909-Dataset-master.zip archive."
            )
        if max_songs:
            songs = songs[:max_songs]
        print(f"Found {len(songs)} song MIDI files in the archive.")

        for song_id, midi_member in songs:
            try:
                midi_bytes = zf.read(midi_member)
                midi = pretty_midi.PrettyMIDI(io.BytesIO(midi_bytes))
                melody_track = next(
                    (inst for inst in midi.instruments
                     if inst.name.strip().upper() == "MELODY"),
                    None,
                )
                if melody_track is None or not melody_track.notes:
                    skipped["missing melody notes"] += 1
                    continue

                chord_events = read_chord_annotations(zf, midi_member)
                end_time = max(event[1] for event in chord_events)
                if end_time < window_seconds:
                    skipped["song too short"] += 1
                    continue

                full_frames = midi_events_to_pitch_frames(
                    melody_track.notes, 0.0, end_time, FRAME_RATE
                )
                n_before = len(X)
                starts = np.arange(
                    0.0,
                    max(0.0, end_time - window_seconds) + 1e-6,
                    stride_seconds,
                )
                for start in starts:
                    end = start + window_seconds
                    label = dominant_chord_for_window(
                        chord_events, start, end, min_fraction=min_chord_fraction
                    )
                    if label is None:
                        skipped["ambiguous chord window"] += 1
                        continue

                    i0 = int(round(start * FRAME_RATE))
                    i1 = min(len(full_frames), int(round(end * FRAME_RATE)))
                    frames = full_frames[i0:i1]
                    if len(frames) < int(window_seconds * FRAME_RATE * 0.7):
                        skipped["short frame window"] += 1
                        continue
                    if np.count_nonzero(frames >= 0) < 4:
                        skipped["not enough melody notes"] += 1
                        continue
                    try:
                        feature = melody_feature_vector(frames, global_pitch_frames=full_frames)
                    except ValueError:
                        skipped["feature extraction failure"] += 1
                        continue

                    X.append(feature)
                    y.append(label)
                    groups.append(song_id)

                per_song_counts[song_id] = len(X) - n_before
                song_count += 1
                if song_count % 100 == 0:
                    print(f"Processed {song_count} songs; collected {len(X):,} windows...")

            except Exception as exc:
                skipped["song processing error"] += 1
                print(f"Warning: skipped song {song_id}: {exc}")

    if not X:
        raise RuntimeError(
            "No training windows were created. Check the POP909 ZIP and its folder structure."
        )

    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=str)
    groups = np.asarray(groups, dtype=str)
    print("\nDataset preparation complete")
    print(f"Songs processed: {song_count}")
    print(f"Training windows: {len(X):,}")
    print(f"Chord classes: {len(np.unique(y))}")
    print("Chord counts:")
    for label, count in Counter(y).most_common():
        print(f"  {label:10s} {count:7,d}")
    print("Skipped-window reasons:")
    for reason, count in skipped.most_common():
        print(f"  {reason:28s} {count:7,d}")

    return X, y, groups


def split_by_song(X, y, groups, random_state=42):
    """80/10/10 split with no song shared across train, validation, and test."""
    first = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=random_state)
    train_idx, hold_idx = next(first.split(X, y, groups))
    second = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=random_state + 1)
    val_rel, test_rel = next(
        second.split(X[hold_idx], y[hold_idx], groups[hold_idx])
    )
    val_idx = hold_idx[val_rel]
    test_idx = hold_idx[test_rel]
    return train_idx, val_idx, test_idx


def main():
    parser = argparse.ArgumentParser(description="Train Kirlika on POP909")
    parser.add_argument("--dataset_zip", required=True, help="Path to POP909-Dataset-master.zip")
    parser.add_argument("--output_model", default="kirlika_pop909_model.joblib")
    parser.add_argument("--max_songs", type=int, default=None,
                        help="Optional small subset for a quick pipeline test")
    parser.add_argument("--window_seconds", type=float, default=4.0)
    parser.add_argument("--stride_seconds", type=float, default=1.0)
    parser.add_argument("--min_chord_fraction", type=float, default=0.65)
    args = parser.parse_args()

    print("Reading POP909 annotations and MELODY MIDI tracks...")
    X, y, groups = collect_training_examples(
        args.dataset_zip,
        max_songs=args.max_songs,
        window_seconds=args.window_seconds,
        stride_seconds=args.stride_seconds,
        min_chord_fraction=args.min_chord_fraction,
    )
    train_idx, val_idx, test_idx = split_by_song(X, y, groups)
    print(
        f"\nSong-independent split: train={len(train_idx):,}, "
        f"validation={len(val_idx):,}, test={len(test_idx):,} windows"
    )
    print(
        "Unique songs: train={}, validation={}, test={}".format(
            len(set(groups[train_idx])), len(set(groups[val_idx])), len(set(groups[test_idx]))
        )
    )

    model = RandomForestClassifier(
        n_estimators=250,
        max_depth=24,
        min_samples_leaf=2,
        max_features="sqrt",
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=42,
    )
    print("\nTraining Random Forest chord classifier...")
    model.fit(X[train_idx], y[train_idx])

    val_pred = model.predict(X[val_idx])
    test_pred = model.predict(X[test_idx])
    print("\nValidation accuracy:", round(accuracy_score(y[val_idx], val_pred), 4))
    print("Validation balanced accuracy:", round(balanced_accuracy_score(y[val_idx], val_pred), 4))
    print("\nTest accuracy:", round(accuracy_score(y[test_idx], test_pred), 4))
    print("Test balanced accuracy:", round(balanced_accuracy_score(y[test_idx], test_pred), 4))
    print("\nTest classification report:")
    print(classification_report(
        y[test_idx], test_pred, labels=np.unique(y[test_idx]), zero_division=0
    ))
    print("Note: the split is by song, so the same song never appears in both train and test.")

    output_path = Path(args.output_model)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model": model,
        "feature_version": FEATURE_VERSION,
        "frame_rate": FRAME_RATE,
        "window_seconds": args.window_seconds,
        "stride_seconds": args.stride_seconds,
        "classes": list(model.classes_),
        "dataset": "POP909",
        "training_note": (
            "Trained from POP909 MELODY MIDI tracks and chord_midi.txt. "
            "Chord extensions/inversions simplified to major, minor, sus2, sus4, dim, or N."
        ),
        "metrics": {
            "validation_accuracy": float(accuracy_score(y[val_idx], val_pred)),
            "validation_balanced_accuracy": float(balanced_accuracy_score(y[val_idx], val_pred)),
            "test_accuracy": float(accuracy_score(y[test_idx], test_pred)),
            "test_balanced_accuracy": float(balanced_accuracy_score(y[test_idx], test_pred)),
        },
    }
    joblib.dump(bundle, output_path)
    print(f"\nSaved trained model: {output_path.resolve()}")
    print("This model expects features created by kirlika_features.py.")


if __name__ == "__main__":
    main()
