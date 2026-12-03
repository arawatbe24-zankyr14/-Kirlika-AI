"""Shared feature and POP909-label utilities for Kirlika."""
from __future__ import annotations

from collections import Counter
import numpy as np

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
