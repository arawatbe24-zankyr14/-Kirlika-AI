"""Key estimation, beat segmentation, Viterbi chord selection, and merging (Cells 76-82)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
NOTE_ALIASES = {
    "C": 0, "B#": 0,
    "C#": 1, "DB": 1,
    "D": 2,
    "D#": 3, "EB": 3,
    "E": 4, "FB": 4,
    "F": 5, "E#": 5,
    "F#": 6, "GB": 6,
    "G": 7,
    "G#": 8, "AB": 8,
    "A": 9,
    "A#": 10, "BB": 10,
    "B": 11, "CB": 11,
}

# Krumhansl-style key profiles (Cell 76)
MAJOR_PROFILE = np.array(
    [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88],
    dtype=float,
)
MINOR_PROFILE = np.array(
    [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17],
    dtype=float,
)

MAJOR_SCALE_OFFSETS = [0, 2, 4, 5, 7, 9, 11]
MINOR_SCALE_OFFSETS = [0, 2, 3, 5, 7, 8, 10]

PREFERRED_TRANSITIONS: Dict[Tuple[int, int], float] = {
    (2, 5): 0.15,  # ii -> V
    (5, 1): 0.17,  # V -> I
    (4, 5): 0.10,  # IV -> V
    (1, 4): 0.08,  # I -> IV
    (1, 5): 0.08,  # I -> V
    (1, 6): 0.07,  # I -> vi
    (6, 4): 0.07,  # vi -> IV
    (6, 2): 0.06,  # vi -> ii
    (3, 6): 0.06,  # iii -> vi
    (7, 1): 0.10,  # vii° -> I
}


@dataclass
class HarmonyResult:
    key_info: Dict[str, Any]
    bpm: float
    beat_times: np.ndarray
    segments: pd.DataFrame
    progression_df: pd.DataFrame
    merged_progression_df: pd.DataFrame


def parse_manual_key(manual_key: Optional[str]) -> Optional[Tuple[int, str]]:
    """Parse a manual key string such as 'C major' or 'A minor' into (root_pc, mode)."""
    if manual_key is None or not str(manual_key).strip():
        return None
    parts = str(manual_key).strip().split()
    if len(parts) != 2:
        raise ValueError(
            f"Invalid manual_key '{manual_key}'. Expected format '<Note> <major|minor>', e.g. 'C# major'."
        )
    note_token = parts[0].upper()
    mode_token = parts[1].lower()
    if note_token not in NOTE_ALIASES or mode_token not in ("major", "minor"):
        raise ValueError(
            f"Invalid manual_key '{manual_key}'. Expected note in C..B and mode 'major' or 'minor'."
        )
    return NOTE_ALIASES[note_token], mode_token


def estimate_key_from_melody(
    melody: pd.DataFrame,
    manual_key: Optional[str] = None,
) -> Dict[str, Any]:
    """Estimate major/minor tonal center from pitch-class histogram (Cell 76)."""
    pcs = melody["pitch_class"].dropna().astype(int).to_numpy()
    if len(pcs) < 8:
        raise ValueError("Not enough pitch-class observations for key estimation.")

    hist = np.bincount(pcs, minlength=12).astype(float)
    hist /= max(hist.sum(), 1.0)
    hist_centered = hist - hist.mean()

    candidates = []
    for root in range(12):
        for mode, profile in (("major", MAJOR_PROFILE), ("minor", MINOR_PROFILE)):
            template = np.roll(profile, root)
            template = template - template.mean()
            denom = np.linalg.norm(hist_centered) * np.linalg.norm(template)
            corr = float(np.dot(hist_centered, template) / denom) if denom else -1.0
            candidates.append((corr, root, mode))

    candidates.sort(reverse=True)
    best, second = candidates[0], candidates[1]
    confidence_gap = best[0] - second[0]

    key_info: Dict[str, Any] = {
        "root_pc": int(best[1]),
        "mode": best[2],
        "key": f"{NOTE_NAMES[best[1]]} {best[2]}",
        "correlation": float(best[0]),
        "gap_to_second": float(confidence_gap),
        "pitch_class_histogram": hist,
    }

    parsed_manual = parse_manual_key(manual_key)
    if parsed_manual is not None:
        key_info["root_pc"], key_info["mode"] = parsed_manual
        key_info["key"] = f"{NOTE_NAMES[key_info['root_pc']]} {key_info['mode']} (manual)"

    return key_info


def build_musical_segments(
    voice_audio: np.ndarray,
    voice_sr: int,
    voice_duration: float,
    hop_length: int = 512,
    beats_per_bar: int = 4,
    bars_per_chord: int = 1,
    manual_bpm: Optional[float] = None,
) -> Tuple[float, np.ndarray, pd.DataFrame]:
    """Track beats and group them into bar-aligned chord windows (Cell 78)."""
    import librosa

    if beats_per_bar < 1 or bars_per_chord < 1:
        raise ValueError("beats_per_bar and bars_per_chord must be >= 1.")

    estimated_tempo, beat_frames = librosa.beat.beat_track(
        y=voice_audio,
        sr=voice_sr,
        hop_length=hop_length,
        units="frames",
        trim=False,
    )
    auto_bpm = float(np.asarray(estimated_tempo).reshape(-1)[0])
    bpm = float(manual_bpm) if manual_bpm is not None else auto_bpm
    if not np.isfinite(bpm) or bpm < 35.0 or bpm > 240.0:
        bpm = 100.0

    beat_times = librosa.frames_to_time(beat_frames, sr=voice_sr, hop_length=hop_length)
    beat_interval = 60.0 / bpm
    if len(beat_times) < 4:
        beat_times = np.arange(0.0, voice_duration, beat_interval)
    else:
        positive_diffs = np.diff(beat_times)
        positive_diffs = positive_diffs[positive_diffs > 0]
        if len(positive_diffs) and manual_bpm is None:
            beat_interval = float(np.median(positive_diffs))
            bpm = 60.0 / beat_interval

    if len(beat_times) == 0 or beat_times[0] > 0.25:
        beat_times = np.insert(beat_times, 0, 0.0)

    beats_per_chord = max(1, int(beats_per_bar) * int(bars_per_chord))
    segment_starts = beat_times[::beats_per_chord]
    segment_starts = segment_starts[segment_starts < voice_duration]
    if len(segment_starts) == 0 or segment_starts[0] > 0.0:
        segment_starts = np.insert(segment_starts, 0, 0.0)

    segment_ends = np.r_[segment_starts[1:], voice_duration]
    segments = pd.DataFrame({"start_s": segment_starts, "end_s": segment_ends})
    segments = segments[segments["end_s"] > segments["start_s"]].reset_index(drop=True)

    return float(bpm), beat_times, segments


def diatonic_chords(root_pc: int, mode: str) -> List[Dict[str, Any]]:
    """Build the seven diatonic triads for the given major or natural minor key (Cell 80)."""
    if mode == "major":
        scale = MAJOR_SCALE_OFFSETS
        qualities = ["maj", "min", "min", "maj", "maj", "min", "dim"]
    else:
        scale = MINOR_SCALE_OFFSETS
        qualities = ["min", "dim", "maj", "min", "min", "maj", "maj"]

    interval_map = {"maj": [0, 4, 7], "min": [0, 3, 7], "dim": [0, 3, 6]}
    result: List[Dict[str, Any]] = []
    for degree, (offset, quality) in enumerate(zip(scale, qualities), start=1):
        chord_root = (root_pc + offset) % 12
        intervals = interval_map[quality]
        result.append(
            {
                "degree": degree,
                "root_pc": chord_root,
                "quality": quality,
                "name": f"{NOTE_NAMES[chord_root]}:{quality}",
                "pitch_classes": [(chord_root + x) % 12 for x in intervals],
                "intervals": intervals,
            }
        )
    return result


def segment_melody_histogram(melody: pd.DataFrame, start_s: float, end_s: float) -> np.ndarray:
    """Compute normalized 12-bin pitch-class distribution inside [start_s, end_s)."""
    subset = melody[(melody["time_s"] >= start_s) & (melody["time_s"] < end_s)]
    pcs = subset["pitch_class"].dropna().astype(int).to_numpy()
    if len(pcs) == 0:
        return np.zeros(12, dtype=float)
    hist = np.bincount(pcs, minlength=12).astype(float)
    return hist / max(hist.sum(), 1.0)


def chord_emission_score(hist: np.ndarray, chord: Dict[str, Any], scale_pcs: List[int]) -> float:
    """Score how well a diatonic triad explains the segment's melody histogram."""
    if hist.sum() <= 0:
        return 0.0
    chord_share = float(hist[chord["pitch_classes"]].sum())
    scale_share = float(hist[scale_pcs].sum())
    return 0.78 * chord_share + 0.22 * scale_share


def transition_bonus(previous_degree: int, current_degree: int) -> float:
    """Return harmonic progression transition bonus/penalty (Cell 80)."""
    if previous_degree == current_degree:
        return 0.025
    return PREFERRED_TRANSITIONS.get((previous_degree, current_degree), -0.035)


def select_chord_progression(
    clean_melody: pd.DataFrame,
    segments: pd.DataFrame,
    key_info: Dict[str, Any],
) -> pd.DataFrame:
    """Select optimal diatonic chord progression via Viterbi dynamic programming (Cell 80)."""
    chords = diatonic_chords(key_info["root_pc"], key_info["mode"])
    scale_offsets = MAJOR_SCALE_OFFSETS if key_info["mode"] == "major" else MINOR_SCALE_OFFSETS
    scale_pcs = [(key_info["root_pc"] + x) % 12 for x in scale_offsets]

    emissions = []
    for _, seg in segments.iterrows():
        hist = segment_melody_histogram(clean_melody, float(seg["start_s"]), float(seg["end_s"]))
        emissions.append([chord_emission_score(hist, chord, scale_pcs) for chord in chords])
    emissions_arr = np.asarray(emissions, dtype=float)

    if len(emissions_arr) == 0:
        return pd.DataFrame()

    dp = np.full_like(emissions_arr, -1e9)
    back = np.zeros_like(emissions_arr, dtype=int)
    dp[0] = emissions_arr[0]

    for t in range(1, len(emissions_arr)):
        for j, current in enumerate(chords):
            candidates = [
                dp[t - 1, k] + transition_bonus(chords[k]["degree"], current["degree"])
                for k in range(len(chords))
            ]
            best_prev = int(np.argmax(candidates))
            dp[t, j] = emissions_arr[t, j] + candidates[best_prev]
            back[t, j] = best_prev

    path = np.zeros(len(emissions_arr), dtype=int)
    path[-1] = int(np.argmax(dp[-1]))
    for t in range(len(path) - 1, 0, -1):
        path[t - 1] = back[t, path[t]]

    rows = []
    for i, chord_idx in enumerate(path):
        chord = chords[int(chord_idx)]
        seg = segments.iloc[i]
        start_s = float(seg["start_s"])
        end_s = float(seg["end_s"])
        rows.append(
            {
                "segment": i + 1,
                "start_s": start_s,
                "end_s": end_s,
                "duration_s": end_s - start_s,
                "degree": int(chord["degree"]),
                "chord": chord["name"],
                "melody_compatibility": float(emissions_arr[i, chord_idx]),
            }
        )
    return pd.DataFrame(rows)


def merge_adjacent_chords(progression: pd.DataFrame) -> pd.DataFrame:
    """Merge consecutive identical chords into sustained harmonic sections (Cell 82)."""
    if progression.empty:
        return progression.copy()

    merged: List[Dict[str, Any]] = []
    for _, row in progression.iterrows():
        item = row.to_dict()
        if merged and merged[-1]["chord"] == item["chord"]:
            merged[-1]["end_s"] = item["end_s"]
            merged[-1]["duration_s"] = merged[-1]["end_s"] - merged[-1]["start_s"]
            merged[-1]["melody_compatibility"] = max(
                merged[-1]["melody_compatibility"],
                item["melody_compatibility"],
            )
        else:
            merged.append(item)

    merged_df = pd.DataFrame(merged)
    merged_df["segment"] = np.arange(1, len(merged_df) + 1)
    return merged_df


def analyze_harmony(
    clean_melody: pd.DataFrame,
    voice_audio: np.ndarray,
    voice_sr: int,
    voice_duration: float,
    hop_length: int = 512,
    beats_per_bar: int = 4,
    bars_per_chord: int = 1,
    manual_key: Optional[str] = None,
    manual_bpm: Optional[float] = None,
) -> HarmonyResult:
    """Run key estimation, beat segmentation, Viterbi chord selection, and merging."""
    key_info = estimate_key_from_melody(clean_melody, manual_key=manual_key)
    bpm, beat_times, segments = build_musical_segments(
        voice_audio=voice_audio,
        voice_sr=voice_sr,
        voice_duration=voice_duration,
        hop_length=hop_length,
        beats_per_bar=beats_per_bar,
        bars_per_chord=bars_per_chord,
        manual_bpm=manual_bpm,
    )
    progression_df = select_chord_progression(clean_melody, segments, key_info)
    merged_progression_df = merge_adjacent_chords(progression_df)
    return HarmonyResult(
        key_info=key_info,
        bpm=bpm,
        beat_times=beat_times,
        segments=segments,
        progression_df=progression_df,
        merged_progression_df=merged_progression_df,
    )
