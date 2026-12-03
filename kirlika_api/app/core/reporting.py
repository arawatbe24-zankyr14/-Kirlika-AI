"""Experiment summary JSON and chord progression CSV reporting (Cells 88-89)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd


def load_optional_model_comparison(csv_path: Optional[Path]) -> List[Dict[str, Any]]:
    """Optionally load Saraga four-model benchmark CSV when configured and present."""
    if csv_path is None or not Path(csv_path).is_file():
        return []
    df = pd.read_csv(csv_path)
    return df.to_dict(orient="records")


def build_experiment_summary(
    input_audio: str,
    audio_duration_s: float,
    estimated_bpm: float,
    key_info: Dict[str, Any],
    confident_melody_frames: int,
    progression_df: pd.DataFrame,
    merged_progression_df: pd.DataFrame,
    synthesis_mode: str,
    model_comparison: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Construct the Kirlika_V3_Experiment_Summary.json payload (Cell 89)."""
    return {
        "project": "Kirlika V3.2",
        "input_audio": input_audio,
        "audio_duration_s": round(float(audio_duration_s), 3),
        "estimated_bpm": round(float(estimated_bpm), 3),
        "estimated_key": key_info["key"],
        "key_profile_correlation": round(float(key_info["correlation"]), 4),
        "confident_melody_frames": int(confident_melody_frames),
        "chord_decision_windows": int(len(progression_df)),
        "merged_chord_sections": int(len(merged_progression_df)),
        "chord_progression": (
            merged_progression_df["chord"].tolist()
            if not merged_progression_df.empty
            else []
        ),
        "synthesis_mode": synthesis_mode,
        "swara_model": "Not evaluated (optional for accompaniment)",
        "swara_pseudo_label_test_accuracy": None,
        "swara_pseudo_label_test_macro_f1": None,
        "model_comparison": model_comparison or [],
        "note": (
            "Saraga does not supply chord labels in its documented annotation set. "
            "Chord selection here is theory-guided."
        ),
    }


def save_reports(
    output_dir: Path,
    progression_df: pd.DataFrame,
    summary: Dict[str, Any],
) -> Tuple[Path, Path]:
    """Write kirlika_v3_chord_progression.csv and Kirlika_V3_Experiment_Summary.json."""
    output_dir.mkdir(parents=True, exist_ok=True)
    chords_csv_path = output_dir / "kirlika_v3_chord_progression.csv"
    summary_json_path = output_dir / "Kirlika_V3_Experiment_Summary.json"

    if not progression_df.empty:
        progression_df.to_csv(chords_csv_path, index=False)
    else:
        pd.DataFrame(
            columns=[
                "segment",
                "start_s",
                "end_s",
                "duration_s",
                "degree",
                "chord",
                "melody_compatibility",
            ]
        ).to_csv(chords_csv_path, index=False)

    with open(summary_json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    return chords_csv_path, summary_json_path
