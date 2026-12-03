"""Unit tests for V3.2 consensus pitch fusion, harmony engine, voicing, and reporting."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

API_ROOT = Path(__file__).resolve().parent.parent
if str(API_ROOT) not in sys.path:
    sys.path.insert(0, str(API_ROOT))

from app.core.harmony_engine import (  # noqa: E402
    chord_emission_score,
    diatonic_chords,
    estimate_key_from_melody,
    merge_adjacent_chords,
    parse_manual_key,
    segment_melody_histogram,
    select_chord_progression,
    transition_bonus,
)
from app.core.midi_synthesizer import chord_voicing  # noqa: E402
from app.core.pitch_extraction import compute_consensus_melody  # noqa: E402
from app.core.reporting import build_experiment_summary, save_reports  # noqa: E402


class TestPitchConsensus(unittest.TestCase):
    def test_consensus_fuses_three_trackers_and_drops_single_tracker_frames(self) -> None:
        times = np.arange(12) * 0.01
        crepe_df = pd.DataFrame(
            {
                "time_s": times,
                "f0_hz": [261.63] * 10 + [261.63, 0.0],
                "confidence": [0.9] * 12,
                "reliable": [True] * 11 + [False],
            }
        )
        rmvpe_df = pd.DataFrame(
            {
                "time_s": times,
                "f0_hz": [262.0] * 10 + [0.0, 0.0],
                "reliable": [True] * 10 + [False, False],
            }
        )
        fcpe_df = pd.DataFrame(
            {
                "time_s": times,
                "f0_hz": [261.0] * 10 + [0.0, 0.0],
                "reliable": [True] * 10 + [False, False],
            }
        )

        result = compute_consensus_melody(crepe_df, rmvpe_df, fcpe_df)
        self.assertEqual(result.confident_frames, 10)
        self.assertTrue(all(result.clean_melody["pitch_class"] == 0))  # C
        self.assertGreater(result.mean_agreement_score, 0.9)

    def test_consensus_rejects_large_frame_mismatch(self) -> None:
        df_a = pd.DataFrame({"time_s": [0.0, 0.01], "f0_hz": [220.0, 220.0]})
        df_b = pd.DataFrame({"time_s": [0.0, 0.01, 0.02, 0.03], "f0_hz": [220.0] * 4})
        with self.assertRaises(ValueError):
            compute_consensus_melody(df_a, df_b, df_a)


class TestHarmonyEngine(unittest.TestCase):
    def test_parse_manual_key(self) -> None:
        self.assertEqual(parse_manual_key("C# major"), (1, "major"))
        self.assertEqual(parse_manual_key("Db minor"), (1, "minor"))
        self.assertIsNone(parse_manual_key(None))
        with self.assertRaises(ValueError):
            parse_manual_key("H major")

    def test_key_estimation_and_viterbi_progression(self) -> None:
        # I (C:maj) -> V (G:maj) -> I (C:maj) melody in C major (includes F to disambiguate from G major)
        times = np.arange(120) * 0.1
        pcs = [0, 4, 7, 0] * 10 + [7, 11, 2, 5] * 10 + [0, 4, 7, 0] * 10
        melody = pd.DataFrame({"time_s": times, "pitch_class": pcs})

        key_info = estimate_key_from_melody(melody)
        self.assertEqual(key_info["key"], "C major")

        segments = pd.DataFrame(
            {
                "start_s": [0.0, 2.0, 4.0, 6.0, 8.0, 10.0],
                "end_s": [2.0, 4.0, 6.0, 8.0, 10.0, 12.0],
            }
        )
        progression = select_chord_progression(melody, segments, key_info)
        self.assertEqual(len(progression), 6)
        self.assertEqual(progression.iloc[0]["chord"], "C:maj")
        self.assertEqual(progression.iloc[2]["chord"], "G:maj")
        self.assertEqual(progression.iloc[4]["chord"], "C:maj")

        merged = merge_adjacent_chords(progression)
        self.assertEqual(len(merged), 3)
        self.assertEqual(merged["chord"].tolist(), ["C:maj", "G:maj", "C:maj"])
        self.assertAlmostEqual(merged.iloc[0]["duration_s"], 4.0)

    def test_diatonic_chords_and_scoring(self) -> None:
        chords = diatonic_chords(0, "major")
        self.assertEqual(
            [c["name"] for c in chords],
            ["C:maj", "D:min", "E:min", "F:maj", "G:maj", "A:min", "B:dim"],
        )
        self.assertGreater(transition_bonus(5, 1), transition_bonus(1, 3))
        hist = segment_melody_histogram(
            pd.DataFrame({"time_s": [0.1, 0.2, 0.3], "pitch_class": [0, 4, 7]}),
            0.0,
            1.0,
        )
        self.assertAlmostEqual(
            chord_emission_score(hist, chords[0], [0, 2, 4, 5, 7, 9, 11]),
            1.0,
        )


class TestVoicingAndReporting(unittest.TestCase):
    def test_chord_voicing_bounds_and_smoothness(self) -> None:
        v1 = chord_voicing(0, [0, 4, 7], previous=None)
        v2 = chord_voicing(7, [0, 4, 7], previous=v1)
        self.assertTrue(all(48 <= n <= 84 for n in v1))
        self.assertTrue(all(48 <= n <= 84 for n in v2))

    def test_save_reports_creates_csv_and_json(self) -> None:
        progression_df = pd.DataFrame(
            [
                {
                    "segment": 1,
                    "start_s": 0.0,
                    "end_s": 2.0,
                    "duration_s": 2.0,
                    "degree": 1,
                    "chord": "C:maj",
                    "melody_compatibility": 0.95,
                }
            ]
        )
        summary = build_experiment_summary(
            input_audio="sample.wav",
            audio_duration_s=6.0,
            estimated_bpm=100.0,
            key_info={"key": "C major", "correlation": 0.88},
            confident_melody_frames=500,
            progression_df=progression_df,
            merged_progression_df=progression_df,
            synthesis_mode="pretty_midi_synthesize",
        )
        with tempfile.TemporaryDirectory() as tmp:
            csv_path, json_path = save_reports(Path(tmp), progression_df, summary)
            self.assertTrue(csv_path.is_file())
            self.assertTrue(json_path.is_file())
            loaded = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertEqual(loaded["project"], "Kirlika V3.2")
            self.assertEqual(loaded["chord_progression"], ["C:maj"])


if __name__ == "__main__":
    unittest.main()
