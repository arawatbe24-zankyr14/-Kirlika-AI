"""Kirlika inference backend trained from POP909.

Input: uploaded singing/humming audio (>=10 seconds)
Processing: pYIN pitch extraction -> POP909-trained chord model
Output: original voice + synthesized detected melody + chord pad

No kick, snare, hi-hat, drums, or percussion tracks are generated.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import librosa
import numpy as np
import pretty_midi
import soundfile as sf
from scipy.ndimage import median_filter

from kirlika_dataset import (
    FRAME_RATE, FEATURE_VERSION, melody_feature_vector, chord_symbol_to_notes,
)

SAMPLE_RATE = 22050
MIN_DURATION_SECONDS = 10.0
PREDICTION_WINDOW_SECONDS = 4.0
PREDICTION_HOP_SECONDS = 1.0


def load_model_bundle(model_path: str):
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Model not found: {path}. Run the matching train_*.py script first."
        )
    bundle = joblib.load(path)
    if not isinstance(bundle, dict) or "model" not in bundle:
        raise ValueError("The model file is not a Kirlika POP909 model bundle.")
    if bundle.get("feature_version") != FEATURE_VERSION:
        raise ValueError(
            "Feature version mismatch. Keep kirlika_dataset.py from the same package."
        )
    return bundle


def extract_audio_pitch(audio: np.ndarray, sr: int = SAMPLE_RATE,
                        hop_length: int = 256):
    """Extract vocal F0 with pYIN and quantize voiced frames to MIDI notes."""
    f0, voiced_flag, voiced_prob = librosa.pyin(
        audio,
        fmin=librosa.note_to_hz("C2"),
        fmax=librosa.note_to_hz("C7"),
        sr=sr,
        frame_length=2048,
        hop_length=hop_length,
    )
    times = librosa.times_like(f0, sr=sr, hop_length=hop_length)
    valid = np.isfinite(f0) & np.asarray(voiced_flag, dtype=bool)
    if voiced_prob is not None:
        valid &= np.asarray(voiced_prob) >= 0.40
    midi_float = np.full(len(f0), -1.0, dtype=np.float32)
    if np.any(valid):
        midi_float[valid] = librosa.hz_to_midi(f0[valid])
    midi_notes = np.full(len(f0), -1, dtype=np.int16)
    midi_notes[valid] = np.rint(midi_float[valid]).astype(np.int16)

    if np.count_nonzero(valid) < 10:
        raise ValueError(
            "Not enough stable vocal pitch was detected. Try a clearer, mostly solo "
            "singing or humming recording with less background music."
        )
    return times, midi_notes, valid, hop_length


def resample_pitch_frames(times, midi_notes, valid, start, end,
                          frame_rate: int = FRAME_RATE):
    """Convert pYIN frames to the same 20-fps representation used for training."""
    duration = max(0.0, end - start)
    count = int(np.ceil(duration * frame_rate))
    grid = start + (np.arange(count, dtype=np.float64) + 0.5) / frame_rate
    result = np.full(count, -1, dtype=np.int16)
    if count == 0 or len(times) == 0:
        return result

    right = np.searchsorted(times, grid, side="left")
    right = np.clip(right, 0, len(times) - 1)
    left = np.clip(right - 1, 0, len(times) - 1)
    choose_left = np.abs(times[left] - grid) <= np.abs(times[right] - grid)
    nearest = np.where(choose_left, left, right)
    good = (np.abs(times[nearest] - grid) <= (1.5 / frame_rate)) & valid[nearest]
    result[good] = midi_notes[nearest[good]]
    return result


def extract_melody_note_events(times, midi_notes, valid, hop_length,
                               sr=SAMPLE_RATE, min_note_seconds=0.075):
    """Convert quantized pYIN frames into MIDI note events for the melody synth."""
    smoothed = midi_notes.copy()
    indices = np.flatnonzero(valid)
    if len(indices):
        # Smooth each contiguous voiced region, without smearing across silence.
        breaks = np.where(np.diff(indices) > 1)[0] + 1
        for block in np.split(indices, breaks):
            if len(block) >= 3:
                smoothed[block] = median_filter(smoothed[block], size=5, mode="nearest")

    notes = []
    i = 0
    half_frame = 0.5 * hop_length / sr
    while i < len(smoothed):
        pitch = int(smoothed[i])
        if pitch < 0 or not valid[i]:
            i += 1
            continue
        j = i + 1
        while j < len(smoothed) and valid[j] and int(smoothed[j]) == pitch:
            j += 1
        start = max(0.0, float(times[i]) - half_frame)
        end = float(times[j - 1]) + half_frame
        if end - start >= min_note_seconds:
            notes.append((pitch, start, end))
        i = j
    return notes


def predict_chord_events(times, midi_notes, valid, duration, model,
                         global_pitch_frames,
                         window_seconds=PREDICTION_WINDOW_SECONDS,
                         hop_seconds=PREDICTION_HOP_SECONDS):
    """Predict chord labels in overlapping melody windows, then smooth them."""
    windows = []
    labels = []
    confidences = []
    probability_maps = []
    for start in np.arange(0.0, max(duration, 0.01), hop_seconds):
        end = min(float(start) + window_seconds, duration)
        if end - start < 0.70:
            continue
        frames = resample_pitch_frames(times, midi_notes, valid, float(start), end)
        if np.count_nonzero(frames >= 0) < 4:
            label, confidence = "N", 0.0
        else:
            features = melody_feature_vector(frames, global_pitch_frames=global_pitch_frames).reshape(1, -1)
            probabilities = model.predict_proba(features)[0]
            best_index = int(np.argmax(probabilities))
            label = str(model.classes_[best_index])
            confidence = float(probabilities[best_index])
            probability_maps.append({str(cls): float(prob)
                                     for cls, prob in zip(model.classes_, probabilities)})
        if np.count_nonzero(frames >= 0) < 4:
            probability_maps.append({"N": 0.0})
        windows.append((float(start), min(float(start) + hop_seconds, duration)))
        labels.append(label)
        confidences.append(confidence)

    if not labels:
        raise ValueError("Could not create chord-prediction windows from this recording.")

    # Light temporal smoothing: the middle label of a 3-window neighborhood
    # is replaced by the local majority. This reduces rapid chord flicker.
    smoothed = labels.copy()
    for i in range(1, len(labels) - 1):
        neighborhood = labels[i - 1:i + 2]
        counts = {label: neighborhood.count(label) for label in set(neighborhood)}
        majority = max(counts, key=counts.get)
        if counts[majority] >= 2:
            smoothed[i] = majority

    # Preserve per-window outputs for debugging and model-to-model comparison.
    window_debug = []
    for (start, end), raw_label, final_label, probability_map in zip(
        windows, labels, smoothed, probability_maps
    ):
        # Probability is reported for the final (possibly smoothed) label.
        final_label_probability = float(probability_map.get(final_label, 0.0))
        window_debug.append({
            "start": float(start),
            "end": float(end),
            "raw_label": raw_label,
            "smoothed_label": final_label,
            "confidence": final_label_probability,
        })

    events = []
    for row in window_debug:
        start, end, label = row["start"], row["end"], row["smoothed_label"]
        if events and events[-1]["label"] == label and abs(events[-1]["end"] - start) < 1e-6:
            events[-1]["end"] = end
            events[-1]["confidence_values"].append(row["confidence"])
        else:
            events.append({
                "start": start,
                "end": end,
                "label": label,
                "confidence_values": [row["confidence"]],
            })
    for event in events:
        values = event.pop("confidence_values")
        event["mean_confidence"] = float(np.mean(values)) if values else 0.0
    return events, window_debug


def create_midi(melody_events, chord_events, midi_path, duration):
    midi = pretty_midi.PrettyMIDI(initial_tempo=100)
    melody_track = pretty_midi.Instrument(program=81, name="Detected Melody Synth")
    chord_track = pretty_midi.Instrument(program=89, name="Chord Pad")

    for pitch, start, end in melody_events:
        melody_track.notes.append(
            pretty_midi.Note(velocity=82, pitch=int(pitch),
                             start=max(0.0, float(start)),
                             end=max(float(start) + 0.06, float(end)))
        )

    for event in chord_events:
        pitches = chord_symbol_to_notes(event["label"], base_midi=48)
        for pitch in pitches:
            chord_track.notes.append(
                pretty_midi.Note(
                    velocity=62,
                    pitch=int(pitch),
                    start=float(event["start"]),
                    end=max(float(event["start"]) + 0.08, float(event["end"])),
                )
            )

    # Exactly two pitched instrument tracks. No drum/percussion track.
    midi.instruments.extend([melody_track, chord_track])
    Path(midi_path).parent.mkdir(parents=True, exist_ok=True)
    midi.write(str(midi_path))
    return midi


def render_instrument(instrument, duration, sr=SAMPLE_RATE):
    """Render one pitched MIDI instrument with a small built-in synthesizer."""
    total = int(np.ceil(duration * sr))
    audio = np.zeros(total, dtype=np.float32)
    is_melody = "MELODY" in instrument.name.upper()

    for note in instrument.notes:
        start_i = max(0, int(note.start * sr))
        end_i = min(total, int(note.end * sr))
        length = end_i - start_i
        if length < 2:
            continue
        t = np.arange(length, dtype=np.float32) / sr
        freq = 440.0 * (2.0 ** ((note.pitch - 69) / 12.0))
        phase = 2.0 * np.pi * freq * t
        if is_melody:
            wave = (np.sin(phase) + 0.22 * np.sin(2 * phase) + 0.06 * np.sin(3 * phase)) / 1.28
            amplitude, attack_s, release_s = 0.15, 0.018, 0.075
        else:
            wave = (np.sin(phase) + 0.18 * np.sin(2 * phase)) / 1.18
            amplitude, attack_s, release_s = 0.075, 0.12, 0.20

        envelope = np.ones(length, dtype=np.float32)
        attack = min(length, max(1, int(attack_s * sr)))
        release = min(length, max(1, int(release_s * sr)))
        envelope[:attack] = np.linspace(0.0, 1.0, attack, dtype=np.float32)
        envelope[-release:] *= np.linspace(1.0, 0.0, release, dtype=np.float32)
        velocity = float(note.velocity) / 100.0
        audio[start_i:end_i] += (amplitude * velocity * wave * envelope).astype(np.float32)

    return np.tanh(audio * 1.15).astype(np.float32)


def match_rms(signal, target_rms):
    rms = float(np.sqrt(np.mean(np.square(signal, dtype=np.float64)))) if len(signal) else 0.0
    if rms < 1e-8:
        return signal
    return signal * (target_rms / rms)


def _generate_from_pitch(input_path, voice, sr, duration, times, midi_notes,
                         valid, hop_length, bundle, output_dir,
                         melody_mix=0.13, chord_mix=0.20):
    """Generate stems and final mix from already-extracted pitch data."""
    model = bundle["model"]
    melody_events = extract_melody_note_events(times, midi_notes, valid, hop_length, sr)
    if not melody_events:
        raise ValueError("Pitch was detected, but no stable melody notes could be formed.")

    print("Predicting chords with the POP909-trained model...")
    global_pitch_frames = resample_pitch_frames(times, midi_notes, valid, 0.0, duration)
    chord_events, prediction_debug = predict_chord_events(
        times, midi_notes, valid, duration, model, global_pitch_frames,
        window_seconds=float(bundle.get("window_seconds", PREDICTION_WINDOW_SECONDS)),
        hop_seconds=float(bundle.get("stride_seconds", PREDICTION_HOP_SECONDS)),
    )

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = Path(input_path).stem
    midi_path = out / f"{stem}_melody_chords.mid"
    melody_path = out / f"{stem}_synth_melody.wav"
    chord_path = out / f"{stem}_chord_pad.wav"
    backing_path = out / f"{stem}_melody_and_chords.wav"
    mixed_path = out / f"{stem}_voice_plus_melody_and_chords.wav"
    report_path = out / f"{stem}_predicted_chords.txt"
    window_csv_path = out / f"{stem}_chord_prediction_windows.csv"

    midi = create_midi(melody_events, chord_events, midi_path, duration)
    melody_audio = render_instrument(midi.instruments[0], duration, sr)
    chord_audio = render_instrument(midi.instruments[1], duration, sr)

    # Every model receives identical extracted melody and mix settings.
    voice_peak = float(np.max(np.abs(voice))) + 1e-8
    voice_norm = (voice / voice_peak * 0.78).astype(np.float32)
    voice_rms = float(np.sqrt(np.mean(np.square(voice_norm, dtype=np.float64)))) + 1e-8
    melody_audio = match_rms(melody_audio, voice_rms * melody_mix)
    chord_audio = match_rms(chord_audio, voice_rms * chord_mix)

    backing = melody_audio + chord_audio
    mixed = voice_norm + backing
    peak = float(np.max(np.abs(mixed))) + 1e-8
    if peak > 0.97:
        mixed *= 0.97 / peak

    sf.write(str(melody_path), melody_audio.astype(np.float32), sr)
    sf.write(str(chord_path), chord_audio.astype(np.float32), sr)
    sf.write(str(backing_path), backing.astype(np.float32), sr)
    sf.write(str(mixed_path), mixed.astype(np.float32), sr)

    with report_path.open("w", encoding="utf-8") as f:
        f.write("Kirlika — POP909-trained chord predictions\n")
        f.write("Chord labels simplified to major/minor/sus2/sus4/dim/no-chord.\n")
        f.write("Predictions from solo voice melody are estimates, not guaranteed harmony.\n")
        f.write(f"Model: {bundle.get('model_name', 'unspecified')}\n\n")
        for event in chord_events:
            f.write(
                f"{event['start']:7.2f}s - {event['end']:7.2f}s : "
                f"{event['label']}  (mean probability={event['mean_confidence']:.3f})\n"
            )

    import csv
    with window_csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["start", "end", "raw_label", "smoothed_label", "confidence"]
        )
        writer.writeheader()
        writer.writerows(prediction_debug)

    model_name = bundle.get("model_name", "unspecified")
    print(f"\nModel used: {model_name}")
    if bundle.get("metrics"):
        print("Held-out symbolic test accuracy:", bundle["metrics"].get("test_accuracy", "not recorded"))
    print("\nPredicted chord progression:")
    for event in chord_events:
        print(f"  {event['start']:6.1f}s–{event['end']:6.1f}s  {event['label']} "
              f"(confidence {event['mean_confidence']:.2f})")
    print("\nGenerated files:")
    for label, path in [
        ("Final voice + melody + chords", mixed_path),
        ("Synthesized melody only", melody_path),
        ("Chord pad only", chord_path),
        ("MIDI (two pitched tracks, no percussion)", midi_path),
        ("Chord report", report_path),
        ("Per-window prediction CSV", window_csv_path),
    ]:
        print(f"  {label}: {path}")

    return {
        "mixed_audio": str(mixed_path),
        "melody_audio": str(melody_path),
        "chord_audio": str(chord_path),
        "accompaniment_audio": str(backing_path),
        "midi": str(midi_path),
        "chord_report": str(report_path),
        "chords": chord_events,
        "melody_note_count": len(melody_events),
        "mean_chord_confidence": float(np.mean([r["confidence"] for r in prediction_debug])) if prediction_debug else 0.0,
        "model_name": model_name,
        "model_metrics": bundle.get("metrics", {}),
        "window_predictions_csv": str(window_csv_path),
    }


def _load_voice_and_pitch(input_path):
    """Load one voice recording and extract pitch once for fair model A/B tests."""
    input_path = Path(input_path)
    if not input_path.exists():
        raise FileNotFoundError(f"Audio file not found: {input_path}")
    print(f"Loading voice recording: {input_path}")
    voice, sr = librosa.load(str(input_path), sr=SAMPLE_RATE, mono=True)
    duration = float(librosa.get_duration(y=voice, sr=sr))
    if duration < MIN_DURATION_SECONDS:
        raise ValueError(
            f"Recording is {duration:.1f}s. Kirlika requires at least "
            f"{MIN_DURATION_SECONDS:.0f} seconds."
        )
    if float(np.max(np.abs(voice))) < 1e-5:
        raise ValueError("The recording appears to be silent.")
    print("Extracting vocal melody with librosa.pyin (once for this recording)...")
    times, midi_notes, valid, hop_length = extract_audio_pitch(voice, sr)
    return input_path, voice, sr, duration, times, midi_notes, valid, hop_length


def process_audio(input_path, model_path="kirlika_pop909_model.joblib",
                  output_dir="kirlika_pop909_output", melody_mix=0.13,
                  chord_mix=0.20):
    """Process one voice recording using one trained classifier."""
    bundle = load_model_bundle(model_path)
    args = _load_voice_and_pitch(input_path)
    return _generate_from_pitch(
        *args, bundle=bundle, output_dir=output_dir,
        melody_mix=melody_mix, chord_mix=chord_mix,
    )


def compare_models_on_audio(input_path, model_paths, output_dir="kirlika_model_auditions",
                            melody_mix=0.13, chord_mix=0.20):
    """Audition 2+ saved models on the SAME extracted melody and voice recording.

    model_paths: dict such as {"Random Forest": "rf.joblib", "Extra Trees": "et.joblib"}.
    Pitch extraction is performed once and reused for all models. Each model
    gets its own output folder and separate chord/mix WAVs. This is offline
    batch audition in Colab, not live microphone streaming.
    """
    if not isinstance(model_paths, dict) or len(model_paths) < 2:
        raise ValueError("Pass a dictionary with paths for at least two trained models.")

    shared_audio_pitch = _load_voice_and_pitch(input_path)
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    results = {}
    for display_name, model_path in model_paths.items():
        safe_name = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in display_name)
        print("\n" + "#" * 68)
        print(f"AUDITIONING MODEL: {display_name}")
        print("#" * 68)
        bundle = load_model_bundle(model_path)
        results[display_name] = _generate_from_pitch(
            *shared_audio_pitch,
            bundle=bundle,
            output_dir=root / safe_name,
            melody_mix=melody_mix,
            chord_mix=chord_mix,
        )
    return results


def main():
    parser = argparse.ArgumentParser(description="Kirlika POP909 audio backend")
    parser.add_argument("--input", required=True, help="Singing/humming audio, WAV recommended")
    parser.add_argument("--model", default="kirlika_pop909_model.joblib",
                        help="Path to a model bundle produced by one of the train_*.py scripts")
    parser.add_argument("--output", default="kirlika_pop909_output")
    parser.add_argument("--melody_mix", type=float, default=0.13)
    parser.add_argument("--chord_mix", type=float, default=0.20)
    args = parser.parse_args()
    process_audio(
        args.input, model_path=args.model, output_dir=args.output,
        melody_mix=args.melody_mix, chord_mix=args.chord_mix,
    )


if __name__ == "__main__":
    main()
