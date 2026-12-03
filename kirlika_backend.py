"""
Kirlika audio backend: voice -> melody -> chord estimates -> MIDI -> synth -> mix.

This is a functional student-project prototype. The bundled starter model is
trained on synthetic examples; chord predictions from solo voice are uncertain.
"""

from pathlib import Path
import argparse
import warnings

import joblib
import librosa
import numpy as np
import pretty_midi
import soundfile as sf

from train_model import extract_features, PITCH_NAMES


SAMPLE_RATE = 22050
MIN_DURATION_SECONDS = 10.0
DEFAULT_SEGMENT_SECONDS = 2.5


def load_chord_model(model_path):
    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(
            f"Could not find {model_path}. Run `python train_model.py` first."
        )
    saved = joblib.load(model_path)
    if isinstance(saved, dict) and "model" in saved:
        return saved["model"]
    # Also accept a plain scikit-learn model.
    return saved


def extract_voice_melody(audio, sr=SAMPLE_RATE):
    """Use librosa.pyin to estimate the monophonic vocal pitch contour."""
    hop_length = 256
    f0, voiced_flag, voiced_probability = librosa.pyin(
        audio,
        fmin=librosa.note_to_hz("C2"),
        fmax=librosa.note_to_hz("C7"),
        sr=sr,
        frame_length=2048,
        hop_length=hop_length,
    )
    times = librosa.times_like(f0, sr=sr, hop_length=hop_length)

    voiced_mask = np.isfinite(f0)
    if voiced_probability is not None:
        voiced_mask &= voiced_probability >= 0.40
    if voiced_flag is not None:
        voiced_mask &= voiced_flag

    midi_values = np.full(len(f0), np.nan, dtype=float)
    midi_values[voiced_mask] = np.rint(
        librosa.hz_to_midi(f0[voiced_mask])
    )

    if np.count_nonzero(voiced_mask) < 8:
        raise ValueError(
            "I could not detect enough stable singing/humming notes. "
            "Try a clearer, mostly solo vocal recording."
        )

    return times, midi_values, voiced_mask


def chord_details(label):
    root_name, quality = label.split(":")
    root = PITCH_NAMES.index(root_name)
    return root, quality


def predict_chord_segments(times, midi_values, voiced_mask, model,
                           duration, segment_seconds=DEFAULT_SEGMENT_SECONDS):
    """Predict one major/minor triad per time window."""
    events = []
    starts = np.arange(0.0, duration, segment_seconds)

    for index, start in enumerate(starts):
        end = min(start + segment_seconds, duration)
        mask = (
            voiced_mask
            & (times >= start)
            & (times < end)
        )
        notes = np.rint(midi_values[mask]).astype(int)

        if len(notes) < 5:
            # For a brief vocal pause, carry forward the previous harmony.
            if events:
                label = events[-1]["label"]
            else:
                all_notes = np.rint(midi_values[voiced_mask]).astype(int)
                if len(all_notes) < 5:
                    raise ValueError("Not enough melody notes to estimate chords.")
                label = str(model.predict([extract_features(all_notes)])[0])
        else:
            features = extract_features(notes)
            label = str(model.predict([features])[0])

        root, quality = chord_details(label)
        events.append({
            "start": float(start),
            "end": float(end),
            "label": label,
            "root_pc": int(root),
            "quality": quality,
        })

    return events


def add_note(instrument, pitch, start, end, velocity=75):
    start = max(0.0, float(start))
    end = max(start + 0.08, float(end))
    instrument.notes.append(
        pretty_midi.Note(
            velocity=int(velocity),
            pitch=int(pitch),
            start=start,
            end=end,
        )
    )


def create_midi(chord_events, duration, bpm=100, midi_path="kirlika_accompaniment.mid"):
    """
    Create three MIDI parts:
    - warm synth pad playing chord triads
    - synth bass playing chord roots
    - simple electronic kick/snare/hat groove
    """
    midi = pretty_midi.PrettyMIDI(initial_tempo=float(bpm))

    pad = pretty_midi.Instrument(program=89, name="Warm Synth Pad")
    bass = pretty_midi.Instrument(program=38, name="Synth Bass")
    drums = pretty_midi.Instrument(program=0, is_drum=True, name="Electronic Drums")

    beat = 60.0 / float(bpm)

    for event in chord_events:
        start, end = event["start"], event["end"]
        root = event["root_pc"]
        third = 4 if event["quality"] == "maj" else 3
        chord_pitches = [48 + root, 48 + (root + third) % 12, 48 + (root + 7) % 12]

        # Sustained chord pad.
        for pitch in chord_pitches:
            add_note(pad, pitch, start, end, velocity=64)

        # Bass roots, repeated on alternating beats.
        bass_time = start
        while bass_time < end - 0.05:
            bass_end = min(bass_time + beat * 0.82, end)
            add_note(bass, 36 + root, bass_time, bass_end, velocity=82)
            bass_time += beat * 2.0

    # Basic 4/4 electronic groove across the full clip.
    beat_index = 0
    drum_time = 0.0
    while drum_time < duration:
        if beat_index % 4 in (0, 2):
            add_note(drums, 36, drum_time, drum_time + 0.16, velocity=105)  # kick
        else:
            add_note(drums, 38, drum_time, drum_time + 0.14, velocity=78)   # snare

        add_note(drums, 42, drum_time, drum_time + 0.07, velocity=48)       # closed hat
        drum_time += beat
        beat_index += 1

    midi.instruments.extend([pad, bass, drums])
    midi_path = Path(midi_path)
    midi_path.parent.mkdir(parents=True, exist_ok=True)
    midi.write(str(midi_path))
    return midi


def _render_drum(pitch, length, sr, rng):
    t = np.arange(length, dtype=np.float32) / sr
    if pitch == 36:  # kick: decaying low-frequency sweep
        freq = 42.0 + 90.0 * np.exp(-18.0 * t)
        phase = 2.0 * np.pi * np.cumsum(freq) / sr
        signal = np.sin(phase) * np.exp(-9.0 * t)
    elif pitch == 38:  # snare: noise plus a short body tone
        noise = rng.standard_normal(length).astype(np.float32)
        signal = (0.72 * noise + 0.28 * np.sin(2*np.pi*185*t)) * np.exp(-22*t)
    else:  # closed hi-hat
        noise = rng.standard_normal(length).astype(np.float32)
        signal = noise * np.exp(-58*t)
    return signal.astype(np.float32)


def render_midi_with_simple_synth(midi, duration, sr=SAMPLE_RATE):
    """
    Render the generated MIDI with basic oscillators, so no external SoundFont
    or FluidSynth installation is required.
    """
    total_samples = int(np.ceil(duration * sr))
    output = np.zeros(total_samples, dtype=np.float32)
    rng = np.random.default_rng(7)

    for instrument in midi.instruments:
        for note in instrument.notes:
            start_idx = max(0, int(note.start * sr))
            end_idx = min(total_samples, int(note.end * sr))
            length = end_idx - start_idx
            if length <= 2:
                continue

            if instrument.is_drum:
                drum = _render_drum(note.pitch, length, sr, rng)
                output[start_idx:end_idx] += drum * (0.055 * note.velocity / 100.0)
                continue

            t = np.arange(length, dtype=np.float32) / sr
            frequency = 440.0 * (2.0 ** ((note.pitch - 69) / 12.0))
            phase = 2.0 * np.pi * frequency * t

            if instrument.program == 89:  # pad: soft layered harmonics
                wave = (
                    np.sin(phase)
                    + 0.24 * np.sin(2*phase)
                    + 0.10 * np.sin(3*phase)
                ) / 1.34
                amplitude = 0.075
                attack_seconds, release_seconds = 0.12, 0.18
            else:  # synth bass
                wave = np.sin(phase) + 0.12 * np.sin(2*phase)
                amplitude = 0.12
                attack_seconds, release_seconds = 0.015, 0.08

            envelope = np.ones(length, dtype=np.float32)
            attack = min(length, int(attack_seconds * sr))
            release = min(length, int(release_seconds * sr))
            if attack > 0:
                envelope[:attack] = np.linspace(0, 1, attack, dtype=np.float32)
            if release > 0:
                envelope[-release:] *= np.linspace(1, 0, release, dtype=np.float32)

            velocity_gain = note.velocity / 100.0
            output[start_idx:end_idx] += (
                amplitude * velocity_gain * wave * envelope
            ).astype(np.float32)

    # Gentle saturation prevents excessive summation peaks.
    output = np.tanh(output * 1.35).astype(np.float32)
    return output


def process_audio(input_path, model_path="chord_model.joblib",
                  output_dir="kirlika_output", segment_seconds=DEFAULT_SEGMENT_SECONDS,
                  bpm=100):
    input_path = Path(input_path)
    if not input_path.exists():
        raise FileNotFoundError(f"Audio file not found: {input_path}")

    print(f"Loading: {input_path}")
    audio, sr = librosa.load(str(input_path), sr=SAMPLE_RATE, mono=True)
    duration = librosa.get_duration(y=audio, sr=sr)

    if duration < MIN_DURATION_SECONDS:
        raise ValueError(
            f"Audio is {duration:.1f}s long. Kirlika requires at least "
            f"{MIN_DURATION_SECONDS:.0f} seconds."
        )
    if np.max(np.abs(audio)) < 1e-5:
        raise ValueError("The uploaded audio appears to be silent.")

    model = load_chord_model(model_path)

    print("Extracting vocal melody with librosa.pyin...")
    times, midi_values, voiced_mask = extract_voice_melody(audio, sr)

    print("Predicting chords...")
    chord_events = predict_chord_segments(
        times, midi_values, voiced_mask, model, duration, segment_seconds
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = input_path.stem

    midi_path = output_dir / f"{stem}_accompaniment.mid"
    accompaniment_path = output_dir / f"{stem}_accompaniment.wav"
    mixed_path = output_dir / f"{stem}_with_accompaniment.wav"
    chord_path = output_dir / f"{stem}_chords.txt"

    midi = create_midi(chord_events, duration, bpm=bpm, midi_path=midi_path)
    accompaniment = render_midi_with_simple_synth(midi, duration, sr)

    # Keep the original vocal prominent and set accompaniment below it.
    voice_peak = float(np.max(np.abs(audio))) + 1e-8
    voice = audio / voice_peak * 0.78

    accompaniment_peak = float(np.max(np.abs(accompaniment))) + 1e-8
    accompaniment = accompaniment / accompaniment_peak
    voice_rms = float(np.sqrt(np.mean(voice**2))) + 1e-8
    accompaniment_rms = float(np.sqrt(np.mean(accompaniment**2))) + 1e-8
    accompaniment_gain = (0.32 * voice_rms) / accompaniment_rms
    accompaniment = accompaniment * accompaniment_gain

    mixed = voice + accompaniment
    mixed_peak = float(np.max(np.abs(mixed))) + 1e-8
    if mixed_peak > 0.97:
        mixed = mixed * (0.97 / mixed_peak)

    sf.write(str(accompaniment_path), accompaniment.astype(np.float32), sr)
    sf.write(str(mixed_path), mixed.astype(np.float32), sr)

    with chord_path.open("w", encoding="utf-8") as f:
        f.write("Kirlika estimated chord sequence\n")
        f.write("Note: predictions are experimental and may be musically incorrect.\n\n")
        for event in chord_events:
            f.write(
                f"{event['start']:6.2f}s - {event['end']:6.2f}s : "
                f"{event['label']}\n"
            )

    print("\nEstimated chords:")
    for event in chord_events:
        print(f"  {event['start']:5.1f}s–{event['end']:5.1f}s  {event['label']}")

    print("\nFinished. Files created:")
    print(f"  Mixed voice + accompaniment: {mixed_path}")
    print(f"  Accompaniment stem:           {accompaniment_path}")
    print(f"  MIDI file:                    {midi_path}")
    print(f"  Chord report:                 {chord_path}")

    return {
        "mixed_audio": str(mixed_path),
        "accompaniment_audio": str(accompaniment_path),
        "midi": str(midi_path),
        "chord_report": str(chord_path),
        "chords": chord_events,
    }


def main():
    parser = argparse.ArgumentParser(description="Kirlika voice accompaniment backend")
    parser.add_argument("--input", help="Path to a singing/humming audio file")
    parser.add_argument("--model", default="chord_model.joblib")
    parser.add_argument("--output", default="kirlika_output")
    parser.add_argument("--bpm", type=float, default=100)
    parser.add_argument("--segment-seconds", type=float, default=DEFAULT_SEGMENT_SECONDS)
    args = parser.parse_args()

    if not args.input:
        parser.error("Please provide --input path/to/your_voice.wav")

    process_audio(
        args.input,
        model_path=args.model,
        output_dir=args.output,
        segment_seconds=args.segment_seconds,
        bpm=args.bpm,
    )


if __name__ == "__main__":
    main()
