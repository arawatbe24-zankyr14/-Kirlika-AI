"""Voice-led MIDI arrangement, SoundFont/PrettyMIDI synthesis, and audio mixing (Cells 84-86)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

from app.core.harmony_engine import NOTE_NAMES

DEFAULT_VOICE_GAIN = 0.92
DEFAULT_ACCOMPANIMENT_GAIN = 0.22

API_ROOT = Path(__file__).resolve().parent.parent.parent

CHORD_INTERVALS = {
    "maj": [0, 4, 7],
    "min": [0, 3, 7],
    "dim": [0, 3, 6],
}


@dataclass
class SynthesisResult:
    midi_path: Path
    mixed_wav_path: Path
    piano_notes_count: int
    bass_notes_count: int
    synthesis_mode: str
    soundfont_used: Optional[str]
    mix_peak: float


def chord_voicing(
    root_pc: int,
    intervals: List[int],
    previous: Optional[List[int]] = None,
    base_midi: int = 60,
) -> List[int]:
    """Select smooth triad inversion within MIDI [48, 84] (Cell 84)."""
    base_notes = [base_midi + root_pc + x for x in intervals]
    candidates: List[List[int]] = []
    for inversion in range(len(base_notes)):
        rotated = base_notes[inversion:] + [n + 12 for n in base_notes[:inversion]]
        for octave_shift in (-12, 0, 12):
            candidate = [n + octave_shift for n in rotated]
            if min(candidate) >= 48 and max(candidate) <= 84:
                candidates.append(candidate)

    if not candidates:
        return base_notes
    if previous is None:
        target_mid = 67.0
        return min(candidates, key=lambda c: abs(float(np.mean(c)) - target_mid))
    return min(candidates, key=lambda c: sum(abs(a - b) for a, b in zip(c, previous)))


def build_accompaniment_midi(
    progression: pd.DataFrame,
    bpm: float,
    piano_velocity: int = 48,
    bass_velocity: int = 56,
    piano_program: int = 0,
    bass_program: int = 32,
):
    """Build two-track PrettyMIDI accompaniment (Kirlika Soft Piano + Bass) (Cell 84)."""
    import pretty_midi

    midi = pretty_midi.PrettyMIDI(initial_tempo=float(bpm))
    piano = pretty_midi.Instrument(program=piano_program, name="Kirlika Soft Piano")
    bass = pretty_midi.Instrument(program=bass_program, name="Kirlika Bass")
    previous_voicing: Optional[List[int]] = None

    for _, row in progression.iterrows():
        label = str(row["chord"])
        root_name, quality = label.split(":")
        root_pc = NOTE_NAMES.index(root_name)
        intervals = CHORD_INTERVALS[quality]

        start = max(0.0, float(row["start_s"]))
        end = max(start + 0.05, float(row["end_s"]))
        note_end = max(start + 0.04, end - 0.04)

        voicing = chord_voicing(root_pc, intervals, previous_voicing)
        previous_voicing = voicing

        for note in voicing:
            piano.notes.append(
                pretty_midi.Note(
                    velocity=int(piano_velocity),
                    pitch=int(note),
                    start=start,
                    end=note_end,
                )
            )

        if end - start >= 2.0:
            accent_pitch = int(max(voicing) + 12)
            accent_start = start + (end - start) * 0.52
            accent_end = min(end - 0.02, accent_start + min(0.35, (end - start) * 0.12))
            if accent_end > accent_start:
                piano.notes.append(
                    pretty_midi.Note(
                        velocity=max(25, int(piano_velocity * 0.62)),
                        pitch=accent_pitch,
                        start=accent_start,
                        end=accent_end,
                    )
                )

        bass_root = 36 + root_pc
        bass_fifth = 36 + ((root_pc + 7) % 12)
        midpoint = start + (end - start) * 0.52
        if midpoint - start > 0.12:
            bass.notes.append(
                pretty_midi.Note(
                    velocity=int(bass_velocity),
                    pitch=bass_root,
                    start=start,
                    end=midpoint,
                )
            )
        if end - midpoint > 0.12:
            bass.notes.append(
                pretty_midi.Note(
                    velocity=max(28, int(bass_velocity * 0.78)),
                    pitch=bass_fifth,
                    start=midpoint,
                    end=note_end,
                )
            )

    piano.notes.sort(key=lambda n: n.start)
    bass.notes.sort(key=lambda n: n.start)
    midi.instruments.extend([piano, bass])
    return midi, piano, bass


def locate_soundfont(configured_path: Optional[Path] = None) -> Optional[Path]:
    """Locate a General MIDI .sf2 SoundFont on Windows or Linux."""
    candidates: List[Path] = []
    if configured_path is not None:
        candidates.append(Path(configured_path))

    candidates.extend(
        [
            API_ROOT / "soundfonts" / "FluidR3_GM.sf2",
            API_ROOT / "soundfonts" / "default-GM.sf2",
            Path(r"C:\soundfonts\FluidR3_GM.sf2"),
            Path(r"C:\ProgramData\soundfonts\FluidR3_GM.sf2"),
            Path("/usr/share/sounds/sf2/FluidR3_GM.sf2"),
            Path("/usr/share/soundfonts/FluidR3_GM.sf2"),
            Path("/usr/share/sounds/sf2/default-GM.sf2"),
        ]
    )

    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def render_and_mix_audio(
    midi_accompaniment,
    voice_audio: np.ndarray,
    voice_sr: int,
    output_dir: Path,
    soundfont_path: Optional[Path] = None,
    voice_gain: float = DEFAULT_VOICE_GAIN,
    accompaniment_gain: float = DEFAULT_ACCOMPANIMENT_GAIN,
) -> Tuple[Path, np.ndarray, str, Optional[str], float]:
    """Render MIDI via FluidSynth (if available) or PrettyMIDI fallback and mix with vocal."""
    import soundfile as sf

    output_dir.mkdir(parents=True, exist_ok=True)
    midi_path = output_dir / "Kirlika_V3_Accompaniment.mid"
    midi_accompaniment.write(str(midi_path))

    resolved_sf2 = locate_soundfont(soundfont_path)
    synthesis_mode = "pretty_midi_synthesize"
    soundfont_used: Optional[str] = None

    if resolved_sf2 is not None:
        try:
            accompaniment_audio = midi_accompaniment.fluidsynth(
                fs=voice_sr,
                sf2_path=str(resolved_sf2),
            )
            synthesis_mode = "fluidsynth"
            soundfont_used = str(resolved_sf2)
        except Exception:
            accompaniment_audio = midi_accompaniment.synthesize(fs=voice_sr)
    else:
        accompaniment_audio = midi_accompaniment.synthesize(fs=voice_sr)

    accompaniment_audio = np.asarray(accompaniment_audio, dtype=np.float32)
    final_length = max(len(voice_audio), len(accompaniment_audio))
    voice_pad = np.pad(voice_audio, (0, final_length - len(voice_audio)))
    accomp_pad = np.pad(accompaniment_audio, (0, final_length - len(accompaniment_audio)))

    mix = float(voice_gain) * voice_pad + float(accompaniment_gain) * accomp_pad
    peak = float(np.max(np.abs(mix))) if len(mix) else 0.0
    if peak > 0.98:
        mix = mix * (0.98 / peak)
        peak = float(np.max(np.abs(mix)))

    final_wav_path = output_dir / "Kirlika_V3_Vocal_With_Accompaniment.wav"
    sf.write(str(final_wav_path), mix.astype(np.float32), voice_sr)
    return midi_path, mix, synthesis_mode, soundfont_used, peak


def synthesize_accompaniment(
    progression: pd.DataFrame,
    bpm: float,
    voice_audio: np.ndarray,
    voice_sr: int,
    output_dir: Path,
    soundfont_path: Optional[Path] = None,
    voice_gain: float = DEFAULT_VOICE_GAIN,
    accompaniment_gain: float = DEFAULT_ACCOMPANIMENT_GAIN,
) -> SynthesisResult:
    """Build MIDI accompaniment, render audio, mix with vocal, and persist artifacts."""
    midi_accompaniment, piano_track, bass_track = build_accompaniment_midi(
        progression=progression,
        bpm=bpm,
    )
    midi_path, _, synthesis_mode, soundfont_used, mix_peak = render_and_mix_audio(
        midi_accompaniment=midi_accompaniment,
        voice_audio=voice_audio,
        voice_sr=voice_sr,
        output_dir=output_dir,
        soundfont_path=soundfont_path,
        voice_gain=voice_gain,
        accompaniment_gain=accompaniment_gain,
    )
    final_wav_path = output_dir / "Kirlika_V3_Vocal_With_Accompaniment.wav"
    return SynthesisResult(
        midi_path=midi_path,
        mixed_wav_path=final_wav_path,
        piano_notes_count=len(piano_track.notes),
        bass_notes_count=len(bass_track.notes),
        synthesis_mode=synthesis_mode,
        soundfont_used=soundfont_used,
        mix_peak=mix_peak,
    )
