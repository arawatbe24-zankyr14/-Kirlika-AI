"""End-to-end Kirlika V3.2 vocal-to-accompaniment pipeline orchestrator."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from app.core.audio_io import HOP_LENGTH, SR, load_and_preprocess_audio
from app.core.harmony_engine import analyze_harmony, parse_manual_key
from app.core.midi_synthesizer import (
    DEFAULT_ACCOMPANIMENT_GAIN,
    DEFAULT_VOICE_GAIN,
    synthesize_accompaniment,
)
from app.core.pitch_extraction import PitchTrackerManager
from app.core.reporting import (
    build_experiment_summary,
    load_optional_model_comparison,
    save_reports,
)
from app.schemas import JobStatus

ProgressCallback = Callable[[JobStatus, str, int], None]


@dataclass
class AccompanimentOptions:
    manual_key: Optional[str] = None
    manual_bpm: Optional[float] = None
    beats_per_bar: int = 4
    bars_per_chord: int = 1
    use_noise_reduction: bool = False
    noise_reduction_strength: float = 0.65
    voice_gain: float = DEFAULT_VOICE_GAIN
    accompaniment_gain: float = DEFAULT_ACCOMPANIMENT_GAIN
    soundfont_path: Optional[Path] = None
    model_comparison_csv: Optional[Path] = None


@dataclass
class PipelineResult:
    mixed_wav_path: Path
    midi_path: Path
    chords_csv_path: Path
    summary_json_path: Path
    original_wav_path: Optional[Path]
    processed_wav_path: Optional[Path]
    summary: Dict[str, Any]
    chord_sections: List[Dict[str, Any]]


def run_accompaniment_pipeline(
    input_audio_path: Path,
    output_dir: Path,
    tracker_manager: PitchTrackerManager,
    options: AccompanimentOptions,
    original_filename: Optional[str] = None,
    progress_callback: Optional[ProgressCallback] = None,
) -> PipelineResult:
    """Execute the full V3.2 accompaniment pipeline on an uploaded vocal recording."""

    def notify(status: JobStatus, message: str, progress: int) -> None:
        if progress_callback is not None:
            progress_callback(status, message, progress)

    # Validate options & trackers before heavy work
    parse_manual_key(options.manual_key)
    tracker_manager.require_ready()

    notify(JobStatus.PREPROCESSING, "Loading and validating vocal recording...", 10)
    audio_result = load_and_preprocess_audio(
        audio_path=input_audio_path,
        original_filename=original_filename,
        output_dir=output_dir,
        sr=SR,
        use_noise_reduction=options.use_noise_reduction,
        noise_reduction_strength=options.noise_reduction_strength,
    )

    notify(
        JobStatus.EXTRACTING_PITCH,
        "Running CREPE, RMVPE, and FCPE pitch extraction and consensus fusion...",
        30,
    )
    pitch_result = tracker_manager.extract_consensus_melody(
        voice_audio=audio_result.voice_audio,
        voice_sr=audio_result.sr,
    )

    notify(
        JobStatus.ANALYZING_HARMONY,
        "Estimating tonal center, beat grid, and Viterbi chord progression...",
        65,
    )
    harmony_result = analyze_harmony(
        clean_melody=pitch_result.clean_melody,
        voice_audio=audio_result.voice_audio,
        voice_sr=audio_result.sr,
        voice_duration=audio_result.duration_s,
        hop_length=HOP_LENGTH,
        beats_per_bar=options.beats_per_bar,
        bars_per_chord=options.bars_per_chord,
        manual_key=options.manual_key,
        manual_bpm=options.manual_bpm,
    )

    notify(
        JobStatus.SYNTHESIZING_AUDIO,
        "Arranging MIDI accompaniment, rendering audio, and writing reports...",
        85,
    )
    synthesis_result = synthesize_accompaniment(
        progression=harmony_result.merged_progression_df,
        bpm=harmony_result.bpm,
        voice_audio=audio_result.voice_audio,
        voice_sr=audio_result.sr,
        output_dir=output_dir,
        soundfont_path=options.soundfont_path,
        voice_gain=options.voice_gain,
        accompaniment_gain=options.accompaniment_gain,
    )

    model_comparison = load_optional_model_comparison(options.model_comparison_csv)
    summary = build_experiment_summary(
        input_audio=audio_result.filename,
        audio_duration_s=audio_result.duration_s,
        estimated_bpm=harmony_result.bpm,
        key_info=harmony_result.key_info,
        confident_melody_frames=pitch_result.confident_frames,
        progression_df=harmony_result.progression_df,
        merged_progression_df=harmony_result.merged_progression_df,
        synthesis_mode=synthesis_result.synthesis_mode,
        model_comparison=model_comparison,
    )
    chords_csv_path, summary_json_path = save_reports(
        output_dir=output_dir,
        progression_df=harmony_result.progression_df,
        summary=summary,
    )

    chord_sections = (
        harmony_result.merged_progression_df.to_dict(orient="records")
        if not harmony_result.merged_progression_df.empty
        else []
    )

    return PipelineResult(
        mixed_wav_path=synthesis_result.mixed_wav_path,
        midi_path=synthesis_result.midi_path,
        chords_csv_path=chords_csv_path,
        summary_json_path=summary_json_path,
        original_wav_path=audio_result.original_wav_path,
        processed_wav_path=audio_result.processed_wav_path,
        summary=summary,
        chord_sections=chord_sections,
    )
