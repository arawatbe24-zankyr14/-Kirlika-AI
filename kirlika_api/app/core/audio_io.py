"""Audio loading, validation, and optional noise reduction (Notebook Section 12)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

SR = 22050
HOP_LENGTH = 512
MIN_AUDIO_DURATION_S = 5.0
SILENCE_PEAK_THRESHOLD = 1e-5
ALLOWED_EXTENSIONS = {".wav", ".mp3", ".ogg"}


class AudioValidationError(ValueError):
    """Raised when an uploaded audio file fails format, duration, or signal checks."""


@dataclass
class AudioPreprocessResult:
    filename: str
    voice_original: np.ndarray
    voice_audio: np.ndarray
    sr: int
    duration_s: float
    original_peak: float
    original_rms: float
    processed_peak: float
    processed_rms: float
    noise_reduction_applied: bool
    original_wav_path: Optional[Path] = None
    processed_wav_path: Optional[Path] = None


def validate_audio_extension(filename: str) -> str:
    """Validate that the uploaded filename has a supported audio extension."""
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        allowed = ", ".join(sorted(ALLOWED_EXTENSIONS))
        raise AudioValidationError(
            f"Unsupported audio format '{ext or '[none]'}'. Supported formats: {allowed}."
        )
    return ext


def _write_pcm16_wav(path: Path, sr: int, samples: np.ndarray) -> None:
    """Write mono float samples in [-1, 1] as 16-bit PCM WAV."""
    from scipy.io.wavfile import write

    pcm16 = (np.clip(samples, -1.0, 1.0) * 32767).astype(np.int16)
    write(str(path), sr, pcm16)


def load_and_preprocess_audio(
    audio_path: Path,
    original_filename: Optional[str] = None,
    output_dir: Optional[Path] = None,
    sr: int = SR,
    use_noise_reduction: bool = False,
    noise_reduction_strength: float = 0.65,
) -> AudioPreprocessResult:
    """Load vocal audio, validate constraints, and optionally apply spectral noise reduction."""
    import librosa

    filename = original_filename or audio_path.name
    validate_audio_extension(filename)

    if not audio_path.is_file():
        raise AudioValidationError(f"Audio file not found: {audio_path}")

    try:
        voice_original, voice_sr = librosa.load(str(audio_path), sr=sr, mono=True)
    except Exception as exc:
        raise AudioValidationError(f"Failed to decode audio '{filename}': {exc}") from exc

    voice_original = np.asarray(voice_original, dtype=np.float32)
    if len(voice_original) == 0:
        raise AudioValidationError("Audio is empty.")

    voice_duration = float(len(voice_original) / voice_sr)
    if voice_duration < MIN_AUDIO_DURATION_S:
        raise AudioValidationError(
            f"Recording must be at least {MIN_AUDIO_DURATION_S:.0f} seconds long "
            f"(received {voice_duration:.2f} s)."
        )

    if not np.all(np.isfinite(voice_original)):
        raise AudioValidationError("Invalid numerical values detected in audio.")

    original_peak = float(np.max(np.abs(voice_original)))
    original_rms = float(np.sqrt(np.mean(voice_original ** 2)))
    if original_peak < SILENCE_PEAK_THRESHOLD:
        raise AudioValidationError("The uploaded recording appears to be silent.")

    if use_noise_reduction:
        try:
            import noisereduce as nr
        except ImportError as exc:
            raise RuntimeError(
                "Noise reduction requested, but 'noisereduce' is not installed."
            ) from exc

        voice_processed = nr.reduce_noise(
            y=voice_original,
            sr=voice_sr,
            stationary=False,
            prop_decrease=float(noise_reduction_strength),
        )
        voice_processed = np.asarray(voice_processed, dtype=np.float32)
    else:
        voice_processed = voice_original.copy()

    voice_audio = voice_processed.copy()
    processed_peak = float(np.max(np.abs(voice_audio)))
    processed_rms = float(np.sqrt(np.mean(voice_audio ** 2)))

    if not np.all(np.isfinite(voice_audio)) or processed_peak < SILENCE_PEAK_THRESHOLD:
        raise AudioValidationError("Processed audio is nearly silent or invalid.")

    original_wav_path: Optional[Path] = None
    processed_wav_path: Optional[Path] = None
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        original_wav_path = output_dir / "kirlika_original_vocal.wav"
        processed_wav_path = output_dir / "kirlika_processed_vocal.wav"
        _write_pcm16_wav(original_wav_path, voice_sr, voice_original)
        _write_pcm16_wav(processed_wav_path, voice_sr, voice_audio)

    return AudioPreprocessResult(
        filename=filename,
        voice_original=voice_original,
        voice_audio=voice_audio,
        sr=int(voice_sr),
        duration_s=voice_duration,
        original_peak=original_peak,
        original_rms=original_rms,
        processed_peak=processed_peak,
        processed_rms=processed_rms,
        noise_reduction_applied=bool(use_noise_reduction),
        original_wav_path=original_wav_path,
        processed_wav_path=processed_wav_path,
    )
