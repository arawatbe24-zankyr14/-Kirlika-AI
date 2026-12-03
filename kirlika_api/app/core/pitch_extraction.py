"""Three-tracker neural F0 extraction (CREPE + RMVPE + FCPE) and consensus fusion (Cells 54-74)."""
from __future__ import annotations

from dataclasses import dataclass
import threading
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

CREPE_SR = 16000
CREPE_HOP = 160  # 10 ms at 16 kHz
CREPE_FMIN = 65.0
CREPE_FMAX = 1000.0
CREPE_CONFIDENCE = 0.30
CREPE_MODEL_CAPACITY = "full"
CREPE_BATCH_SIZE = 256

RMVPE_STEP_S = 0.01  # 10 ms
FCPE_DECODER_MODE = "local_argmax"
FCPE_THRESHOLD = 0.006

MIN_MELODY_FRAMES = 8


class PitchTrackerUnavailableError(RuntimeError):
    """Raised when any required pitch tracker (CREPE, RMVPE, FCPE) is unavailable."""


@dataclass
class TrackerLoadState:
    name: str
    available: bool
    loaded: bool
    error: Optional[str] = None


@dataclass
class PitchConsensusResult:
    crepe_df: pd.DataFrame
    rmvpe_df: pd.DataFrame
    fcpe_df: pd.DataFrame
    consensus_df: pd.DataFrame
    clean_melody: pd.DataFrame
    confident_frames: int
    mean_agreement_score: float


def compute_consensus_melody(
    crepe_df: pd.DataFrame,
    rmvpe_df: pd.DataFrame,
    fcpe_df: pd.DataFrame,
) -> PitchConsensusResult:
    """Fuse CREPE, RMVPE, and FCPE F0 tracks via median consensus (Cells 72 & 74)."""
    lengths = [len(crepe_df), len(rmvpe_df), len(fcpe_df)]
    min_len = min(lengths)
    max_len = max(lengths)
    if min_len == 0:
        raise ValueError("One or more pitch trackers produced zero frames.")
    if max_len - min_len > 1:
        raise ValueError(
            f"Pitch tracker frame count mismatch (CREPE={lengths[0]}, "
            f"RMVPE={lengths[1]}, FCPE={lengths[2]})."
        )

    c_df = crepe_df.iloc[:min_len].reset_index(drop=True)
    r_df = rmvpe_df.iloc[:min_len].reset_index(drop=True)
    f_df = fcpe_df.iloc[:min_len].reset_index(drop=True)

    c_times = c_df["time_s"].to_numpy(dtype=float)
    if not (
        np.allclose(c_times, r_df["time_s"].to_numpy(dtype=float), atol=0.015)
        and np.allclose(c_times, f_df["time_s"].to_numpy(dtype=float), atol=0.015)
    ):
        raise ValueError("Pitch tracker timestamp alignment mismatch.")

    pitch_matrix = np.column_stack(
        [
            c_df["f0_hz"].to_numpy(dtype=float),
            r_df["f0_hz"].to_numpy(dtype=float),
            f_df["f0_hz"].to_numpy(dtype=float),
        ]
    )
    pitch_matrix[~np.isfinite(pitch_matrix) | (pitch_matrix <= 0)] = np.nan

    voiced_count = np.sum(np.isfinite(pitch_matrix), axis=1)
    consensus_f0 = np.full(len(pitch_matrix), np.nan, dtype=float)

    valid = voiced_count >= 2
    if np.any(valid):
        consensus_f0[valid] = np.nanmedian(pitch_matrix[valid], axis=1)

    spread_cents = np.full(len(consensus_f0), np.nan, dtype=float)
    for idx in np.where(valid)[0]:
        values = pitch_matrix[idx]
        values = values[np.isfinite(values)]
        spread_cents[idx] = 1200.0 * np.log2(values.max() / values.min())

    consensus_df = pd.DataFrame(
        {
            "time_s": c_df["time_s"],
            "f0_hz": consensus_f0,
            "tracker_count": voiced_count,
            "spread_cents": spread_cents,
            "high_disagreement": spread_cents > 50.0,
        }
    )

    clean_melody = consensus_df.dropna(subset=["f0_hz"]).copy()
    if len(clean_melody) < MIN_MELODY_FRAMES:
        raise ValueError(
            f"Not enough consensus melody frames ({len(clean_melody)} found, "
            f"need at least {MIN_MELODY_FRAMES})."
        )

    clean_melody["midi_float"] = 69.0 + 12.0 * np.log2(clean_melody["f0_hz"] / 440.0)
    clean_melody["pitch_class"] = np.rint(clean_melody["midi_float"]).astype(int) % 12
    clean_melody["confidence"] = (clean_melody["tracker_count"] / 3.0) * np.exp(
        -clean_melody["spread_cents"] / 100.0
    )

    return PitchConsensusResult(
        crepe_df=c_df,
        rmvpe_df=r_df,
        fcpe_df=f_df,
        consensus_df=consensus_df,
        clean_melody=clean_melody,
        confident_frames=int(len(clean_melody)),
        mean_agreement_score=float(clean_melody["confidence"].mean()),
    )


class PitchTrackerManager:
    """Manages startup loading and thread-safe execution of CREPE, RMVPE, and FCPE."""

    def __init__(self, device: str = "auto") -> None:
        self.requested_device = device
        self.device = self._resolve_device(device)
        self._lock = threading.Lock()

        self._torch: Any = None
        self._torchcrepe: Any = None
        self._rmvpe_session: Any = None
        self._fcpe_model: Any = None

        self._states: Dict[str, TrackerLoadState] = {
            "CREPE": TrackerLoadState("CREPE", available=False, loaded=False),
            "RMVPE": TrackerLoadState("RMVPE", available=False, loaded=False),
            "FCPE": TrackerLoadState("FCPE", available=False, loaded=False),
        }

    @staticmethod
    def _resolve_device(requested: str) -> str:
        req = (requested or "auto").lower()
        if req in ("cpu", "cuda"):
            return req
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"

    def startup(self) -> None:
        """Import and preload CREPE, RMVPE, and FCPE without silent fallback."""
        self.device = self._resolve_device(self.requested_device)

        try:
            import torch

            self._torch = torch
        except Exception as exc:
            msg = f"PyTorch unavailable: {exc}"
            for name in self._states:
                self._states[name] = TrackerLoadState(name, False, False, msg)
            return

        # 1. CREPE (torchcrepe)
        try:
            import torchcrepe

            self._torchcrepe = torchcrepe
            if hasattr(torchcrepe, "load") and hasattr(torchcrepe.load, "model"):
                torchcrepe.load.model(self.device, CREPE_MODEL_CAPACITY)
            self._states["CREPE"] = TrackerLoadState("CREPE", available=True, loaded=True)
        except Exception as exc:
            self._states["CREPE"] = TrackerLoadState(
                "CREPE",
                available=False,
                loaded=False,
                error=f"CREPE initialization failed: {exc}",
            )

        # 2. RMVPE (rmvpe-infer)
        try:
            from rmvpe_infer import RMVPESession

            session = RMVPESession(device=self.device)
            session.__enter__()
            self._rmvpe_session = session
            self._states["RMVPE"] = TrackerLoadState("RMVPE", available=True, loaded=True)
        except Exception as exc:
            self._states["RMVPE"] = TrackerLoadState(
                "RMVPE",
                available=False,
                loaded=False,
                error=f"RMVPE initialization failed: {exc}",
            )

        # 3. FCPE (torchfcpe)
        try:
            from torchfcpe import spawn_bundled_infer_model

            fcpe_model = spawn_bundled_infer_model(device=self.device)
            fcpe_model.eval()
            self._fcpe_model = fcpe_model
            self._states["FCPE"] = TrackerLoadState("FCPE", available=True, loaded=True)
        except Exception as exc:
            self._states["FCPE"] = TrackerLoadState(
                "FCPE",
                available=False,
                loaded=False,
                error=f"FCPE initialization failed: {exc}",
            )

    def shutdown(self) -> None:
        """Release any open tracker sessions."""
        if self._rmvpe_session is not None:
            try:
                self._rmvpe_session.__exit__(None, None, None)
            except Exception:
                pass
            self._rmvpe_session = None
        self._fcpe_model = None

    def get_statuses(self) -> List[TrackerLoadState]:
        return [self._states[name] for name in ("CREPE", "RMVPE", "FCPE")]

    def is_ready(self) -> bool:
        return all(state.available and state.loaded for state in self._states.values())

    def require_ready(self) -> None:
        """Raise PitchTrackerUnavailableError if any required tracker failed to load."""
        failures = [
            f"{state.name}: {state.error or 'not initialized'}"
            for state in self.get_statuses()
            if not (state.available and state.loaded)
        ]
        if failures:
            raise PitchTrackerUnavailableError(
                "Required V3.2 pitch trackers are unavailable (" + "; ".join(failures) + ")."
            )

    def _run_crepe(self, voice_audio: np.ndarray, voice_sr: int) -> pd.DataFrame:
        import librosa

        audio_16k = librosa.resample(
            voice_audio.astype(np.float32),
            orig_sr=voice_sr,
            target_sr=CREPE_SR,
        )
        audio_tensor = self._torch.from_numpy(audio_16k).unsqueeze(0)

        pitch_raw, confidence_raw = self._torchcrepe.predict(
            audio_tensor,
            CREPE_SR,
            CREPE_HOP,
            CREPE_FMIN,
            CREPE_FMAX,
            model=CREPE_MODEL_CAPACITY,
            batch_size=CREPE_BATCH_SIZE,
            device=self.device,
            return_periodicity=True,
        )

        pitch_np = pitch_raw.squeeze().detach().cpu().numpy()
        confidence_np = confidence_raw.squeeze().detach().cpu().numpy()
        crepe_times = np.arange(len(pitch_np)) * CREPE_HOP / CREPE_SR

        crepe_df = pd.DataFrame(
            {
                "time_s": crepe_times,
                "f0_hz": pitch_np,
                "confidence": confidence_np,
            }
        )
        crepe_df["reliable"] = (
            np.isfinite(crepe_df["f0_hz"])
            & (crepe_df["f0_hz"] > 0)
            & (crepe_df["confidence"] >= CREPE_CONFIDENCE)
        )
        return crepe_df

    def _run_rmvpe(self, voice_audio: np.ndarray, voice_sr: int) -> pd.DataFrame:
        rmvpe_audio = np.asarray(voice_audio, dtype=np.float32)
        rmvpe_f0 = self._rmvpe_session.infer(rmvpe_audio, sample_rate=voice_sr)
        rmvpe_f0 = np.asarray(rmvpe_f0).reshape(-1)
        rmvpe_times = np.arange(len(rmvpe_f0)) * RMVPE_STEP_S

        return pd.DataFrame(
            {
                "time_s": rmvpe_times,
                "f0_hz": rmvpe_f0,
                "reliable": np.isfinite(rmvpe_f0) & (rmvpe_f0 > 0),
            }
        )

    def _run_fcpe(self, voice_audio: np.ndarray, voice_sr: int) -> pd.DataFrame:
        fcpe_audio = np.asarray(voice_audio, dtype=np.float32)
        fcpe_wav = self._torch.from_numpy(fcpe_audio).reshape(1, -1, 1)

        with self._torch.inference_mode():
            fcpe_output = self._fcpe_model.infer(
                fcpe_wav,
                sr=voice_sr,
                decoder_mode=FCPE_DECODER_MODE,
                threshold=FCPE_THRESHOLD,
            )

        fcpe_f0 = fcpe_output.detach().cpu().numpy().reshape(-1)
        fcpe_hop = self._fcpe_model.get_hop_size()
        fcpe_model_sr = self._fcpe_model.get_model_sr()
        fcpe_times = np.arange(len(fcpe_f0)) * fcpe_hop / fcpe_model_sr

        return pd.DataFrame(
            {
                "time_s": fcpe_times,
                "f0_hz": fcpe_f0,
                "reliable": np.isfinite(fcpe_f0) & (fcpe_f0 > 0),
            }
        )

    def extract_consensus_melody(
        self,
        voice_audio: np.ndarray,
        voice_sr: int,
    ) -> PitchConsensusResult:
        """Run CREPE, RMVPE, and FCPE and return fused consensus melody."""
        self.require_ready()
        with self._lock:
            crepe_df = self._run_crepe(voice_audio, voice_sr)
            rmvpe_df = self._run_rmvpe(voice_audio, voice_sr)
            fcpe_df = self._run_fcpe(voice_audio, voice_sr)
        return compute_consensus_melody(crepe_df, rmvpe_df, fcpe_df)
