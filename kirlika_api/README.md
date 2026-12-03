# Kirlika V3.2 — FastAPI Backend

Production-structured FastAPI backend refactored from **Kirlika V3.2** (notebook Cells 52–90).  
All original notebook files and workspace artifacts remain untouched.

## Implemented V3.2 Pipeline

1. **Audio I/O (`app/core/audio_io.py`)**: Validates `.wav`, `.mp3`, and `.ogg` uploads, loads mono audio at `22050` Hz, enforces `>= 5.0` s duration and non-silence, and optionally applies `noisereduce`.
2. **Three-Tracker Pitch Extraction (`app/core/pitch_extraction.py`)**: Runs **CREPE** (`torchcrepe`, `full`), **RMVPE** (`rmvpe-infer`), and **FCPE** (`torchfcpe`) and fuses them via median consensus (`voiced_count >= 2`) with cent-spread agreement confidence. Missing trackers fail explicitly rather than falling back to mocks.
3. **Harmony Engine (`app/core/harmony_engine.py`)**: Estimates global major/minor key (Krumhansl profiles), tracks beats into bar-aligned windows, selects diatonic triads via theory-guided Viterbi dynamic programming, and merges adjacent identical chords.
4. **MIDI & Audio Synthesis (`app/core/midi_synthesizer.py`)**: Generates voice-led piano triads and root/fifth bass in MIDI, renders via FluidSynth (if a SoundFont `.sf2` and FluidSynth library are configured) or `PrettyMIDI.synthesize()`, and mixes voice (`0.92`) + accompaniment (`0.22`) into WAV.
5. **Reporting (`app/core/reporting.py`)**: Exports `kirlika_v3_chord_progression.csv` and `Kirlika_V3_Experiment_Summary.json`.

> **Note:** Custom Saraga swara classifiers (`kirlika_v3_*_swara.joblib` / `.pt`) are **not** required by the V3.2 accompaniment pipeline. An optional `KIRLIKA_MODEL_COMPARISON_CSV` path can be provided if you want historical benchmark rows included in `summary.json`.

## Windows Setup

From `d:\study material\software\kirlika\kirlika_api`:

```powershell
# 1. Create and activate a virtual environment (Python 3.10 or 3.11 recommended for PyTorch/pitch trackers)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Optional: SoundFont Configuration on Windows

By default, if no General MIDI `.sf2` SoundFont and FluidSynth runtime are found, synthesis automatically uses `PrettyMIDI.synthesize()` (matching Cell 86 of the notebook).

To use FluidSynth on Windows:
1. Install FluidSynth (and `pip install pyfluidsynth`).
2. Place a General MIDI SoundFont (e.g., `FluidR3_GM.sf2`) locally, e.g. `kirlika_api\soundfonts\FluidR3_GM.sf2`.
3. Set the environment variable before launching:
   ```powershell
   $env:KIRLIKA_SOUNDFONT_PATH = "D:\study material\software\kirlika\kirlika_api\soundfonts\FluidR3_GM.sf2"
   ```

### Optional Environment Variables

| Variable | Default | Description |
|---|---|---|
| `KIRLIKA_OUTPUT_DIR` | `./data/jobs` | Directory where per-job WAV/MIDI/CSV/JSON artifacts are written |
| `KIRLIKA_DEVICE` | `auto` | `auto`, `cpu`, or `cuda` for pitch trackers |
| `KIRLIKA_PRELOAD_TRACKERS` | `true` | Load RMVPE and FCPE (and validate CREPE) on app startup |
| `KIRLIKA_SOUNDFONT_PATH` | `None` | Path to a `.sf2` SoundFont file for FluidSynth |
| `KIRLIKA_MODEL_COMPARISON_CSV` | `None` | Optional path to `kirlika_v3_four_model_comparison.csv` |
| `KIRLIKA_MAX_WORKERS` | `1` | Worker threads for processing uploaded audio jobs |

## Run the Server

```powershell
# From d:\study material\software\kirlika\kirlika_api
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Interactive API docs will be available at `http://127.0.0.1:8000/docs`.

## API Endpoints

- `GET /health` — Service readiness, device, CREPE/RMVPE/FCPE availability, and SoundFont status.
- `POST /v1/accompaniment` — Multipart form upload (`file`: `.wav`/`.mp3`/`.ogg`) + optional options (`manual_key`, `manual_bpm`, `beats_per_bar`, `bars_per_chord`, `use_noise_reduction`, `noise_reduction_strength`, `voice_gain`, `accompaniment_gain`, `wait`). Returns `job_id` and status/artifact URLs (or waits for completion when `wait=true`).
- `GET /v1/jobs/{job_id}` — Returns real-time processing stage (`queued`, `preprocessing`, `extracting_pitch`, `analyzing_harmony`, `synthesizing_audio`, `completed`, `failed`), chord progression, summary, and artifact download URLs.
- `GET /v1/artifacts/{job_id}/{file}` — Downloads generated `Kirlika_V3_Vocal_With_Accompaniment.wav`, `Kirlika_V3_Accompaniment.mid`, `kirlika_v3_chord_progression.csv`, or `Kirlika_V3_Experiment_Summary.json`.

## Run Tests

```powershell
# From d:\study material\software\kirlika\kirlika_api
pytest -v
```
