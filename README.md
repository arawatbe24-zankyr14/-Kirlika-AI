# Kirlika — Simple Backend Prototype

This package ignores the website/frontend for now and concentrates on audio processing.

## What it does

1. Loads a singing/humming audio file.
2. Rejects files shorter than 10 seconds.
3. Uses `librosa.pyin` to estimate the vocal melody.
4. Predicts one major/minor chord per time segment using a trained Random Forest.
5. Creates a MIDI accompaniment containing a synth pad, bass and basic electronic drums.
6. Renders that MIDI using simple Python oscillators (no external SoundFont required).
7. Mixes the accompaniment with the original voice.

## Important limitation — read this

The starter model is trained on **synthetically generated melody examples**, not real recordings or a professionally annotated chord dataset. It is a runnable ML prototype for demonstrating the full pipeline. It may predict musically incorrect chords, especially for unusual melodies, non-Western music, ornamented singing, or recordings with background instruments.

A melody by itself does not uniquely identify the intended harmony. For a stronger model, the next step is to train on real, licensed audio/melody/chord examples with aligned chord labels and evaluate on recordings the model has never seen.

The rendered instruments are deliberately simple electronic timbres. The MIDI file can also be opened in a DAW and assigned better virtual instruments.

## Run locally

Use Python 3.10 or 3.11.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
python train_model.py
python kirlika_backend.py --input your_voice.wav
```

The input must contain at least 10 seconds of audible singing or humming.
MP3 and WAV can usually be read by librosa; WAV is recommended for testing.

## Run in Google Colab

Cell 1:
```python
!pip -q install numpy librosa scikit-learn joblib pretty_midi soundfile
```

Upload these two Python files (`train_model.py` and `kirlika_backend.py`) to the Colab session, or upload the ZIP and extract it.

Cell 2 — train the starter model:
```python
!python train_model.py
```

Cell 3 — upload your voice recording:
```python
from google.colab import files
uploaded = files.upload()
audio_file = next(iter(uploaded))
```

Cell 4 — process it:
```python
from kirlika_backend import process_audio

result = process_audio(audio_file)
result
```

Cell 5 — download the final WAV:
```python
files.download(result["mixed_audio"])
```

You can also download the MIDI or chord report:
```python
files.download(result["midi"])
files.download(result["chord_report"])
```

## Parameters

```python
result = process_audio(
    "your_voice.wav",
    model_path="chord_model.joblib",
    output_dir="kirlika_output",
    segment_seconds=2.5,
    bpm=100
)
```

- `segment_seconds`: how often a new chord is estimated. Try 2.0–3.5 seconds.
- `bpm`: accompaniment tempo. It is set to 100 by default; the first version does not reliably infer tempo from voice-only audio.

## Files produced

- `*_with_accompaniment.wav` — original voice plus generated instrumental backing.
- `*_accompaniment.wav` — instrumental backing only.
- `*_accompaniment.mid` — MIDI notes for pad, bass and drums.
- `*_chords.txt` — predicted chord timeline.

## Suggested development order

1. Test with a clean 10–20 second humming or singing WAV.
2. Listen to the accompaniment stem and the mixed output separately.
3. Check whether the predicted chord report is musically plausible.
4. Only then replace the synthetic training examples with a real chord-labelled dataset.
