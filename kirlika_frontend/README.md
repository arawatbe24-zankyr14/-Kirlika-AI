# Kirlika V3.2 — Studio Web Frontend

React + Vite + Tailwind CSS dark studio interface for the **Kirlika V3.2** AI Music Accompaniment FastAPI backend (`../kirlika_api`).

## Features

- **Dark Music-Studio UI:** Deep navy/black palette with violet accents and glassmorphic panels.
- **Independent Upload & Vocal Preview:** Drag-and-drop or browse `.wav`, `.mp3`, and `.ogg` files, inspect file metadata/duration, and preview audio locally even when the backend is offline.
- **Live FastAPI Integration:** Connects to `GET /health`, `POST /v1/accompaniment`, `GET /v1/jobs/{job_id}`, and `GET /v1/artifacts/{job_id}/{file}` via Vite's dev proxy (`/health` and `/v1` → `http://127.0.0.1:8000`).
- **Results & Players:** Displays estimated BPM, musical key, chord progression timeline, Original Vocal player, Web Audio MIDI Accompaniment player (playing the actual generated `Kirlika_V3_Accompaniment.mid`), Final Mixed WAV player, and WAV/MIDI/CSV/JSON download buttons.
- **Previous Experiment Results & About Kirlika:** Showcases the archived `Kirlika_V3_Vocal_With_Accompaniment.wav`, `Kirlika_V3_Accompaniment.mid`, and `Kirlika_V3_Experiment_Summary.json` from `public/previous_experiment/` alongside a clear methodology overview.

## Windows Setup & Run Commands

1. **Ensure Node.js (LTS 18+ or 20+) is installed:**
   ```powershell
   node -v
   npm -v
   ```
   *(If not installed, install Node.js LTS from https://nodejs.org or `winget install OpenJS.NodeJS.LTS`, then reopen PowerShell.)*

2. **Install frontend dependencies:**
   ```powershell
   cd "d:\study material\software\kirlika\kirlika_frontend"
   npm install
   ```

3. **Start the backend API (Terminal 1):**
   ```powershell
   cd "d:\study material\software\kirlika\kirlika_api"
   .\.venv\Scripts\Activate.ps1
   uvicorn app.main:app --host 127.0.0.1 --port 8000
   ```

4. **Start the frontend dev server (Terminal 2):**
   ```powershell
   cd "d:\study material\software\kirlika\kirlika_frontend"
   npm run dev
   ```

5. Open `http://127.0.0.1:5173` in your browser.

## Production Build Check

```powershell
cd "d:\study material\software\kirlika\kirlika_frontend"
npm run build
```
