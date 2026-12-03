import {
  AlertCircle,
  CheckCircle2,
  ChevronDown,
  FileAudio,
  Music2,
  Sliders,
  Sparkles,
  UploadCloud,
  X,
} from "lucide-react";
import { useRef, useState } from "react";
import type { AccompanimentFormOptions, HealthResponse } from "../types/kirlika";

const ALLOWED_EXTENSIONS = [".wav", ".mp3", ".ogg"];

interface UploadStudioProps {
  selectedFile: File | null;
  previewUrl: string | null;
  fileDurationS: number | null;
  fileError: string | null;
  options: AccompanimentFormOptions;
  isProcessing: boolean;
  health: HealthResponse | null;
  healthError: string | null;
  onSelectFile: (file: File | null) => void;
  onDurationLoaded: (durationS: number) => void;
  onChangeOptions: (next: AccompanimentFormOptions) => void;
  onGenerate: () => void;
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export function formatSeconds(seconds: number | null): string {
  if (seconds === null || !Number.isFinite(seconds)) return "--:--";
  const mins = Math.floor(seconds / 60);
  const secs = Math.floor(seconds % 60);
  return `${mins}:${secs.toString().padStart(2, "0")}`;
}

export function UploadStudio({
  selectedFile,
  previewUrl,
  fileDurationS,
  fileError,
  options,
  isProcessing,
  health,
  healthError,
  onSelectFile,
  onDurationLoaded,
  onChangeOptions,
  onGenerate,
}: UploadStudioProps) {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [showAdvanced, setShowAdvanced] = useState(false);

  const handleFiles = (files: FileList | null) => {
    if (!files || files.length === 0) return;
    onSelectFile(files[0]);
  };

  const backendUnavailable = Boolean(healthError) || !health;
  const trackersIncomplete = Boolean(health && !health.trackers_ready);
  const canGenerate =
    Boolean(selectedFile) &&
    !fileError &&
    !isProcessing &&
    !backendUnavailable &&
    !trackersIncomplete;

  return (
    <section id="studio" className="studio-glass scroll-mt-24 rounded-3xl p-6 sm:p-8">
      <div className="mb-6 flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-xl font-bold text-white sm:text-2xl">Vocal Input Studio</h2>
          <p className="mt-1 text-sm text-slate-400">
            Drop a solo singing or humming recording (WAV, MP3, or OGG, at least 5 seconds).
          </p>
        </div>
        <div className="flex items-center gap-2 rounded-full border border-violet-400/25 bg-violet-500/10 px-3 py-1 text-xs text-violet-200">
          <Music2 className="h-3.5 w-3.5 text-violet-300" />
          <span>CREPE + RMVPE + FCPE</span>
        </div>
      </div>

      {/* Backend availability notice */}
      {(backendUnavailable || trackersIncomplete) && (
        <div className="mb-6 rounded-2xl border border-amber-500/30 bg-amber-500/10 p-4 text-sm text-amber-100">
          <div className="flex items-start gap-3">
            <AlertCircle className="mt-0.5 h-5 w-5 shrink-0 text-amber-300" />
            <div className="space-y-2">
              <p className="font-semibold text-amber-200">
                {backendUnavailable
                  ? "FastAPI Backend Unavailable"
                  : "Backend Connected — Pitch Trackers Not Ready"}
              </p>
              <p className="text-xs leading-relaxed text-amber-100/90">
                {backendUnavailable
                  ? healthError ||
                    "Could not reach the Kirlika FastAPI backend on port 8000. You can still upload and preview your vocal recording locally."
                  : "The FastAPI server is running, but one or more required V3.2 pitch trackers (CREPE, RMVPE, FCPE) failed to initialize."}
              </p>
              {health?.trackers && (
                <div className="grid gap-2 pt-1 sm:grid-cols-3">
                  {health.trackers.map((t) => (
                    <div
                      key={t.name}
                      className="rounded-xl border border-white/10 bg-black/25 px-3 py-2 text-xs"
                    >
                      <div className="flex items-center justify-between font-semibold">
                        <span>{t.name}</span>
                        <span className={t.loaded ? "text-emerald-300" : "text-rose-300"}>
                          {t.loaded ? "Ready" : "Missing"}
                        </span>
                      </div>
                      {t.error && (
                        <p className="mt-1 truncate text-[11px] text-slate-400" title={t.error}>
                          {t.error}
                        </p>
                      )}
                    </div>
                  ))}
                </div>
              )}
            </div>
          </div>
        </div>
      )}

      {/* Drag & Drop Zone */}
      <div
        role="button"
        tabIndex={0}
        onClick={() => inputRef.current?.click()}
        onKeyDown={(e) => {
          if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            inputRef.current?.click();
          }
        }}
        onDragOver={(e) => {
          e.preventDefault();
          setIsDragging(true);
        }}
        onDragLeave={() => setIsDragging(false)}
        onDrop={(e) => {
          e.preventDefault();
          setIsDragging(false);
          handleFiles(e.dataTransfer.files);
        }}
        className={`group relative flex cursor-pointer flex-col items-center justify-center rounded-2xl border-2 border-dashed px-6 py-10 text-center transition-all duration-200 ${
          isDragging
            ? "border-violet-400 bg-violet-500/15 shadow-[0_0_30px_rgba(139,92,246,0.25)]"
            : "border-white/15 bg-white/[0.02] hover:border-violet-400/50 hover:bg-violet-500/[0.06]"
        }`}
      >
        <input
          ref={inputRef}
          type="file"
          accept=".wav,.mp3,.ogg,audio/wav,audio/mpeg,audio/ogg"
          className="hidden"
          onChange={(e) => {
            handleFiles(e.target.files);
            e.target.value = "";
          }}
        />
        <div className="mb-4 flex h-14 w-14 items-center justify-center rounded-2xl border border-violet-400/25 bg-gradient-to-br from-violet-500/20 to-indigo-500/20 text-violet-300 transition-transform duration-200 group-hover:scale-105">
          <UploadCloud className="h-7 w-7" />
        </div>
        <p className="text-base font-semibold text-white">
          Drag &amp; drop your vocal track here, or{" "}
          <span className="text-violet-300 underline decoration-violet-400/50 underline-offset-4">
            browse files
          </span>
        </p>
        <p className="mt-1.5 text-xs text-slate-400">
          Supported formats: {ALLOWED_EXTENSIONS.join(", ").toUpperCase()} · Minimum 5 seconds
        </p>
      </div>

      {/* File validation error */}
      {fileError && (
        <div className="mt-4 flex items-center gap-2.5 rounded-xl border border-rose-500/35 bg-rose-500/10 px-4 py-3 text-sm text-rose-200">
          <AlertCircle className="h-4 w-4 shrink-0 text-rose-300" />
          <span>{fileError}</span>
        </div>
      )}

      {/* Selected file metadata & independent local audio preview */}
      {selectedFile && !fileError && (
        <div className="studio-glass-subtle mt-5 rounded-2xl p-4 sm:p-5">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-3.5">
              <div className="flex h-11 w-11 items-center justify-center rounded-xl bg-violet-500/20 text-violet-300">
                <FileAudio className="h-5 w-5" />
              </div>
              <div>
                <div className="flex items-center gap-2">
                  <p className="font-semibold text-white">{selectedFile.name}</p>
                  <CheckCircle2 className="h-4 w-4 text-emerald-400" />
                </div>
                <p className="mt-0.5 font-mono text-xs text-slate-400">
                  {formatBytes(selectedFile.size)} · Duration: {formatSeconds(fileDurationS)}
                </p>
              </div>
            </div>

            <button
              type="button"
              onClick={() => onSelectFile(null)}
              disabled={isProcessing}
              className="inline-flex items-center gap-1.5 rounded-lg border border-white/10 bg-white/[0.04] px-3 py-1.5 text-xs font-medium text-slate-300 transition hover:border-rose-400/40 hover:text-rose-200 disabled:opacity-50"
            >
              <X className="h-3.5 w-3.5" />
              Remove
            </button>
          </div>

          {previewUrl && (
            <div className="mt-4">
              <p className="mb-1.5 text-xs font-medium uppercase tracking-wider text-slate-400">
                Vocal Input Preview
              </p>
              <audio
                controls
                src={previewUrl}
                onLoadedMetadata={(e) => {
                  const dur = e.currentTarget.duration;
                  if (Number.isFinite(dur)) onDurationLoaded(dur);
                }}
                className="w-full rounded-lg"
              />
            </div>
          )}
        </div>
      )}

      {/* Studio Parameters */}
      <div className="mt-5">
        <button
          type="button"
          onClick={() => setShowAdvanced((v) => !v)}
          className="inline-flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-300 transition hover:text-violet-300"
        >
          <Sliders className="h-3.5 w-3.5 text-violet-400" />
          <span>Studio Arrangement Parameters</span>
          <ChevronDown
            className={`h-3.5 w-3.5 transition-transform ${showAdvanced ? "rotate-180" : ""}`}
          />
        </button>

        {showAdvanced && (
          <div className="studio-glass-subtle mt-3 grid gap-4 rounded-2xl p-4 sm:grid-cols-2 lg:grid-cols-4">
            <label className="block text-xs">
              <span className="mb-1 block font-medium text-slate-300">
                Manual Key Override
              </span>
              <input
                type="text"
                placeholder="Auto (e.g. C# major)"
                value={options.manualKey}
                onChange={(e) =>
                  onChangeOptions({ ...options, manualKey: e.target.value })
                }
                className="w-full rounded-xl border border-white/10 bg-black/30 px-3 py-2 text-sm text-white placeholder-slate-500 focus:border-violet-400 focus:outline-none"
              />
            </label>

            <label className="block text-xs">
              <span className="mb-1 block font-medium text-slate-300">
                Manual BPM (35–240)
              </span>
              <input
                type="number"
                min={35}
                max={240}
                step={0.5}
                placeholder="Auto"
                value={options.manualBpm}
                onChange={(e) =>
                  onChangeOptions({ ...options, manualBpm: e.target.value })
                }
                className="w-full rounded-xl border border-white/10 bg-black/30 px-3 py-2 text-sm text-white placeholder-slate-500 focus:border-violet-400 focus:outline-none"
              />
            </label>

            <label className="block text-xs">
              <span className="mb-1 block font-medium text-slate-300">
                Beats / Bar · Bars / Chord
              </span>
              <div className="grid grid-cols-2 gap-2">
                <input
                  type="number"
                  min={1}
                  max={16}
                  value={options.beatsPerBar}
                  onChange={(e) =>
                    onChangeOptions({
                      ...options,
                      beatsPerBar: Math.max(1, Number(e.target.value) || 4),
                    })
                  }
                  className="w-full rounded-xl border border-white/10 bg-black/30 px-3 py-2 text-sm text-white focus:border-violet-400 focus:outline-none"
                />
                <input
                  type="number"
                  min={1}
                  max={8}
                  value={options.barsPerChord}
                  onChange={(e) =>
                    onChangeOptions({
                      ...options,
                      barsPerChord: Math.max(1, Number(e.target.value) || 1),
                    })
                  }
                  className="w-full rounded-xl border border-white/10 bg-black/30 px-3 py-2 text-sm text-white focus:border-violet-400 focus:outline-none"
                />
              </div>
            </label>

            <label className="block text-xs">
              <span className="mb-1 block font-medium text-slate-300">
                Mix Gain (Voice / Backing)
              </span>
              <div className="grid grid-cols-2 gap-2">
                <input
                  type="number"
                  min={0}
                  max={2}
                  step={0.05}
                  value={options.voiceGain}
                  onChange={(e) =>
                    onChangeOptions({
                      ...options,
                      voiceGain: Number(e.target.value) || 0,
                    })
                  }
                  className="w-full rounded-xl border border-white/10 bg-black/30 px-3 py-2 text-sm text-white focus:border-violet-400 focus:outline-none"
                />
                <input
                  type="number"
                  min={0}
                  max={2}
                  step={0.05}
                  value={options.accompanimentGain}
                  onChange={(e) =>
                    onChangeOptions({
                      ...options,
                      accompanimentGain: Number(e.target.value) || 0,
                    })
                  }
                  className="w-full rounded-xl border border-white/10 bg-black/30 px-3 py-2 text-sm text-white focus:border-violet-400 focus:outline-none"
                />
              </div>
            </label>

            <label className="flex items-center gap-2.5 text-xs text-slate-300 sm:col-span-2">
              <input
                type="checkbox"
                checked={options.useNoiseReduction}
                onChange={(e) =>
                  onChangeOptions({ ...options, useNoiseReduction: e.target.checked })
                }
                className="h-4 w-4 rounded border-white/20 bg-black/40 text-violet-500 focus:ring-violet-500"
              />
              <span>Apply spectral noise reduction (requires `noisereduce` on backend)</span>
            </label>
          </div>
        )}
      </div>

      {/* Prominent Generate CTA */}
      <div className="mt-6 flex flex-wrap items-center justify-between gap-4">
        <p className="text-xs text-slate-400">
          {health
            ? `Connected to ${health.app_name} (${health.device.toUpperCase()} · ${
                health.synthesis_mode === "fluidsynth" ? "FluidSynth SF2" : "PrettyMIDI Synth"
              })`
            : "Upload preview works offline; generation requires the local FastAPI server."}
        </p>

        <button
          type="button"
          onClick={onGenerate}
          disabled={!canGenerate}
          className="inline-flex w-full items-center justify-center gap-2.5 rounded-2xl bg-gradient-to-r from-violet-600 via-purple-600 to-indigo-600 px-7 py-3.5 text-sm font-semibold text-white shadow-[0_10px_35px_rgba(124,58,237,0.45)] transition-all duration-200 hover:-translate-y-0.5 hover:shadow-[0_14px_40px_rgba(139,92,246,0.6)] disabled:translate-y-0 disabled:cursor-not-allowed disabled:opacity-45 disabled:shadow-none sm:w-auto"
        >
          <Sparkles className={`h-4 w-4 ${isProcessing ? "animate-spin" : ""}`} />
          <span>{isProcessing ? "Generating Accompaniment..." : "Generate Accompaniment"}</span>
        </button>
      </div>
    </section>
  );
}
