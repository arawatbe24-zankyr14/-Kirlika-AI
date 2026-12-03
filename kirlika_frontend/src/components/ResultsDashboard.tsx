import {
  AudioLines,
  Download,
  FileCode2,
  FileSpreadsheet,
  Gauge,
  KeyRound,
  Layers,
  Mic,
  Music,
} from "lucide-react";
import { resolveArtifactUrl } from "../api/kirlikaClient";
import type { JobResponse } from "../types/kirlika";
import { MidiAccompanimentPlayer } from "./MidiAccompanimentPlayer";

interface ResultsDashboardProps {
  job: JobResponse | null;
  localPreviewUrl: string | null;
}

export function ResultsDashboard({ job, localPreviewUrl }: ResultsDashboardProps) {
  if (!job || job.status !== "completed" || !job.summary || !job.artifacts) {
    return (
      <section id="results" className="studio-glass scroll-mt-24 rounded-3xl p-6 sm:p-8">
        <div className="flex flex-col items-center justify-center py-6 text-center">
          <div className="mb-3 flex h-12 w-12 items-center justify-center rounded-2xl border border-white/10 bg-white/[0.03] text-violet-300">
            <AudioLines className="h-6 w-6" />
          </div>
          <h2 className="text-lg font-bold text-white">Live Website Generation Results</h2>
          <p className="mt-1.5 max-w-lg text-sm text-slate-400">
            Upload a vocal recording above and click{" "}
            <span className="text-violet-300">Generate Accompaniment</span> when the FastAPI
            backend is running. Newly generated audio, chord timelines, and downloads will
            appear here — or inspect the archived notebook output directly below.
          </p>
        </div>
      </section>
    );
  }

  const { summary, artifacts } = job;
  const sections = job.chord_progression || [];
  const originalAudioUrl = artifacts.original_wav
    ? resolveArtifactUrl(artifacts.original_wav)
    : localPreviewUrl;
  const mixedWavUrl = resolveArtifactUrl(artifacts.mixed_wav);
  const midiUrl = resolveArtifactUrl(artifacts.midi);
  const chordsCsvUrl = resolveArtifactUrl(artifacts.chords_csv);
  const summaryJsonUrl = resolveArtifactUrl(artifacts.summary_json);

  return (
    <section id="results" className="scroll-mt-24 space-y-6">
      {/* Top Musical Analysis Metrics */}
      <div className="studio-glass rounded-3xl p-6 sm:p-8">
        <div className="mb-6 flex flex-wrap items-center justify-between gap-4">
          <div>
            <span className="mb-1.5 inline-block rounded-full border border-emerald-400/30 bg-emerald-500/10 px-2.5 py-0.5 font-mono text-[10px] font-semibold uppercase tracking-wider text-emerald-300">
              Live Backend Run
            </span>
            <h2 className="text-xl font-bold text-white sm:text-2xl">
              Live Website Generation Results
            </h2>
            <p className="mt-1 text-sm text-slate-400">
              {summary.input_audio} · {summary.audio_duration_s.toFixed(2)}s ·{" "}
              {summary.confident_melody_frames.toLocaleString()} consensus F0 frames
            </p>
          </div>

          {/* Primary Download Actions */}
          <div className="flex flex-wrap items-center gap-2.5">
            <a
              href={mixedWavUrl}
              download="Kirlika_V3_Vocal_With_Accompaniment.wav"
              className="inline-flex items-center gap-2 rounded-xl bg-gradient-to-r from-violet-600 to-purple-600 px-4 py-2.5 text-xs font-semibold text-white shadow-lg shadow-violet-600/30 transition hover:brightness-110"
            >
              <Download className="h-3.5 w-3.5" />
              Download WAV
            </a>
            <a
              href={midiUrl}
              download="Kirlika_V3_Accompaniment.mid"
              className="inline-flex items-center gap-2 rounded-xl border border-violet-400/35 bg-violet-500/15 px-4 py-2.5 text-xs font-semibold text-violet-100 transition hover:bg-violet-500/25"
            >
              <Download className="h-3.5 w-3.5" />
              Download MIDI
            </a>
            <a
              href={chordsCsvUrl}
              download="kirlika_v3_chord_progression.csv"
              className="inline-flex items-center gap-1.5 rounded-xl border border-white/10 bg-white/[0.04] px-3 py-2.5 text-xs font-medium text-slate-200 transition hover:border-violet-400/40"
            >
              <FileSpreadsheet className="h-3.5 w-3.5 text-violet-300" />
              Chords CSV
            </a>
            <a
              href={summaryJsonUrl}
              download="Kirlika_V3_Experiment_Summary.json"
              className="inline-flex items-center gap-1.5 rounded-xl border border-white/10 bg-white/[0.04] px-3 py-2.5 text-xs font-medium text-slate-200 transition hover:border-violet-400/40"
            >
              <FileCode2 className="h-3.5 w-3.5 text-violet-300" />
              Summary JSON
            </a>
          </div>
        </div>

        {/* Stat Cards */}
        <div className="grid gap-4 sm:grid-cols-3">
          <div className="studio-glass-subtle rounded-2xl p-4">
            <div className="flex items-center gap-2 text-xs font-medium uppercase tracking-wider text-slate-400">
              <Gauge className="h-4 w-4 text-violet-400" />
              Estimated Tempo
            </div>
            <p className="mt-2 font-mono text-3xl font-bold text-white">
              {summary.estimated_bpm.toFixed(1)}{" "}
              <span className="text-sm font-normal text-slate-400">BPM</span>
            </p>
          </div>

          <div className="studio-glass-subtle rounded-2xl p-4">
            <div className="flex items-center gap-2 text-xs font-medium uppercase tracking-wider text-slate-400">
              <KeyRound className="h-4 w-4 text-violet-400" />
              Estimated Musical Key
            </div>
            <p className="mt-2 text-2xl font-bold text-white">{summary.estimated_key}</p>
            <p className="mt-0.5 font-mono text-xs text-slate-400">
              Profile correlation: {summary.key_profile_correlation.toFixed(3)}
            </p>
          </div>

          <div className="studio-glass-subtle rounded-2xl p-4">
            <div className="flex items-center gap-2 text-xs font-medium uppercase tracking-wider text-slate-400">
              <Layers className="h-4 w-4 text-violet-400" />
              Harmonic Sections
            </div>
            <p className="mt-2 font-mono text-3xl font-bold text-white">
              {summary.merged_chord_sections}
              <span className="ml-2 text-xs font-normal text-slate-400">
                (from {summary.chord_decision_windows} bars)
              </span>
            </p>
          </div>
        </div>

        {/* Chord Progression Timeline */}
        <div className="mt-6">
          <h3 className="mb-3 text-sm font-semibold uppercase tracking-wider text-slate-300">
            Chord Progression
          </h3>
          {sections.length > 0 ? (
            <div className="grid gap-2.5 sm:grid-cols-2 md:grid-cols-3 lg:grid-cols-4">
              {sections.map((sec) => (
                <div
                  key={`${sec.segment}-${sec.start_s}`}
                  className="rounded-2xl border border-violet-400/20 bg-gradient-to-br from-violet-500/10 to-indigo-500/[0.04] p-3.5"
                >
                  <div className="flex items-baseline justify-between">
                    <span className="font-mono text-lg font-bold text-violet-200">
                      {sec.chord}
                    </span>
                    <span className="font-mono text-[11px] text-slate-400">
                      {sec.start_s.toFixed(1)}s – {sec.end_s.toFixed(1)}s
                    </span>
                  </div>
                  <div className="mt-2 flex items-center justify-between text-[11px] text-slate-400">
                    <span>Duration: {sec.duration_s.toFixed(1)}s</span>
                    <span>
                      Fit: {(sec.melody_compatibility * 100).toFixed(0)}%
                    </span>
                  </div>
                  <div className="mt-1.5 h-1.5 w-full overflow-hidden rounded-full bg-white/10">
                    <div
                      className="h-full rounded-full bg-violet-400"
                      style={{
                        width: `${Math.min(100, Math.max(8, sec.melody_compatibility * 100))}%`,
                      }}
                    />
                  </div>
                </div>
              ))}
            </div>
          ) : (
            <p className="text-sm text-slate-400">
              {summary.chord_progression.join(" → ") || "No chord sections returned."}
            </p>
          )}
        </div>
      </div>

      {/* Three Audio Players */}
      <div className="grid gap-5 lg:grid-cols-3">
        {/* 1. Original Vocal */}
        <div className="studio-glass rounded-3xl p-5">
          <div className="mb-3 flex items-center gap-2.5">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-slate-800 text-violet-300">
              <Mic className="h-4 w-4" />
            </div>
            <div>
              <h3 className="text-sm font-bold text-white">Original Vocal</h3>
              <p className="text-xs text-slate-400">Isolated input recording</p>
            </div>
          </div>
          {originalAudioUrl ? (
            <audio controls src={originalAudioUrl} className="w-full rounded-lg" />
          ) : (
            <p className="text-xs text-slate-400">Original audio artifact unavailable.</p>
          )}
        </div>

        {/* 2. Generated Accompaniment (MIDI Synth Player) */}
        <div className="studio-glass rounded-3xl p-5">
          <div className="mb-3 flex items-center gap-2.5">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-violet-500/20 text-violet-300">
              <Music className="h-4 w-4" />
            </div>
            <div>
              <h3 className="text-sm font-bold text-white">Generated Accompaniment</h3>
              <p className="text-xs text-slate-400">Piano + bass from generated MIDI</p>
            </div>
          </div>
          <MidiAccompanimentPlayer midiUrl={midiUrl} />
        </div>

        {/* 3. Final Mixed Audio */}
        <div className="studio-glass rounded-3xl border-violet-400/30 p-5">
          <div className="mb-3 flex items-center gap-2.5">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-gradient-to-br from-violet-600 to-purple-600 text-white">
              <AudioLines className="h-4 w-4" />
            </div>
            <div>
              <h3 className="text-sm font-bold text-white">Final Mixed Track</h3>
              <p className="text-xs text-slate-400">Voice + synthesized backing WAV</p>
            </div>
          </div>
          <audio controls src={mixedWavUrl} className="w-full rounded-lg" />
        </div>
      </div>
    </section>
  );
}
