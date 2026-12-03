import {
  Archive,
  AudioLines,
  Download,
  FileCode2,
  Gauge,
  KeyRound,
  Layers,
  Loader2,
  Music,
} from "lucide-react";
import { useEffect, useState } from "react";
import type { ExperimentSummary } from "../types/kirlika";
import { MidiAccompanimentPlayer } from "./MidiAccompanimentPlayer";

const ARCHIVE_WAV_PATH = "/previous_experiment/Kirlika_V3_Vocal_With_Accompaniment.wav";
const ARCHIVE_MIDI_PATH = "/previous_experiment/Kirlika_V3_Accompaniment.mid";
const ARCHIVE_SUMMARY_PATH = "/previous_experiment/Kirlika_V3_Experiment_Summary.json";

export function PreviousExperimentResults() {
  const [summary, setSummary] = useState<ExperimentSummary | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    setError(null);

    fetch(ARCHIVE_SUMMARY_PATH)
      .then(async (res) => {
        if (!res.ok) {
          throw new Error(`Could not load ${ARCHIVE_SUMMARY_PATH} (HTTP ${res.status})`);
        }
        return (await res.json()) as ExperimentSummary;
      })
      .then((data) => {
        if (!cancelled) setSummary(data);
      })
      .catch((err) => {
        if (!cancelled) {
          setError(
            err instanceof Error
              ? err.message
              : "Failed to load archived experiment summary JSON.",
          );
        }
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });

    return () => {
      cancelled = true;
    };
  }, []);

  return (
    <section
      id="previous-experiment"
      className="studio-glass scroll-mt-24 rounded-3xl border-amber-400/20 p-6 sm:p-8"
    >
      {/* Clear Archived Banner */}
      <div className="mb-6 flex flex-wrap items-start justify-between gap-4">
        <div>
          <div className="mb-2.5 inline-flex items-center gap-2 rounded-full border border-amber-400/35 bg-amber-500/15 px-3 py-1 text-xs font-semibold text-amber-200">
            <Archive className="h-3.5 w-3.5 text-amber-300" />
            <span>Previous Kirlika V3.2 Notebook Experiment · Archived Output (Not Newly Generated)</span>
          </div>
          <h2 className="text-xl font-bold text-white sm:text-2xl">
            Previous Experiment Results
          </h2>
          <p className="mt-1 text-sm text-slate-400">
            Loaded directly from the existing{" "}
            <span className="font-mono text-xs text-slate-300">Kirlika_V3_Vocal_With_Accompaniment.wav</span>,{" "}
            <span className="font-mono text-xs text-slate-300">Kirlika_V3_Accompaniment.mid</span>, and{" "}
            <span className="font-mono text-xs text-slate-300">Kirlika_V3_Experiment_Summary.json</span>{" "}
            files produced by the notebook run.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <a
            href={ARCHIVE_WAV_PATH}
            download="Kirlika_V3_Vocal_With_Accompaniment.wav"
            className="inline-flex items-center gap-2 rounded-xl bg-gradient-to-r from-violet-600 to-purple-600 px-4 py-2.5 text-xs font-semibold text-white shadow-lg shadow-violet-600/25 transition hover:brightness-110"
          >
            <Download className="h-3.5 w-3.5" />
            Download WAV
          </a>
          <a
            href={ARCHIVE_MIDI_PATH}
            download="Kirlika_V3_Accompaniment.mid"
            className="inline-flex items-center gap-2 rounded-xl border border-violet-400/35 bg-violet-500/15 px-4 py-2.5 text-xs font-semibold text-violet-100 transition hover:bg-violet-500/25"
          >
            <Download className="h-3.5 w-3.5" />
            Download MIDI
          </a>
          <a
            href={ARCHIVE_SUMMARY_PATH}
            download="Kirlika_V3_Experiment_Summary.json"
            className="inline-flex items-center gap-1.5 rounded-xl border border-white/10 bg-white/[0.04] px-3 py-2.5 text-xs font-medium text-slate-200 transition hover:border-violet-400/40"
          >
            <FileCode2 className="h-3.5 w-3.5 text-violet-300" />
            Summary JSON
          </a>
        </div>
      </div>

      {/* Audio Players for Actual Existing WAV & MIDI */}
      <div className="grid gap-5 lg:grid-cols-2">
        <div className="studio-glass-subtle rounded-2xl p-5">
          <div className="mb-3 flex items-center gap-2.5">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-gradient-to-br from-violet-600 to-purple-600 text-white">
              <AudioLines className="h-4 w-4" />
            </div>
            <div>
              <h3 className="text-sm font-bold text-white">
                Archived Vocal + Accompaniment Mix (WAV)
              </h3>
              <p className="font-mono text-[11px] text-slate-400">
                Kirlika_V3_Vocal_With_Accompaniment.wav
              </p>
            </div>
          </div>
          <audio controls src={ARCHIVE_WAV_PATH} className="w-full rounded-lg" />
        </div>

        <div className="studio-glass-subtle rounded-2xl p-5">
          <div className="mb-3 flex items-center gap-2.5">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-violet-500/20 text-violet-300">
              <Music className="h-4 w-4" />
            </div>
            <div>
              <h3 className="text-sm font-bold text-white">
                Archived Accompaniment Score (MIDI)
              </h3>
              <p className="font-mono text-[11px] text-slate-400">
                Kirlika_V3_Accompaniment.mid
              </p>
            </div>
          </div>
          <MidiAccompanimentPlayer midiUrl={ARCHIVE_MIDI_PATH} />
        </div>
      </div>

      {/* Actual Metadata from Kirlika_V3_Experiment_Summary.json */}
      <div className="mt-6">
        {loading && (
          <div className="flex items-center gap-2 text-sm text-slate-400">
            <Loader2 className="h-4 w-4 animate-spin text-violet-400" />
            <span>Loading Kirlika_V3_Experiment_Summary.json...</span>
          </div>
        )}

        {error && (
          <div className="rounded-xl border border-rose-500/30 bg-rose-500/10 p-4 text-sm text-rose-200">
            {error}
          </div>
        )}

        {summary && (
          <div className="space-y-6">
            <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
              <div className="studio-glass-subtle rounded-2xl p-4">
                <p className="text-xs font-medium uppercase tracking-wider text-slate-400">
                  Notebook Input Clip
                </p>
                <p className="mt-2 truncate font-mono text-sm font-semibold text-white" title={summary.input_audio}>
                  {summary.input_audio}
                </p>
                <p className="mt-1 font-mono text-xs text-slate-400">
                  Duration: {summary.audio_duration_s.toFixed(3)}s · {summary.confident_melody_frames.toLocaleString()} frames
                </p>
              </div>

              <div className="studio-glass-subtle rounded-2xl p-4">
                <div className="flex items-center gap-2 text-xs font-medium uppercase tracking-wider text-slate-400">
                  <Gauge className="h-4 w-4 text-violet-400" />
                  Estimated Tempo
                </div>
                <p className="mt-2 font-mono text-2xl font-bold text-white">
                  {summary.estimated_bpm.toFixed(3)}{" "}
                  <span className="text-xs font-normal text-slate-400">BPM</span>
                </p>
              </div>

              <div className="studio-glass-subtle rounded-2xl p-4">
                <div className="flex items-center gap-2 text-xs font-medium uppercase tracking-wider text-slate-400">
                  <KeyRound className="h-4 w-4 text-violet-400" />
                  Estimated Key
                </div>
                <p className="mt-2 text-2xl font-bold text-white">{summary.estimated_key}</p>
                <p className="mt-0.5 font-mono text-xs text-slate-400">
                  Profile corr: {summary.key_profile_correlation.toFixed(4)}
                </p>
              </div>

              <div className="studio-glass-subtle rounded-2xl p-4">
                <div className="flex items-center gap-2 text-xs font-medium uppercase tracking-wider text-slate-400">
                  <Layers className="h-4 w-4 text-violet-400" />
                  Chord Sections
                </div>
                <p className="mt-2 font-mono text-2xl font-bold text-white">
                  {summary.merged_chord_sections}
                  <span className="ml-2 text-xs font-normal text-slate-400">
                    ({summary.chord_decision_windows} windows)
                  </span>
                </p>
              </div>
            </div>

            {/* Chord Progression Sequence */}
            {summary.chord_progression.length > 0 && (
              <div>
                <h3 className="mb-2.5 text-xs font-semibold uppercase tracking-wider text-slate-300">
                  Archived Chord Progression Sequence
                </h3>
                <div className="flex flex-wrap gap-2">
                  {summary.chord_progression.map((chord, idx) => (
                    <div
                      key={`${chord}-${idx}`}
                      className="flex items-center gap-1.5 rounded-xl border border-violet-400/25 bg-violet-500/10 px-3 py-1.5 font-mono text-xs font-semibold text-violet-200"
                    >
                      <span className="text-[10px] text-slate-400">#{idx + 1}</span>
                      <span>{chord}</span>
                    </div>
                  ))}
                </div>
              </div>
            )}

            {/* Recorded Saraga Swara Model Comparison from JSON */}
            {summary.model_comparison && summary.model_comparison.length > 0 && (
              <div>
                <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2">
                  <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-300">
                    Recorded Saraga Swara Classifier Benchmark (from Summary JSON)
                  </h3>
                  <span className="font-mono text-[11px] text-slate-400">
                    Swara model in accompaniment run: {summary.swara_model || "Not evaluated"}
                  </span>
                </div>

                <div className="overflow-x-auto rounded-2xl border border-white/[0.08] bg-black/25">
                  <table className="w-full text-left text-xs">
                    <thead className="border-b border-white/[0.08] bg-white/[0.03] text-slate-300">
                      <tr>
                        <th className="px-4 py-2.5 font-semibold">Model</th>
                        <th className="px-4 py-2.5 font-semibold">Val Accuracy</th>
                        <th className="px-4 py-2.5 font-semibold">Val Macro-F1</th>
                        <th className="px-4 py-2.5 font-semibold">Test Accuracy</th>
                        <th className="px-4 py-2.5 font-semibold">Test Macro-F1</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-white/[0.06] font-mono text-slate-200">
                      {summary.model_comparison.map((row) => (
                        <tr key={row.model} className="hover:bg-white/[0.02]">
                          <td className="px-4 py-2.5 font-sans font-semibold text-white">
                            {row.model}
                          </td>
                          <td className="px-4 py-2.5">{(row.val_accuracy * 100).toFixed(2)}%</td>
                          <td className="px-4 py-2.5">{row.val_macro_f1.toFixed(4)}</td>
                          <td className="px-4 py-2.5">{(row.test_accuracy * 100).toFixed(2)}%</td>
                          <td className="px-4 py-2.5">{row.test_macro_f1.toFixed(4)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )}

            {summary.note && (
              <p className="rounded-xl border border-white/[0.07] bg-white/[0.02] px-4 py-3 text-xs text-slate-400">
                <span className="font-semibold text-slate-300">Methodology Note: </span>
                {summary.note}
              </p>
            )}
          </div>
        )}
      </div>
    </section>
  );
}
