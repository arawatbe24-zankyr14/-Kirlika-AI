import { AlertTriangle, CheckCircle2, Loader2 } from "lucide-react";
import type { JobResponse, JobStatus } from "../types/kirlika";

interface ProcessingStatusProps {
  job: JobResponse | null;
  submitError: string | null;
}

const ORDERED_STAGES: { key: JobStatus; label: string }[] = [
  { key: "preprocessing", label: "Audio Prep" },
  { key: "extracting_pitch", label: "3-Tracker F0" },
  { key: "analyzing_harmony", label: "Key & Chords" },
  { key: "synthesizing_audio", label: "MIDI & Mix" },
];

function stageIndex(status: JobStatus): number {
  const map: Record<JobStatus, number> = {
    queued: -1,
    preprocessing: 0,
    extracting_pitch: 1,
    analyzing_harmony: 2,
    synthesizing_audio: 3,
    completed: 4,
    failed: -1,
  };
  return map[status];
}

export function ProcessingStatus({ job, submitError }: ProcessingStatusProps) {
  if (!job && !submitError) return null;

  if (submitError && !job) {
    return (
      <section className="studio-glass rounded-3xl border-rose-500/35 p-6">
        <div className="flex items-start gap-3 text-rose-200">
          <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-rose-400" />
          <div>
            <h3 className="font-semibold text-rose-100">Generation Request Failed</h3>
            <p className="mt-1 text-sm text-rose-200/90">{submitError}</p>
          </div>
        </div>
      </section>
    );
  }

  if (!job) return null;

  const isFailed = job.status === "failed";
  const isDone = job.status === "completed";
  const currentIdx = stageIndex(job.status);

  return (
    <section className="studio-glass rounded-3xl p-6 sm:p-7">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-3">
          {isFailed ? (
            <AlertTriangle className="h-5 w-5 text-rose-400" />
          ) : isDone ? (
            <CheckCircle2 className="h-5 w-5 text-emerald-400" />
          ) : (
            <Loader2 className="h-5 w-5 animate-spin text-violet-400" />
          )}
          <div>
            <h3 className="text-base font-semibold text-white">
              {isFailed
                ? "Processing Failed"
                : isDone
                  ? "Accompaniment Ready"
                  : "Processing Vocal Track"}
            </h3>
            <p className="text-xs text-slate-400">{job.stage_message}</p>
          </div>
        </div>

        <div className="flex items-center gap-2 font-mono text-xs">
          <span className="rounded-full border border-white/10 bg-white/[0.04] px-2.5 py-1 text-slate-300">
            Job {job.job_id.slice(0, 8)}
          </span>
          <span className="rounded-full border border-violet-400/30 bg-violet-500/15 px-2.5 py-1 text-violet-200">
            {job.progress}%
          </span>
        </div>
      </div>

      {/* Progress Bar */}
      <div className="mt-4 h-2 w-full overflow-hidden rounded-full bg-white/[0.07]">
        <div
          className={`h-full rounded-full transition-all duration-500 ${
            isFailed
              ? "bg-rose-500"
              : isDone
                ? "bg-gradient-to-r from-emerald-500 to-teal-400"
                : "bg-gradient-to-r from-violet-500 via-purple-500 to-fuchsia-500"
          }`}
          style={{ width: `${Math.max(4, job.progress)}%` }}
        />
      </div>

      {/* Stage Pills */}
      <div className="mt-4 grid grid-cols-2 gap-2.5 sm:grid-cols-4">
        {ORDERED_STAGES.map((stage, idx) => {
          const completed = isDone || currentIdx > idx;
          const active = !isDone && !isFailed && currentIdx === idx;
          return (
            <div
              key={stage.key}
              className={`rounded-xl border px-3 py-2 text-xs font-medium transition-colors ${
                completed
                  ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-200"
                  : active
                    ? "border-violet-400/45 bg-violet-500/15 text-violet-100"
                    : "border-white/[0.07] bg-white/[0.02] text-slate-500"
              }`}
            >
              {stage.label}
            </div>
          );
        })}
      </div>

      {(job.error || submitError) && (
        <div className="mt-4 rounded-xl border border-rose-500/30 bg-rose-500/10 px-4 py-3 text-sm text-rose-200">
          {job.error || submitError}
        </div>
      )}
    </section>
  );
}
