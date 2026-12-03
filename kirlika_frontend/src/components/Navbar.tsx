import { Activity, AlertTriangle, RefreshCw, WifiOff } from "lucide-react";
import type { HealthResponse } from "../types/kirlika";

interface NavbarProps {
  health: HealthResponse | null;
  healthError: string | null;
  checkingHealth: boolean;
  onRefreshHealth: () => void;
}

export function Navbar({
  health,
  healthError,
  checkingHealth,
  onRefreshHealth,
}: NavbarProps) {
  const isReady = Boolean(health?.trackers_ready);
  const isDegraded = Boolean(health && !health.trackers_ready);

  return (
    <header className="sticky top-0 z-40 border-b border-white/[0.07] bg-[#060714]/80 backdrop-blur-xl">
      <div className="mx-auto flex max-w-6xl items-center justify-between px-4 py-3.5 sm:px-6">
        <a href="#top" className="group flex items-center gap-3">
          <div className="relative flex h-10 w-10 items-center justify-center rounded-xl bg-gradient-to-br from-violet-500 via-purple-600 to-indigo-600 shadow-[0_0_24px_rgba(139,92,246,0.45)] transition-transform duration-300 group-hover:scale-105">
            <svg
              viewBox="0 0 32 32"
              className="h-6 w-6 text-white"
              fill="none"
              aria-hidden="true"
            >
              <path
                d="M6 17v-2m4 5V12m4 9V9m4 11v-8m4 6v-4m4 3v-2"
                stroke="currentColor"
                strokeWidth="2.4"
                strokeLinecap="round"
              />
            </svg>
          </div>
          <div>
            <div className="flex items-center gap-2">
              <span className="text-lg font-bold tracking-tight text-white">Kirlika</span>
              <span className="rounded-full border border-violet-400/30 bg-violet-500/15 px-2 py-0.5 font-mono text-[10px] font-semibold uppercase tracking-wider text-violet-200">
                V3.2 Studio
              </span>
            </div>
            <p className="hidden text-xs text-slate-400 sm:block">
              AI Vocal Melody &amp; Accompaniment Engine
            </p>
          </div>
        </a>

        <nav className="hidden items-center gap-6 text-sm font-medium text-slate-300 lg:flex">
          <a href="#studio" className="transition-colors hover:text-violet-300">
            Live Studio
          </a>
          <a href="#results" className="transition-colors hover:text-violet-300">
            Live Results
          </a>
          <a href="#previous-experiment" className="transition-colors hover:text-violet-300">
            Previous Experiment
          </a>
          <a href="#pipeline" className="transition-colors hover:text-violet-300">
            Pipeline
          </a>
          <a href="#about" className="transition-colors hover:text-violet-300">
            About
          </a>
        </nav>

        <div className="flex items-center gap-2">
          <div
            className={`flex items-center gap-2 rounded-full border px-3 py-1.5 text-xs font-medium ${
              isReady
                ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-300"
                : isDegraded
                  ? "border-amber-500/30 bg-amber-500/10 text-amber-200"
                  : "border-rose-500/30 bg-rose-500/10 text-rose-200"
            }`}
            title={
              healthError ||
              (health
                ? `Synthesis: ${health.synthesis_mode} | Device: ${health.device}`
                : "Checking backend")
            }
          >
            {isReady ? (
              <Activity className="h-3.5 w-3.5 text-emerald-400" />
            ) : isDegraded ? (
              <AlertTriangle className="h-3.5 w-3.5 text-amber-400" />
            ) : (
              <WifiOff className="h-3.5 w-3.5 text-rose-400" />
            )}
            <span className="hidden sm:inline">
              {isReady
                ? "API Ready"
                : isDegraded
                  ? "Trackers Missing"
                  : "Backend Offline"}
            </span>
          </div>

          <button
            type="button"
            onClick={onRefreshHealth}
            disabled={checkingHealth}
            aria-label="Refresh backend status"
            className="flex h-8 w-8 items-center justify-center rounded-full border border-white/10 bg-white/[0.04] text-slate-300 transition hover:border-violet-400/40 hover:text-white disabled:opacity-50"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${checkingHealth ? "animate-spin" : ""}`} />
          </button>
        </div>
      </div>
    </header>
  );
}
