import {
  Activity,
  AudioWaveform,
  Compass,
  GitMerge,
  Piano,
  Sparkles,
} from "lucide-react";

const PIPELINE_STEPS = [
  {
    step: "01",
    title: "CREPE + RMVPE + FCPE",
    description:
      "Runs three complementary neural F0 estimators on the preprocessed mono vocal track at 10 ms resolution.",
    icon: AudioWaveform,
  },
  {
    step: "02",
    title: "Pitch Consensus",
    description:
      "Keeps frames voiced by at least two trackers, computes median F0, and scores cross-tracker agreement in cents.",
    icon: GitMerge,
  },
  {
    step: "03",
    title: "Key / BPM Estimation",
    description:
      "Correlates melody pitch classes against Krumhansl profiles for tonal center and builds a beat-aligned bar grid.",
    icon: Compass,
  },
  {
    step: "04",
    title: "Chord Generation",
    description:
      "Scores diatonic triads per bar and smooths transitions (such as ii–V–I) using Viterbi dynamic programming.",
    icon: Sparkles,
  },
  {
    step: "05",
    title: "MIDI Arrangement",
    description:
      "Voices smooth piano triad inversions alongside root-and-fifth bass accompaniment in a two-track MIDI score.",
    icon: Piano,
  },
  {
    step: "06",
    title: "Audio Synthesis",
    description:
      "Renders the MIDI via FluidSynth or PrettyMIDI synthesis and balances it cleanly behind the original vocal.",
    icon: Activity,
  },
];

export function PipelineArchitecture() {
  return (
    <section id="pipeline" className="studio-glass scroll-mt-24 rounded-3xl p-6 sm:p-8">
      <div className="mb-6 flex flex-wrap items-end justify-between gap-4">
        <div>
          <span className="font-mono text-xs font-semibold uppercase tracking-widest text-violet-300">
            Architecture
          </span>
          <h2 className="mt-1 text-xl font-bold text-white sm:text-2xl">
            How the Kirlika V3.2 Pipeline Works
          </h2>
        </div>
        <p className="max-w-xl text-xs leading-relaxed text-slate-400">
          CREPE + RMVPE + FCPE → Pitch Consensus → Key/BPM Estimation → Chord Generation → MIDI Arrangement → Audio Synthesis
        </p>
      </div>

      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
        {PIPELINE_STEPS.map((item) => {
          const Icon = item.icon;
          return (
            <div
              key={item.step}
              className="studio-glass-subtle group relative overflow-hidden rounded-2xl p-5 transition duration-200 hover:-translate-y-0.5 hover:border-violet-400/35"
            >
              <div className="mb-3 flex items-center justify-between">
                <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-violet-500/15 text-violet-300 transition-colors group-hover:bg-violet-500/25">
                  <Icon className="h-5 w-5" />
                </div>
                <span className="font-mono text-xs font-bold text-violet-400/70">
                  STEP {item.step}
                </span>
              </div>
              <h3 className="text-base font-semibold text-white">{item.title}</h3>
              <p className="mt-1.5 text-xs leading-relaxed text-slate-400">
                {item.description}
              </p>
            </div>
          );
        })}
      </div>
    </section>
  );
}
