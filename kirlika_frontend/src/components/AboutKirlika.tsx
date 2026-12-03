import {
  AudioWaveform,
  Compass,
  Cpu,
  GitMerge,
  Info,
  Piano,
  Sparkles,
} from "lucide-react";

const METHODOLOGY_CARDS = [
  {
    title: "Three Neural Pitch Trackers",
    icon: AudioWaveform,
    body: "Kirlika V3.2 runs CREPE (full capacity at 16 kHz), RMVPE, and FCPE in parallel at 10 ms frame resolution so no single pitch estimator's octave or noise artifacts dominate the melody contour.",
  },
  {
    title: "Consensus F0 Fusion",
    icon: GitMerge,
    body: "Frames voiced by at least two trackers are retained via median F0 aggregation, paired with a cent-spread agreement confidence score and continuous MIDI pitch-class mapping.",
  },
  {
    title: "Key & Tempo Estimation",
    icon: Compass,
    body: "Global tonal center is inferred by correlating the vocal pitch-class histogram against 24 Krumhansl major/minor profiles, while Librosa beat tracking segments the recording into bar-aligned windows.",
  },
  {
    title: "Theory-Guided Chord Generation",
    icon: Sparkles,
    body: "Because Saraga does not provide chord labels, candidate diatonic triads are scored per bar against melody pitch classes and smoothed with Viterbi dynamic programming (favoring ii–V–I and harmonic continuity).",
  },
  {
    title: "Voice-Led MIDI & Synthesis",
    icon: Piano,
    body: "Merged chord sections are arranged into smooth piano triad inversions and root-fifth bass lines in MIDI, rendered via FluidSynth or PrettyMIDI synthesis and mixed cleanly behind the original vocal.",
  },
  {
    title: "Honest Research Scope",
    icon: Cpu,
    body: "Swara classification models (XGBoost, RandomForest, ExtraTrees, BiLSTM) trained on Saraga Melodia pseudo-labels are benchmarked independently and are optional for live accompaniment generation.",
  },
];

export function AboutKirlika() {
  return (
    <section id="about" className="studio-glass scroll-mt-24 rounded-3xl p-6 sm:p-8">
      <div className="mb-6 flex flex-wrap items-start justify-between gap-4">
        <div>
          <div className="inline-flex items-center gap-2 font-mono text-xs font-semibold uppercase tracking-widest text-violet-300">
            <Info className="h-3.5 w-3.5" />
            <span>About Kirlika</span>
          </div>
          <h2 className="mt-1.5 text-xl font-bold text-white sm:text-2xl">
            Melody-Aware AI Accompaniment Architecture
          </h2>
          <p className="mt-2 max-w-3xl text-sm leading-relaxed text-slate-300">
            Kirlika is a hybrid signal-processing, deep-pitch-tracking, and music-theory
            system built so the singer&apos;s melody leads and harmonic backing follows with
            musical coherence.
          </p>
        </div>
      </div>

      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
        {METHODOLOGY_CARDS.map((card) => {
          const Icon = card.icon;
          return (
            <div
              key={card.title}
              className="studio-glass-subtle rounded-2xl p-5 transition duration-200 hover:border-violet-400/35"
            >
              <div className="mb-3 flex h-10 w-10 items-center justify-center rounded-xl bg-violet-500/15 text-violet-300">
                <Icon className="h-5 w-5" />
              </div>
              <h3 className="text-base font-semibold text-white">{card.title}</h3>
              <p className="mt-1.5 text-xs leading-relaxed text-slate-400">{card.body}</p>
            </div>
          );
        })}
      </div>
    </section>
  );
}
