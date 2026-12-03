import { Loader2, Pause, Piano, Play, Square } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { midiToFrequency, parseMidiBuffer, type ParsedMidi } from "../utils/midiPlayer";

interface MidiAccompanimentPlayerProps {
  midiUrl: string;
}

function formatTime(sec: number): string {
  const s = Math.max(0, Math.floor(sec));
  const m = Math.floor(s / 60);
  const rem = s % 60;
  return `${m}:${rem.toString().padStart(2, "0")}`;
}

export function MidiAccompanimentPlayer({ midiUrl }: MidiAccompanimentPlayerProps) {
  const [parsed, setParsed] = useState<ParsedMidi | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [isPlaying, setIsPlaying] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);

  const audioCtxRef = useRef<AudioContext | null>(null);
  const rafRef = useRef<number | null>(null);
  const startWallRef = useRef<number>(0);
  const offsetRef = useRef<number>(0);
  const activeNodesRef = useRef<Array<{ stop: () => void }>>([]);

  const stopPlayback = (resetOffset = false) => {
    if (rafRef.current !== null) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }
    for (const node of activeNodesRef.current) {
      try {
        node.stop();
      } catch {
        // Ignore already-stopped nodes
      }
    }
    activeNodesRef.current = [];
    if (resetOffset) {
      offsetRef.current = 0;
      setCurrentTime(0);
    }
    setIsPlaying(false);
  };

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    setError(null);
    stopPlayback(true);

    fetch(midiUrl)
      .then(async (res) => {
        if (!res.ok) {
          throw new Error(`Failed to load MIDI artifact (HTTP ${res.status})`);
        }
        return res.arrayBuffer();
      })
      .then((buf) => {
        if (cancelled) return;
        const midiData = parseMidiBuffer(buf);
        setParsed(midiData);
      })
      .catch((err) => {
        if (cancelled) return;
        setError(err instanceof Error ? err.message : "Failed to parse generated MIDI.");
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });

    return () => {
      cancelled = true;
      stopPlayback(true);
      if (audioCtxRef.current) {
        void audioCtxRef.current.close();
        audioCtxRef.current = null;
      }
    };
  }, [midiUrl]);

  const startFromOffset = async (offsetS: number) => {
    if (!parsed || parsed.notes.length === 0) return;

    const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
    if (!audioCtxRef.current) {
      audioCtxRef.current = new AudioCtx();
    }
    const ctx = audioCtxRef.current;
    if (ctx.state === "suspended") {
      await ctx.resume();
    }

    stopPlayback(false);
    offsetRef.current = offsetS;
    const baseCtxTime = ctx.currentTime + 0.04;
    startWallRef.current = performance.now() - offsetS * 1000;

    const masterGain = ctx.createGain();
    masterGain.gain.value = 0.55;
    masterGain.connect(ctx.destination);

    const nodes: Array<{ stop: () => void }> = [];

    for (const note of parsed.notes) {
      if (note.endS <= offsetS) continue;

      const relStart = Math.max(0, note.startS - offsetS);
      const relEnd = Math.max(relStart + 0.05, note.endS - offsetS);
      const when = baseCtxTime + relStart;
      const stopWhen = baseCtxTime + relEnd;

      const osc = ctx.createOscillator();
      const filter = ctx.createBiquadFilter();
      const env = ctx.createGain();

      osc.type = note.isBass ? "triangle" : "sine";
      osc.frequency.setValueAtTime(midiToFrequency(note.midi), when);

      filter.type = "lowpass";
      filter.frequency.setValueAtTime(note.isBass ? 420 : 1800, when);

      const amp = ((note.velocity || 64) / 127) * (note.isBass ? 0.36 : 0.16);
      env.gain.setValueAtTime(0.0001, when);
      env.gain.linearRampToValueAtTime(amp, when + 0.025);
      env.gain.exponentialRampToValueAtTime(Math.max(0.0005, amp * 0.65), Math.max(when + 0.04, stopWhen - 0.05));
      env.gain.linearRampToValueAtTime(0.0001, stopWhen + 0.03);

      osc.connect(filter);
      filter.connect(env);
      env.connect(masterGain);

      osc.start(when);
      osc.stop(stopWhen + 0.04);
      nodes.push(osc);
    }

    activeNodesRef.current = nodes;
    setIsPlaying(true);

    const tick = () => {
      const elapsed = (performance.now() - startWallRef.current) / 1000;
      if (elapsed >= parsed.durationS) {
        stopPlayback(true);
        return;
      }
      offsetRef.current = elapsed;
      setCurrentTime(elapsed);
      rafRef.current = requestAnimationFrame(tick);
    };
    rafRef.current = requestAnimationFrame(tick);
  };

  const handleTogglePlay = () => {
    if (isPlaying) {
      const pausedAt = offsetRef.current;
      stopPlayback(false);
      offsetRef.current = pausedAt;
      setCurrentTime(pausedAt);
    } else {
      void startFromOffset(offsetRef.current);
    }
  };

  if (loading) {
    return (
      <div className="flex items-center gap-2 py-2 text-xs text-slate-400">
        <Loader2 className="h-4 w-4 animate-spin text-violet-400" />
        <span>Parsing generated MIDI accompaniment...</span>
      </div>
    );
  }

  if (error || !parsed) {
    return (
      <p className="text-xs text-rose-300">
        {error || "MIDI accompaniment could not be loaded."}
      </p>
    );
  }

  const pct = parsed.durationS > 0 ? Math.min(100, (currentTime / parsed.durationS) * 100) : 0;

  return (
    <div className="space-y-3">
      <div className="flex items-center gap-2.5">
        <button
          type="button"
          onClick={handleTogglePlay}
          className="flex h-9 w-9 shrink-0 items-center justify-center rounded-full bg-violet-600 text-white transition hover:bg-violet-500"
          aria-label={isPlaying ? "Pause generated MIDI" : "Play generated MIDI"}
        >
          {isPlaying ? <Pause className="h-4 w-4" /> : <Play className="ml-0.5 h-4 w-4" />}
        </button>

        <button
          type="button"
          onClick={() => stopPlayback(true)}
          className="flex h-9 w-9 shrink-0 items-center justify-center rounded-full border border-white/10 bg-white/[0.04] text-slate-300 transition hover:border-violet-400/40 hover:text-white"
          aria-label="Stop generated MIDI"
        >
          <Square className="h-3.5 w-3.5" />
        </button>

        <div className="flex-1">
          <div
            role="slider"
            tabIndex={0}
            aria-label="MIDI playback position"
            aria-valuemin={0}
            aria-valuemax={Math.round(parsed.durationS)}
            aria-valuenow={Math.round(currentTime)}
            onKeyDown={(e) => {
              if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
              e.preventDefault();
              const delta = e.key === "ArrowRight" ? 2 : -2;
              const target = Math.min(parsed.durationS, Math.max(0, currentTime + delta));
              if (isPlaying) {
                void startFromOffset(target);
              } else {
                offsetRef.current = target;
                setCurrentTime(target);
              }
            }}
            onClick={(e) => {
              const rect = e.currentTarget.getBoundingClientRect();
              const ratio = Math.min(1, Math.max(0, (e.clientX - rect.left) / rect.width));
              const target = ratio * parsed.durationS;
              if (isPlaying) {
                void startFromOffset(target);
              } else {
                offsetRef.current = target;
                setCurrentTime(target);
              }
            }}
            className="h-2 w-full cursor-pointer overflow-hidden rounded-full bg-white/10"
          >
            <div
              className="h-full rounded-full bg-gradient-to-r from-violet-400 to-fuchsia-400"
              style={{ width: `${pct}%` }}
            />
          </div>
          <div className="mt-1 flex justify-between font-mono text-[11px] text-slate-400">
            <span>{formatTime(currentTime)}</span>
            <span>{formatTime(parsed.durationS)}</span>
          </div>
        </div>
      </div>

      <div className="flex flex-wrap items-center gap-2 text-[11px] text-slate-400">
        <span className="inline-flex items-center gap-1 rounded-md bg-white/[0.04] px-2 py-0.5">
          <Piano className="h-3 w-3 text-violet-300" />
          Piano: {parsed.pianoNotesCount} notes
        </span>
        <span className="inline-flex items-center gap-1 rounded-md bg-white/[0.04] px-2 py-0.5">
          Bass: {parsed.bassNotesCount} notes
        </span>
        <span className="text-slate-500">Web Audio MIDI Synth</span>
      </div>
    </div>
  );
}
