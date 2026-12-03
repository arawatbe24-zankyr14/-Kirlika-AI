import { Sparkles } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import {
  ApiClientError,
  fetchHealth,
  fetchJobStatus,
  submitAccompaniment,
} from "./api/kirlikaClient";
import { AboutKirlika } from "./components/AboutKirlika";
import { Navbar } from "./components/Navbar";
import { PipelineArchitecture } from "./components/PipelineArchitecture";
import { PreviousExperimentResults } from "./components/PreviousExperimentResults";
import { ProcessingStatus } from "./components/ProcessingStatus";
import { ResultsDashboard } from "./components/ResultsDashboard";
import { UploadStudio } from "./components/UploadStudio";
import type {
  AccompanimentFormOptions,
  HealthResponse,
  JobResponse,
} from "./types/kirlika";

const ALLOWED_EXT_RE = /\.(wav|mp3|ogg)$/i;

const DEFAULT_OPTIONS: AccompanimentFormOptions = {
  manualKey: "",
  manualBpm: "",
  beatsPerBar: 4,
  barsPerChord: 1,
  useNoiseReduction: false,
  noiseReductionStrength: 0.65,
  voiceGain: 0.92,
  accompanimentGain: 0.22,
};

export default function App() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);
  const [checkingHealth, setCheckingHealth] = useState(false);

  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [fileDurationS, setFileDurationS] = useState<number | null>(null);
  const [fileError, setFileError] = useState<string | null>(null);

  const [options, setOptions] = useState<AccompanimentFormOptions>(DEFAULT_OPTIONS);
  const [job, setJob] = useState<JobResponse | null>(null);
  const [submitError, setSubmitError] = useState<string | null>(null);
  const [isSubmitting, setIsSubmitting] = useState(false);

  const pollTimerRef = useRef<number | null>(null);

  const stopPolling = useCallback(() => {
    if (pollTimerRef.current !== null) {
      window.clearInterval(pollTimerRef.current);
      pollTimerRef.current = null;
    }
  }, []);

  const refreshHealth = useCallback(async () => {
    setCheckingHealth(true);
    try {
      const data = await fetchHealth();
      setHealth(data);
      setHealthError(null);
    } catch (err) {
      setHealth(null);
      setHealthError(
        err instanceof Error ? err.message : "Backend health check failed.",
      );
    } finally {
      setCheckingHealth(false);
    }
  }, []);

  useEffect(() => {
    void refreshHealth();
    return () => stopPolling();
  }, [refreshHealth, stopPolling]);

  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl);
    };
  }, [previewUrl]);

  const handleSelectFile = (file: File | null) => {
    stopPolling();
    setSubmitError(null);
    setJob(null);

    if (previewUrl) {
      URL.revokeObjectURL(previewUrl);
      setPreviewUrl(null);
    }
    setFileDurationS(null);

    if (!file) {
      setSelectedFile(null);
      setFileError(null);
      return;
    }

    if (!ALLOWED_EXT_RE.test(file.name)) {
      setSelectedFile(null);
      setFileError("Unsupported file format. Please select a .wav, .mp3, or .ogg audio file.");
      return;
    }

    if (file.size === 0) {
      setSelectedFile(null);
      setFileError("The selected audio file is empty.");
      return;
    }

    setFileError(null);
    setSelectedFile(file);
    setPreviewUrl(URL.createObjectURL(file));
  };

  const handleGenerate = async () => {
    if (!selectedFile || fileError) return;
    stopPolling();
    setSubmitError(null);
    setJob(null);
    setIsSubmitting(true);

    try {
      const initialJob = await submitAccompaniment(selectedFile, options);
      setJob(initialJob);

      if (initialJob.status === "completed" || initialJob.status === "failed") {
        setIsSubmitting(false);
        return;
      }

      pollTimerRef.current = window.setInterval(async () => {
        try {
          const latest = await fetchJobStatus(initialJob.job_id);
          setJob(latest);
          if (latest.status === "completed" || latest.status === "failed") {
            stopPolling();
            setIsSubmitting(false);
          }
        } catch (pollErr) {
          stopPolling();
          setIsSubmitting(false);
          setSubmitError(
            pollErr instanceof Error
              ? pollErr.message
              : "Failed while polling job status.",
          );
        }
      }, 1000);
    } catch (err) {
      setIsSubmitting(false);
      if (err instanceof ApiClientError && err.isNetworkError) {
        void refreshHealth();
      }
      setSubmitError(
        err instanceof Error ? err.message : "Failed to submit audio for processing.",
      );
    }
  };

  const isProcessing =
    isSubmitting ||
    Boolean(
      job &&
        job.status !== "completed" &&
        job.status !== "failed",
    );

  return (
    <div id="top" className="min-h-screen text-slate-100">
      <Navbar
        health={health}
        healthError={healthError}
        checkingHealth={checkingHealth}
        onRefreshHealth={() => void refreshHealth()}
      />

      <main className="mx-auto max-w-6xl space-y-10 px-4 py-10 sm:px-6 sm:py-14">
        {/* Hero */}
        <section className="relative text-center">
          <div className="mx-auto inline-flex items-center gap-2 rounded-full border border-violet-400/30 bg-violet-500/10 px-4 py-1.5 text-xs font-medium text-violet-200 shadow-[0_0_25px_rgba(139,92,246,0.2)]">
            <Sparkles className="h-3.5 w-3.5 text-violet-300" />
            <span>Melody-Aware AI Accompaniment · V3.2</span>
          </div>

          <h1 className="mx-auto mt-5 max-w-3xl bg-gradient-to-b from-white via-white to-violet-200 bg-clip-text text-4xl font-extrabold tracking-tight text-transparent sm:text-6xl">
            Your Voice. Your Music.
          </h1>

          <p className="mx-auto mt-4 max-w-2xl text-sm leading-relaxed text-slate-300 sm:text-base">
            Upload an unaccompanied vocal recording. Kirlika extracts consensus pitch from
            three neural trackers, estimates tonal center and tempo, selects voice-led
            harmonies, and renders a studio piano-and-bass backing track.
          </p>
        </section>

        {/* Upload & Controls */}
        <UploadStudio
          selectedFile={selectedFile}
          previewUrl={previewUrl}
          fileDurationS={fileDurationS}
          fileError={fileError}
          options={options}
          isProcessing={isProcessing}
          health={health}
          healthError={healthError}
          onSelectFile={handleSelectFile}
          onDurationLoaded={(dur) => setFileDurationS(dur)}
          onChangeOptions={setOptions}
          onGenerate={() => void handleGenerate()}
        />

        {/* Real-time Processing Status */}
        <ProcessingStatus job={job} submitError={submitError} />

        {/* Real Results & Players */}
        <ResultsDashboard job={job} localPreviewUrl={previewUrl} />

        {/* Archived Notebook Experiment Results */}
        <PreviousExperimentResults />

        {/* Pipeline Explanation */}
        <PipelineArchitecture />

        {/* About Kirlika Methodology */}
        <AboutKirlika />
      </main>

      <footer className="border-t border-white/[0.06] py-6 text-center text-xs text-slate-500">
        Kirlika V3.2 · Vocal Melody Extraction &amp; Harmonic Accompaniment Studio
      </footer>
    </div>
  );
}
