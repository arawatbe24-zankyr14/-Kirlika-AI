export type JobStatus =
  | "queued"
  | "preprocessing"
  | "extracting_pitch"
  | "analyzing_harmony"
  | "synthesizing_audio"
  | "completed"
  | "failed";

export interface TrackerStatus {
  name: string;
  available: boolean;
  loaded: boolean;
  error?: string | null;
}

export interface HealthResponse {
  status: string;
  app_name: string;
  app_version: string;
  device: string;
  trackers_ready: boolean;
  trackers: TrackerStatus[];
  soundfont_path?: string | null;
  synthesis_mode: string;
  swara_models_required: boolean;
  model_comparison_loaded: boolean;
}

export interface ChordSection {
  segment: number;
  start_s: number;
  end_s: number;
  duration_s: number;
  degree: number;
  chord: string;
  melody_compatibility: number;
}

export interface ArtifactLinks {
  mixed_wav: string;
  midi: string;
  chords_csv: string;
  summary_json: string;
  original_wav?: string | null;
  processed_wav?: string | null;
}

export interface ModelComparisonRow {
  model: string;
  val_accuracy: number;
  val_macro_f1: number;
  test_accuracy: number;
  test_macro_f1: number;
}

export interface ExperimentSummary {
  project: string;
  input_audio: string;
  audio_duration_s: number;
  estimated_bpm: number;
  estimated_key: string;
  key_profile_correlation: number;
  confident_melody_frames: number;
  chord_decision_windows: number;
  merged_chord_sections: number;
  chord_progression: string[];
  synthesis_mode?: string;
  swara_model?: string;
  swara_pseudo_label_test_accuracy?: number | null;
  swara_pseudo_label_test_macro_f1?: number | null;
  model_comparison?: ModelComparisonRow[];
  note?: string;
}

export interface JobResponse {
  job_id: string;
  status: JobStatus;
  stage_message: string;
  progress: number;
  filename: string;
  created_at: string;
  updated_at: string;
  error?: string | null;
  summary?: ExperimentSummary | null;
  chord_progression?: ChordSection[] | null;
  artifacts?: ArtifactLinks | null;
}

export interface AccompanimentFormOptions {
  manualKey: string;
  manualBpm: string;
  beatsPerBar: number;
  barsPerChord: number;
  useNoiseReduction: boolean;
  noiseReductionStrength: number;
  voiceGain: number;
  accompanimentGain: number;
}
