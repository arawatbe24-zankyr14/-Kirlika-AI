import type {
  AccompanimentFormOptions,
  HealthResponse,
  JobResponse,
} from "../types/kirlika";

const API_BASE = (import.meta.env.VITE_API_BASE_URL as string | undefined)?.replace(/\/+$/, "") || "";

export class ApiClientError extends Error {
  statusCode?: number;
  isNetworkError: boolean;

  constructor(message: string, statusCode?: number, isNetworkError = false) {
    super(message);
    this.name = "ApiClientError";
    this.statusCode = statusCode;
    this.isNetworkError = isNetworkError;
  }
}

export function resolveArtifactUrl(relativeOrAbsolutePath: string): string {
  if (/^https?:\/\//i.test(relativeOrAbsolutePath)) {
    return relativeOrAbsolutePath;
  }
  return `${API_BASE}${relativeOrAbsolutePath}`;
}

async function parseErrorDetail(response: Response): Promise<string> {
  try {
    const data = (await response.json()) as { detail?: unknown; message?: unknown };
    if (typeof data.detail === "string" && data.detail.trim()) {
      return data.detail;
    }
    if (typeof data.message === "string" && data.message.trim()) {
      return data.message;
    }
  } catch {
    // Ignore JSON parse failure and fall back to status text
  }
  return `Request failed with HTTP ${response.status} ${response.statusText}`.trim();
}

export async function fetchHealth(signal?: AbortSignal): Promise<HealthResponse> {
  let response: Response;
  try {
    response = await fetch(`${API_BASE}/health`, {
      method: "GET",
      signal,
    });
  } catch (err) {
    throw new ApiClientError(
      err instanceof Error
        ? `Unable to reach Kirlika FastAPI server: ${err.message}`
        : "Unable to reach Kirlika FastAPI server.",
      undefined,
      true,
    );
  }

  if (!response.ok) {
    throw new ApiClientError(await parseErrorDetail(response), response.status);
  }
  return (await response.json()) as HealthResponse;
}

export async function submitAccompaniment(
  file: File,
  options: AccompanimentFormOptions,
): Promise<JobResponse> {
  const formData = new FormData();
  formData.append("file", file);

  if (options.manualKey.trim()) {
    formData.append("manual_key", options.manualKey.trim());
  }
  if (options.manualBpm.trim()) {
    formData.append("manual_bpm", options.manualBpm.trim());
  }
  formData.append("beats_per_bar", String(options.beatsPerBar));
  formData.append("bars_per_chord", String(options.barsPerChord));
  formData.append("use_noise_reduction", String(options.useNoiseReduction));
  formData.append("noise_reduction_strength", String(options.noiseReductionStrength));
  formData.append("voice_gain", String(options.voiceGain));
  formData.append("accompaniment_gain", String(options.accompanimentGain));
  formData.append("wait", "false");

  let response: Response;
  try {
    response = await fetch(`${API_BASE}/v1/accompaniment`, {
      method: "POST",
      body: formData,
    });
  } catch (err) {
    throw new ApiClientError(
      err instanceof Error
        ? `Unable to connect to Kirlika FastAPI server: ${err.message}`
        : "Unable to connect to Kirlika FastAPI server.",
      undefined,
      true,
    );
  }

  if (!response.ok) {
    throw new ApiClientError(await parseErrorDetail(response), response.status);
  }
  return (await response.json()) as JobResponse;
}

export async function fetchJobStatus(jobId: string, signal?: AbortSignal): Promise<JobResponse> {
  let response: Response;
  try {
    response = await fetch(`${API_BASE}/v1/jobs/${encodeURIComponent(jobId)}`, {
      method: "GET",
      signal,
    });
  } catch (err) {
    throw new ApiClientError(
      err instanceof Error
        ? `Lost connection while polling job status: ${err.message}`
        : "Lost connection while polling job status.",
      undefined,
      true,
    );
  }

  if (!response.ok) {
    throw new ApiClientError(await parseErrorDetail(response), response.status);
  }
  return (await response.json()) as JobResponse;
}
