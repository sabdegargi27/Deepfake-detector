export interface HealthResponse {
  status: string;
  model_loaded: boolean;
  modalities: string[];
}

export interface PerFaceResult {
  face_id: number;
  prediction: string;
  confidence: number;
}

export interface PredictionResult {
  prediction: string;
  confidence: number;
  gradcam_base64?: string | null;
  error?: string;
  faces_analyzed?: number;
  per_face_results?: PerFaceResult[];
  num_frames_analyzed?: number;
  modality_scores?: Record<string, number>;
  audio_prediction?: string;
  sync_prediction?: string;
  num_segments?: number;
  segment_scores?: number[];
  score?: number;
}

export async function checkHealth(): Promise<HealthResponse> {
  const resp = await fetch('/health', { signal: AbortSignal.timeout(3000) });
  if (!resp.ok) throw new Error(`Health check failed: ${resp.status}`);
  return resp.json();
}

export async function predict(file: File): Promise<PredictionResult> {
  const form = new FormData();
  form.append('file', file);

  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 120_000);

  try {
    const resp = await fetch('/predict', {
      method: 'POST',
      body: form,
      signal: controller.signal,
    });
    if (!resp.ok) {
      const text = await resp.text();
      throw new Error(`API error ${resp.status}: ${text}`);
    }
    return resp.json();
  } finally {
    clearTimeout(timeout);
  }
}
