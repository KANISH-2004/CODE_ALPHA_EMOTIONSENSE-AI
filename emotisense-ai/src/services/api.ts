import type {
  DashboardStats,
  DatasetStats,
  ModelMetricRecord,
  ModelName,
  PredictionRecord,
  PredictionResult,
  TrainingEpochRecord,
} from '../shared/types';

async function handleJson<T>(res: Response): Promise<T> {
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const msg =
      typeof (data as { error?: unknown }).error === 'string'
        ? (data as { error: string }).error
        : `Request failed with status ${res.status}`;
    throw new Error(msg);
  }
  return data as T;
}

export async function fetchHealth(): Promise<{
  status: string;
  loaded_models: ModelName[];
  database: string;
}> {
  const res = await fetch('/api/health');
  return handleJson(res);
}

export async function fetchDashboardStats(): Promise<DashboardStats> {
  const res = await fetch('/api/dashboard-stats');
  return handleJson(res);
}

export async function fetchPredictions(filters?: {
  emotion?: string;
  model_name?: string;
  limit?: number;
}): Promise<{ predictions: PredictionRecord[]; total: number }> {
  const params = new URLSearchParams();
  if (filters?.emotion) params.set('emotion', filters.emotion);
  if (filters?.model_name) params.set('model_name', filters.model_name);
  if (filters?.limit) params.set('limit', String(filters.limit));
  const qs = params.toString();
  const res = await fetch(`/api/predictions${qs ? `?${qs}` : ''}`);
  return handleJson(res);
}

export async function deletePrediction(id: number): Promise<{ deleted: boolean; id: number }> {
  const res = await fetch(`/api/predictions/${id}`, { method: 'DELETE' });
  return handleJson(res);
}

export async function clearPredictions(): Promise<{ deleted: boolean; removed: number }> {
  const res = await fetch('/api/predictions', { method: 'DELETE' });
  return handleJson(res);
}

export async function predictUploadedAudio(
  file: Blob,
  filename: string,
  modelName: ModelName
): Promise<PredictionResult> {
  const form = new FormData();
  form.append('audio', file, filename);
  form.append('model_name', modelName);
  const res = await fetch('/api/predict', { method: 'POST', body: form });
  return handleJson(res);
}

export async function predictDatasetSample(
  samplePath: string,
  modelName: ModelName
): Promise<PredictionResult> {
  const res = await fetch('/api/predict', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ sample_path: samplePath, model_name: modelName }),
  });
  return handleJson(res);
}

export async function predictLiveRecording(
  wavBlob: Blob,
  modelName: ModelName,
  saveAudio = false
): Promise<PredictionResult> {
  const form = new FormData();
  form.append('audio', wavBlob, 'live_recording.wav');
  form.append('model_name', modelName);
  form.append('save_audio', saveAudio ? 'true' : 'false');
  const res = await fetch('/api/predict/live', { method: 'POST', body: form });
  return handleJson(res);
}

export async function fetchModelMetrics(): Promise<{
  metrics: ModelMetricRecord[];
  history: TrainingEpochRecord[];
  loaded_models: ModelName[];
}> {
  const res = await fetch('/api/model-metrics');
  return handleJson(res);
}

export async function triggerModelTraining(
  modelName: ModelName | 'ALL',
  epochs: number
): Promise<{
  status: string;
  trained_models: ModelName[];
  epochs: number;
  best_model: ModelName;
  dataset: string;
  elapsed_ms: number;
  metrics: ModelMetricRecord[];
  history: TrainingEpochRecord[];
}> {
  const res = await fetch('/api/train-model', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ model_name: modelName, epochs }),
  });
  return handleJson(res);
}

export async function fetchDatasetStats(): Promise<DatasetStats> {
  const res = await fetch('/api/dataset-stats');
  return handleJson(res);
}

export async function uploadDatasetFiles(
  files: File[],
  emotionLabel?: string
): Promise<{
  uploaded_count: number;
  accepted: string[];
  rejected: { filename: string; reason: string }[];
  stats: DatasetStats;
}> {
  const form = new FormData();
  for (const f of files) {
    form.append('files', f, f.name);
  }
  if (emotionLabel) {
    form.append('emotion_label', emotionLabel);
  }
  const res = await fetch('/api/dataset/upload', { method: 'POST', body: form });
  return handleJson(res);
}

export function getDatasetSampleAudioUrl(relativePath: string): string {
  return `/api/dataset/sample?path=${encodeURIComponent(relativePath)}`;
}
