import { apiRequest } from '@/lib/apiClient';
import type {
  CheckpointInfo,
  ExplanationRecord,
  ExperimentRow,
  GPUStatusResponse,
  HealthResponse,
  ModelSummary,
  Paginated,
  PredictionRecord,
  TokenResponse,
  TrainingAttempt,
  TrainingEvent,
  TrainingJob,
  UserPublic,
} from '@/lib/types';

export const titanApi = {
  // Health & GPU
  health: () => apiRequest<HealthResponse>('/api/v1/health', { skipAuth: true }),
  gpuStatus: () => apiRequest<GPUStatusResponse>('/api/v1/gpu/status'),

  // Auth
  login: (username: string, password: string) =>
    apiRequest<TokenResponse>('/api/v1/auth/login', {
      method: 'POST',
      body: { username, password },
      skipAuth: true,
    }),
  logout: () => apiRequest<{ status: string; revoked: boolean }>('/api/v1/auth/logout', { method: 'POST', body: {} }),
  me: () => apiRequest<UserPublic>('/api/v1/auth/me'),

  // Models & Experiments
  listModels: () => apiRequest<{ models: ModelSummary[] }>('/api/v1/models'),
  getModel: (name: string) => apiRequest<{ model_name: string; experiments: ExperimentRow[] }>(`/api/v1/models/${encodeURIComponent(name)}`),
  listExperiments: (params?: { model_name?: string; ready_only?: boolean }) => {
    const q = new URLSearchParams();
    if (params?.model_name) q.set('model_name', params.model_name);
    if (params?.ready_only) q.set('ready_only', 'true');
    const qs = q.toString();
    return apiRequest<{ total: number; experiments: ExperimentRow[] }>(`/api/v1/experiments${qs ? `?${qs}` : ''}`);
  },
  getExperiment: (id: string) => apiRequest<ExperimentRow>(`/api/v1/experiments/${encodeURIComponent(id)}`),
  experimentMetrics: (id: string) =>
    apiRequest<{ experiment_id: string; metric_source: string; summary: Record<string, unknown> | null; history: unknown }>(
      `/api/v1/experiments/${encodeURIComponent(id)}/metrics`,
    ),
  experimentEvaluation: (id: string) =>
    apiRequest<{ experiment_id: string; metric_source: string; run_id: string; reports: Record<string, unknown> }>(
      `/api/v1/experiments/${encodeURIComponent(id)}/evaluation`,
    ),
  comparisons: () => apiRequest<{ comparisons: Array<{ comparison_id: string; summary: Record<string, unknown> | null }> }>('/api/v1/evaluation/comparisons'),
  benchmarks: () =>
    apiRequest<{
      inference_verification: Record<string, unknown> | null;
      xai_verification: Record<string, unknown> | null;
      engineering_audit: Record<string, unknown> | null;
    }>('/api/v1/benchmarks'),

  // Inference
  predict: (form: FormData, signal?: AbortSignal) =>
    apiRequest<{ inference_succeeded: boolean; persisted: boolean; persistence_error: string | null; result: PredictionRecord }>(
      '/api/v1/inference/predict',
      { method: 'POST', body: form, signal },
    ),
  predictBatch: (form: FormData, signal?: AbortSignal) =>
    apiRequest<{ inference_succeeded: boolean; persisted: boolean; persistence_error: string | null; result: { predictions: PredictionRecord[]; samples: number } }>(
      '/api/v1/inference/batch',
      { method: 'POST', body: form, signal },
    ),

  // Explainability
  explain: (form: FormData, signal?: AbortSignal) =>
    apiRequest<ExplanationRecord>('/api/v1/explainability/explain', { method: 'POST', body: form, signal }),
  compareExplanations: (form: FormData, signal?: AbortSignal) =>
    apiRequest<Record<string, unknown>>('/api/v1/explainability/compare', { method: 'POST', body: form, signal }),

  // History
  listPredictions: (params: { model_name?: string; experiment_id?: string; confidence_category?: string; limit?: number; offset?: number }) => {
    const q = new URLSearchParams();
    Object.entries(params).forEach(([k, v]) => {
      if (v !== undefined && v !== '') q.set(k, String(v));
    });
    return apiRequest<Paginated<PredictionRecord>>(`/api/v1/predictions?${q.toString()}`);
  },
  listExplanations: (params: { model_name?: string; experiment_id?: string; method?: string; limit?: number; offset?: number }) => {
    const q = new URLSearchParams();
    Object.entries(params).forEach(([k, v]) => {
      if (v !== undefined && v !== '') q.set(k, String(v));
    });
    return apiRequest<Paginated<ExplanationRecord>>(`/api/v1/explanations?${q.toString()}`);
  },

  // Training
  trainingProfiles: () => apiRequest<{ profiles: string[]; models: string[]; devices: string[] }>('/api/v1/training/profiles'),
  trainingQueue: () => apiRequest<{ total: number; items: TrainingJob[] }>('/api/v1/training/queue'),
  listJobs: (params?: { status?: string; limit?: number; offset?: number }) => {
    const q = new URLSearchParams();
    if (params?.status) q.set('status', params.status);
    if (params?.limit) q.set('limit', String(params.limit));
    if (params?.offset) q.set('offset', String(params.offset));
    const qs = q.toString();
    return apiRequest<{ total: number; items: TrainingJob[] }>(`/api/v1/training/jobs${qs ? `?${qs}` : ''}`);
  },
  getJob: (id: string) => apiRequest<{ job: TrainingJob; attempts: TrainingAttempt[] }>(`/api/v1/training/jobs/${encodeURIComponent(id)}`),
  createJob: (payload: Record<string, unknown>, idempotencyKey?: string) =>
    apiRequest<{ created: boolean; job: TrainingJob }>('/api/v1/training/jobs', {
      method: 'POST',
      body: payload,
      headers: idempotencyKey ? { 'Idempotency-Key': idempotencyKey } : undefined,
    }),
  stopJob: (id: string, reason = 'user_requested', force = false) =>
    apiRequest<{ job: TrainingJob }>(`/api/v1/training/jobs/${encodeURIComponent(id)}/stop`, {
      method: 'POST',
      body: { reason, force },
    }),
  resumeJob: (id: string) =>
    apiRequest<{ job: TrainingJob }>(`/api/v1/training/jobs/${encodeURIComponent(id)}/resume`, { method: 'POST', body: {} }),
  cancelJob: (id: string) =>
    apiRequest<{ job: TrainingJob }>(`/api/v1/training/jobs/${encodeURIComponent(id)}/cancel`, { method: 'POST', body: {} }),
  jobMetrics: (id: string) =>
    apiRequest<{ job_id: string; experiment_id: string | null; status: string; is_smoke_test: boolean; summary: Record<string, unknown> | null; total_epochs: number; epochs: Array<Record<string, unknown>> }>(
      `/api/v1/training/jobs/${encodeURIComponent(id)}/metrics`,
    ),
  jobCheckpoints: (id: string) =>
    apiRequest<{ job_id: string; experiment_id: string | null; status: string; checkpoints: CheckpointInfo[] }>(
      `/api/v1/training/jobs/${encodeURIComponent(id)}/checkpoints`,
    ),
  jobEvents: (id: string) => apiRequest<{ job_id: string; events: TrainingEvent[] }>(`/api/v1/training/jobs/${encodeURIComponent(id)}/events`),
  jobLogs: (id: string, tail = 200) => apiRequest<{ job_id: string; lines: string[] }>(`/api/v1/training/jobs/${encodeURIComponent(id)}/logs?tail=${tail}`),
};
