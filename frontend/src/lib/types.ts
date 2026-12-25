export type UserRole = 'admin' | 'operator' | 'viewer';

export type ModelName = 'convnext_tiny' | 'convnext_small' | 'swin_tiny' | 'swin_small';

export type XAIMethod =
  | 'gradcam'
  | 'gradcam_plus_plus'
  | 'saliency'
  | 'integrated_gradients'
  | 'occlusion';

export type TrainingStatus =
  | 'CREATED'
  | 'QUEUED'
  | 'STARTING'
  | 'RUNNING'
  | 'STOPPING'
  | 'STOPPED'
  | 'COMPLETED'
  | 'FAILED'
  | 'CANCELLED'
  | 'INTERRUPTED';

export interface UserPublic {
  user_id: string;
  username: string;
  email: string | null;
  role: UserRole;
  is_active: boolean;
  created_at: string | null;
  last_login_at: string | null;
}

export interface TokenResponse {
  access_token: string;
  refresh_token: string;
  token_type: string;
  expires_in: number;
  user: UserPublic;
}

export interface APIErrorPayload {
  error_code: string;
  message: string;
  request_id?: string | null;
}

export interface HealthResponse {
  status: string;
  python: string;
  platform: string;
  database: {
    healthy: boolean;
    role: string;
    latency_ms: number | null;
    database: string | null;
    user: string | null;
    schema: string | null;
    server_version: string | null;
    pool?: {
      size: number;
      checkedin: number;
      checkedout: number;
      overflow: number;
    } | null;
    error: string | null;
  };
  gpu_coordinator: GPUCoordinatorStatus;
  cache: CacheStats;
}

export interface GPUCoordinatorStatus {
  busy: boolean;
  in_process_busy: boolean;
  waiting: number;
  max_queue_size: number;
  rejecting_new: boolean;
  external_owner: string | null;
  owner: {
    owner_kind: string;
    owner_id: string;
    acquired_at: string;
  } | null;
}

export interface CacheStats {
  hits: number;
  misses: number;
  evictions: number;
  resident: number;
  active_leases: number;
}

export interface GPUStatusResponse {
  coordinator: GPUCoordinatorStatus;
  cache: CacheStats;
  cuda: {
    available: boolean;
    device_name?: string;
    free_vram_mib?: number;
    total_vram_mib?: number;
    allocated_mib?: number;
    reserved_mib?: number;
  };
}

export interface ModelSummary {
  model_name: ModelName;
  supported_devices: string[];
  discovered_experiments: number;
  ready_experiments: number;
  ready: boolean;
  latest_ready_experiment: string | null;
}

export interface ExperimentRow {
  experiment_id: string;
  model_name: ModelName;
  status?: string;
  training_status?: string;
  inference_ready?: boolean;
  training_finished?: boolean;
  finished?: boolean;
  completed_epochs?: number;
  scheduled_epochs?: number;
  epochs_completed?: number;
  best_epoch?: number;
  best_accuracy?: number;
  best_checkpoint_exists?: boolean;
  latest_checkpoint_exists?: boolean;
  [key: string]: unknown;
}

export interface TopKItem {
  class_index: number;
  class_name: string;
  superclass: string;
  probability: number;
}

export interface PredictionRecord {
  prediction_id?: string;
  created_at?: string;
  model_name: string;
  experiment_id: string;
  predicted_class_index: number;
  predicted_class_name?: string;
  superclass?: string;
  confidence: number;
  top_k?: TopKItem[];
  prediction_margin?: number;
  entropy?: number;
  normalized_entropy?: number;
  confidence_category?: string;
  forward_latency_ms?: number;
  device?: string;
  precision?: string;
  checkpoint?: string;
  latency_scope?: string;
  image?: {
    format?: string;
    image_size?: number;
    original_width?: number;
    original_height?: number;
    encoded_bytes?: number;
  };
}

export interface ExplanationRecord {
  explanation_id: string;
  prediction_id: string | null;
  created_at: string;
  model_name: string;
  experiment_id: string;
  device: string;
  method: XAIMethod;
  target_class: number;
  target_class_name: string;
  predicted_class_index: number;
  predicted_class_name: string;
  confidence: number;
  target_layer: string | null;
  latency_ms: number;
  peak_vram_mib: number | null;
  method_parameters: Record<string, unknown>;
  quality_metrics: {
    deletion_auc?: number;
    insertion_auc?: number;
    convergence_delta?: number;
    deletion_curve?: number[];
    insertion_curve?: number[];
    baseline?: string;
    steps?: number;
    degenerate_map?: boolean;
  } | null;
  artifacts: Record<string, string>;
  persisted?: boolean;
}

export interface TrainingJob {
  job_id: string;
  idempotency_key: string | null;
  requested_by: string | null;
  model_name: ModelName;
  experiment_id: string | null;
  profile: string;
  status: TrainingStatus;
  priority: number;
  is_smoke_test: boolean;
  config_snapshot: Record<string, unknown>;
  stop_requested_at: string | null;
  stop_reason: string | null;
  started_at: string | null;
  completed_at: string | null;
  terminated_reason: string | null;
  error_message: string | null;
  version: number;
  created_at: string;
  updated_at: string;
}

export interface TrainingAttempt {
  attempt_id: string;
  job_id: string;
  attempt_number: number;
  worker_id: string;
  pid: number | null;
  status: string;
  checkpoint_path: string | null;
  log_path: string | null;
  exit_code: number | null;
  failure_reason: string | null;
  heartbeat_at: string | null;
  started_at: string;
  ended_at: string | null;
}

export interface TrainingEvent {
  seq: number;
  job_id: string;
  attempt_id: string | null;
  event_type: string;
  payload: Record<string, unknown>;
  created_at: string;
}

export interface CheckpointInfo {
  checkpoint_name: string;
  role: 'best' | 'latest';
  exists: boolean;
  size_bytes: number;
  modified_ns: number;
  downloadable: boolean;
}

export interface Paginated<T> {
  total: number;
  returned: number;
  limit: number;
  offset: number;
  items: T[];
}

export interface WSEnvelope {
  seq?: number;
  channel?: string;
  event_type: string;
  timestamp?: string;
  payload?: Record<string, unknown>;
  job?: TrainingJob | null;
  status?: GPUCoordinatorStatus;
}
