export interface ApiErrorDetail {
  code: string;
  message: string;
  details?: unknown;
  request_id?: string | null;
  timestamp: number;
}

export interface ApiErrorEnvelope {
  error: ApiErrorDetail;
}

export interface HealthResponse {
  status: string;
  timestamp: number;
  version: string;
}

export interface VersionedHealthResponse {
  status: string;
  api_version: string;
  timestamp: number;
  environment: string;
}

export interface SubsystemStatus {
  name: string;
  status: string;
  details?: Record<string, unknown> | null;
}

export interface BackendStatusResponse {
  app_name: string;
  app_version: string;
  environment: string;
  api_version: string;
  completed_phases: string[];
  subsystems: Record<string, SubsystemStatus>;
  uptime_seconds: number;
  timestamp: number;
}
