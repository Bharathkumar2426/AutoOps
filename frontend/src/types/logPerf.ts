export interface LogEntryResponse {
  id: string;
  project_id: string;
  source_name: string;
  source_type: string;
  occurred_at: string;
  ingested_at: string;
  severity: string;
  service_name: string;
  request_id: string | null;
  category: string;
  signature_hash: string;
  normalized_signature: string;
  message: string;
  exception_type: string | null;
  confidence: number;
}

export interface LogErrorGroup {
  signature_hash: string;
  normalized_signature: string;
  severity: string;
  category: string;
  exception_type: string | null;
  count: number;
  first_seen_at: string;
  last_seen_at: string;
  sample_message: string;
  request_ids: string[];
  confirmed_observation: string;
  inferred_hypothesis: string;
  confidence: number;
}

export interface LogAnomalyItem {
  anomaly_type: string;
  severity: string;
  title: string;
  evidence: string;
  confidence: number;
}

export interface PerformanceTestRunResponse {
  id: string;
  project_id: string;
  website_id: string | null;
  target_url: string;
  target_type: string;
  status: 'queued' | 'running' | 'completed' | 'failed';
  total_requests: number;
  concurrency: number;
  timeout_seconds: number;
  max_duration_seconds: number;
  completed_requests: number;
  failed_requests: number;
  error_rate: number;
  throughput_rps: number;
  avg_latency_ms: number;
  p50_latency_ms: number;
  p95_latency_ms: number;
  p99_latency_ms: number;
  findings: Array<{ severity: string; observation: string; recommendation: string }>;
  error_message: string | null;
  created_at: string;
}

export interface PerformanceAnalysisResponse {
  project_id: string;
  api_performance: {
    total_requests: number;
    error_rate: number;
    throughput_rps: number;
    avg_latency_ms: number;
    p50_latency_ms: number;
    p95_latency_ms: number;
    p99_latency_ms: number;
    slow_endpoints: Array<{
      endpoint: string;
      count: number;
      error_5xx: number;
      avg_latency_ms: number;
      p95_latency_ms: number;
    }>;
  };
  database_performance: {
    database_ok: boolean;
    readiness_latency_ms: number | null;
    query_timings_status: string;
  };
  background_task_performance: {
    investigation_runs_sampled: number;
    investigation_failed: number;
    investigation_avg_duration_ms: number | null;
    website_runs_sampled: number;
    website_failed: number;
    website_avg_duration_ms: number | null;
  };
  bottleneck_findings: Array<{
    component: string;
    severity: string;
    observation: string;
    impact: string;
    recommendation: string;
    confidence: number;
  }>;
}
