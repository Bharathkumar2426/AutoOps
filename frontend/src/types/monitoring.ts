export interface MonitoringIncidentResponse {
  id: string;
  project_id: string | null;
  component: string;
  metric_name: string;
  severity: 'warning' | 'critical' | string;
  status: 'open' | 'resolved' | string;
  title: string;
  description: string;
  observed_value: number | null;
  threshold_value: number | null;
  occurrence_count: number;
  first_seen_at: string;
  last_seen_at: string;
  resolved_at: string | null;
}

export interface MonitoringSnapshotResponse {
  id: string;
  recorded_at: string;
  overall_status: 'healthy' | 'degraded' | 'unhealthy' | string;
  request_count: number;
  error_rate: number;
  p95_latency_ms: number;
  db_ok: boolean;
  db_latency_ms: number | null;
  active_runs: number;
  cpu_percent: number | null;
  memory_percent: number | null;
}

export interface MonitoringOverviewResponse {
  project_id: string;
  overall_status: 'healthy' | 'degraded' | 'unhealthy' | string;
  monitoring_enabled: boolean;
  monitoring_interval_seconds: number;
  dependencies: {
    database_ok: boolean;
    database_latency_ms: number | null;
    pool: Record<string, number>;
    investigation_executor_ok: boolean;
    website_executor_ok: boolean;
  };
  api_metrics: {
    total_requests: number;
    error_5xx_count: number;
    error_4xx_count: number;
    error_rate: number;
    avg_latency_ms: number;
    p50_latency_ms: number;
    p95_latency_ms: number;
    p99_latency_ms: number;
    status_distribution: Record<string, number>;
    slow_requests_count: number;
  };
  resources: {
    cpu_percent: number | null;
    memory_percent: number | null;
    process_memory_mb: number | null;
    source: string;
  };
  executor_activity: {
    active_runs: number;
    investigation_runs: Record<string, number>;
    website_analysis_runs: Record<string, number>;
  };
  open_incidents_count: number;
  incidents: MonitoringIncidentResponse[];
  snapshots: MonitoringSnapshotResponse[];
}
