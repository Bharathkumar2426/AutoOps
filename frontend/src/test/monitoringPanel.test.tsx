import { describe, expect, it, vi, beforeEach } from 'vitest';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { MonitoringPanel } from '@/features/projects/MonitoringPanel';
import { monitoringService } from '@/services/monitoringService';
import type { MonitoringOverviewResponse } from '@/types/monitoring';

vi.mock('@/services/monitoringService', () => ({
  monitoringService: {
    getProjectOverview: vi.fn(),
    evaluateNow: vi.fn(),
  },
}));

const sampleOverview: MonitoringOverviewResponse = {
  project_id: 'proj-1',
  overall_status: 'degraded',
  monitoring_enabled: true,
  monitoring_interval_seconds: 30,
  dependencies: {
    database_ok: true,
    database_latency_ms: 2.4,
    pool: { size: 5 },
    investigation_executor_ok: true,
    website_executor_ok: true,
  },
  api_metrics: {
    total_requests: 42,
    error_5xx_count: 5,
    error_4xx_count: 2,
    error_rate: 0.119,
    avg_latency_ms: 48.2,
    p50_latency_ms: 35.0,
    p95_latency_ms: 190.5,
    p99_latency_ms: 240.0,
    status_distribution: { '2xx': 35, '3xx': 0, '4xx': 2, '5xx': 5 },
    slow_requests_count: 1,
  },
  resources: {
    cpu_percent: null,
    memory_percent: null,
    process_memory_mb: null,
    source: 'unavailable',
  },
  executor_activity: {
    active_runs: 1,
    investigation_runs: { completed: 3, running: 1 },
    website_analysis_runs: { completed: 1 },
  },
  open_incidents_count: 1,
  incidents: [
    {
      id: 'inc-1',
      project_id: null,
      component: 'api',
      metric_name: 'error_rate',
      severity: 'warning',
      status: 'open',
      title: 'Elevated API 5xx error rate',
      description: 'API 5xx error rate 11.90% exceeded threshold 10.00%.',
      observed_value: 0.119,
      threshold_value: 0.1,
      occurrence_count: 2,
      first_seen_at: '2026-12-11T10:00:00Z',
      last_seen_at: '2026-12-11T10:01:00Z',
      resolved_at: null,
    },
  ],
  snapshots: [
    {
      id: 'snap-1',
      recorded_at: '2026-12-11T10:01:00Z',
      overall_status: 'degraded',
      request_count: 42,
      error_rate: 0.119,
      p95_latency_ms: 190.5,
      db_ok: true,
      db_latency_ms: 2.4,
      active_runs: 1,
      cpu_percent: null,
      memory_percent: null,
    },
  ],
};

function renderPanel() {
  const qc = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  return render(
    <QueryClientProvider client={qc}>
      <MonitoringPanel projectId="proj-1" />
    </QueryClientProvider>,
  );
}

describe('MonitoringPanel (Phase 13.3)', () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it('renders health, metrics, unavailable resources, incidents, and triggers health check', async () => {
    vi.mocked(monitoringService.getProjectOverview).mockResolvedValue(sampleOverview);
    vi.mocked(monitoringService.evaluateNow).mockResolvedValue({
      evaluated: true,
      overall_status: 'degraded',
    });

    renderPanel();

    expect(await screen.findByText(/elevated api 5xx error rate/i)).toBeInTheDocument();
    expect(screen.getByText('DEGRADED')).toBeInTheDocument();
    expect(screen.getByText(/db ok \(2\.4ms\)/i)).toBeInTheDocument();
    expect(screen.getByText(/unavailable \/ unavailable/i)).toBeInTheDocument();
    expect(screen.getByText(/occurrences: 2/i)).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: /run health check/i }));
    await waitFor(() => expect(monitoringService.evaluateNow).toHaveBeenCalledWith('proj-1'));
  });

  it('renders error state when overview request fails', async () => {
    vi.mocked(monitoringService.getProjectOverview).mockRejectedValue(
      new Error('Monitoring endpoint unavailable'),
    );

    renderPanel();

    expect(await screen.findByText(/monitoring endpoint unavailable/i)).toBeInTheDocument();
  });
});
