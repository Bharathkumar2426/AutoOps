import { describe, expect, it, vi, beforeEach } from 'vitest';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { LogPerfPanel } from '@/features/projects/LogPerfPanel';
import { logPerfService } from '@/services/logPerfService';

vi.mock('@/services/logPerfService', () => ({
  logPerfService: {
    searchLogs: vi.fn(),
    getErrorGroups: vi.fn(),
    getAnomalies: vi.fn(),
    getPerformanceAnalysis: vi.fn(),
    listPerformanceTests: vi.fn(),
    ingestLogs: vi.fn(),
    startPerformanceTest: vi.fn(),
  },
}));

function renderPanel() {
  const qc = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  return render(
    <QueryClientProvider client={qc}>
      <LogPerfPanel projectId="proj-1" />
    </QueryClientProvider>,
  );
}

describe('LogPerfPanel (Phase 13.4)', () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it('renders empty states, ingests logs, and triggers performance test', async () => {
    vi.mocked(logPerfService.searchLogs).mockResolvedValue({ total: 0, items: [] });
    vi.mocked(logPerfService.getErrorGroups).mockResolvedValue([]);
    vi.mocked(logPerfService.getAnomalies).mockResolvedValue({
      total_logs_analyzed: 0,
      error_count: 0,
      anomalies: [],
    });
    vi.mocked(logPerfService.getPerformanceAnalysis).mockResolvedValue({
      project_id: 'proj-1',
      api_performance: {
        total_requests: 12,
        error_rate: 0,
        throughput_rps: 2.5,
        avg_latency_ms: 15,
        p50_latency_ms: 12,
        p95_latency_ms: 28,
        p99_latency_ms: 30,
        slow_endpoints: [],
      },
      database_performance: {
        database_ok: true,
        readiness_latency_ms: 1.5,
        query_timings_status: 'unavailable_not_instrumented',
      },
      background_task_performance: {
        investigation_runs_sampled: 0,
        investigation_failed: 0,
        investigation_avg_duration_ms: null,
        website_runs_sampled: 0,
        website_failed: 0,
        website_avg_duration_ms: null,
      },
      bottleneck_findings: [],
    });
    vi.mocked(logPerfService.listPerformanceTests).mockResolvedValue([]);
    vi.mocked(logPerfService.ingestLogs).mockResolvedValue({
      ingested_count: 1,
      malformed_skipped: 0,
    });
    vi.mocked(logPerfService.startPerformanceTest).mockResolvedValue({
      id: 'pt-1',
      project_id: 'proj-1',
      website_id: null,
      target_url: '/api/v1/health',
      target_type: 'internal_health',
      status: 'queued',
      total_requests: 10,
      concurrency: 2,
      timeout_seconds: 5,
      max_duration_seconds: 15,
      completed_requests: 0,
      failed_requests: 0,
      error_rate: 0,
      throughput_rps: 0,
      avg_latency_ms: 0,
      p50_latency_ms: 0,
      p95_latency_ms: 0,
      p99_latency_ms: 0,
      findings: [],
      error_message: null,
      created_at: '2026-12-11T11:30:00Z',
    });

    renderPanel();

    expect(await screen.findByText(/no project logs ingested yet/i)).toBeInTheDocument();
    expect(screen.getByText(/unavailable_not_instrumented/i)).toBeInTheDocument();

    const textarea = screen.getByLabelText(/log lines input/i);
    fireEvent.change(textarea, { target: { value: '2026-12-11 11:00:00 [ERROR] [db] Timeout' } });
    fireEvent.click(screen.getByRole('button', { name: /ingest & analyze logs/i }));
    await waitFor(() =>
      expect(logPerfService.ingestLogs).toHaveBeenCalledWith('proj-1', [
        '2026-12-11 11:00:00 [ERROR] [db] Timeout',
      ]),
    );

    fireEvent.click(screen.getByRole('button', { name: /run perf test/i }));
    await waitFor(() =>
      expect(logPerfService.startPerformanceTest).toHaveBeenCalledWith('proj-1', {
        target_type: 'internal_health',
        total_requests: 10,
        concurrency: 2,
      }),
    );
  });
});
