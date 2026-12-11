import { describe, expect, it, vi, beforeEach } from 'vitest';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { MemoryRouter, Route, Routes } from 'react-router-dom';
import { render, screen } from '@testing-library/react';
import { ProjectDetailPage } from '@/pages/ProjectDetailPage';
import { projectService } from '@/services/projectService';
import { taskService } from '@/services/taskService';
import { githubService } from '@/services/githubService';
import { websiteService } from '@/services/websiteService';
import { monitoringService } from '@/services/monitoringService';
import { logPerfService } from '@/services/logPerfService';
import { remediationService } from '@/services/remediationService';
import { apiClient } from '@/services/apiClient';

vi.mock('@/services/projectService', () => ({
  projectService: {
    getProject: vi.fn(),
    listWorkspaces: vi.fn(),
  },
}));
vi.mock('@/services/taskService', () => ({
  taskService: {
    listProjectTasks: vi.fn(),
    startInvestigation: vi.fn(),
  },
}));
vi.mock('@/services/githubService', () => ({
  githubService: {
    getConnectionStatus: vi.fn(),
    listProjectRepos: vi.fn(),
    listAccessibleRepos: vi.fn(),
  },
}));
vi.mock('@/services/websiteService', () => ({
  websiteService: {
    listProjectWebsites: vi.fn(),
    listAnalyses: vi.fn(),
    listDiscoveredPages: vi.fn(),
  },
}));
vi.mock('@/services/monitoringService', () => ({
  monitoringService: {
    getProjectOverview: vi.fn(),
    evaluateNow: vi.fn(),
  },
}));
vi.mock('@/services/logPerfService', () => ({
  logPerfService: {
    searchLogs: vi.fn(),
    getErrorGroups: vi.fn(),
    getAnomalies: vi.fn(),
    getPerformanceAnalysis: vi.fn(),
    listPerformanceTests: vi.fn(),
  },
}));
vi.mock('@/services/remediationService', () => ({
  remediationService: {
    listRemediations: vi.fn(),
  },
}));
vi.mock('@/services/apiClient', async (importOriginal) => {
  const actual = await importOriginal<typeof import('@/services/apiClient')>();
  return {
    ...actual,
    apiClient: {
      ...actual.apiClient,
      get: vi.fn(),
    },
  };
});

describe('Unified ProjectDetailPage Experience (Phase 13.7)', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    vi.mocked(projectService.getProject).mockResolvedValue({
      id: 'proj-1',
      name: 'Unified Platform Project',
      description: 'End-to-end integration test project',
      status: 'active',
      owner_user_id: 'u1',
      created_at: '2026-12-11T10:00:00Z',
      updated_at: '2026-12-11T10:00:00Z',
    } as never);
    vi.mocked(projectService.listWorkspaces).mockResolvedValue([]);
    vi.mocked(taskService.listProjectTasks).mockResolvedValue([]);
    vi.mocked(githubService.getConnectionStatus).mockResolvedValue({
      connected: false,
      connection: null,
    });
    vi.mocked(githubService.listProjectRepos).mockResolvedValue([]);
    vi.mocked(websiteService.listProjectWebsites).mockResolvedValue([]);
    vi.mocked(monitoringService.getProjectOverview).mockResolvedValue({
      project_id: 'proj-1',
      overall_status: 'healthy',
      monitoring_enabled: true,
      monitoring_interval_seconds: 30,
      dependencies: {
        database_ok: true,
        database_latency_ms: 1.2,
        pool: {},
        investigation_executor_ok: true,
        website_executor_ok: true,
      },
      api_metrics: {
        total_requests: 5,
        error_5xx_count: 0,
        error_4xx_count: 0,
        error_rate: 0,
        avg_latency_ms: 10,
        p50_latency_ms: 9,
        p95_latency_ms: 15,
        p99_latency_ms: 15,
        status_distribution: { '2xx': 5 },
        slow_requests_count: 0,
      },
      resources: { cpu_percent: null, memory_percent: null, process_memory_mb: null, source: 'unavailable' },
      executor_activity: { active_runs: 0, investigation_runs: {}, website_analysis_runs: {} },
      open_incidents_count: 0,
      incidents: [],
      snapshots: [],
    });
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
        total_requests: 5,
        error_rate: 0,
        throughput_rps: 1.0,
        avg_latency_ms: 10,
        p50_latency_ms: 9,
        p95_latency_ms: 15,
        p99_latency_ms: 15,
        slow_endpoints: [],
      },
      database_performance: {
        database_ok: true,
        readiness_latency_ms: 1.2,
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
    vi.mocked(remediationService.listRemediations).mockResolvedValue([]);
    vi.mocked(apiClient.get).mockResolvedValue({
      data: {
        project_id: 'proj-1',
        latest_report_id: null,
        latest_report_title: null,
        autonomous_rca: {
          correlation_note: 'Correlated signals indicate association.',
          timeline: [],
          ranked_hypotheses: [],
          prioritized_recommendations: [],
          missing_evidence: [],
          unresolved_questions: [],
        },
      },
    } as never);
  });

  it('renders all unified engineering intelligence sections on ProjectDetailPage', async () => {
    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    render(
      <MemoryRouter initialEntries={['/projects/proj-1']}>
        <QueryClientProvider client={qc}>
          <Routes>
            <Route path="/projects/:projectId" element={<ProjectDetailPage />} />
          </Routes>
        </QueryClientProvider>
      </MemoryRouter>,
    );

    expect(await screen.findByText('Unified Platform Project')).toBeInTheDocument();
    expect(screen.getAllByText(/github/i).length).toBeGreaterThan(0);
    expect(screen.getByText(/website url analysis & discovery/i)).toBeInTheDocument();
    expect(screen.getByText(/continuous monitoring & observability/i)).toBeInTheDocument();
    expect(screen.getByText(/log intelligence & performance testing/i)).toBeInTheDocument();
    expect(screen.getByText(/autonomous root-cause analysis/i)).toBeInTheDocument();
    expect(screen.getByText(/autonomous code remediation & self-healing/i)).toBeInTheDocument();
  });
});
