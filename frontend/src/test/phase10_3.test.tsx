import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { MemoryRouter, Route, Routes } from 'react-router-dom';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { AuthContext, type AuthContextValue } from '@/features/auth/authContextDef';
import { EvidenceExplorer } from '@/features/investigations/EvidenceExplorer';
import { InvestigationDetailPage } from '@/pages/InvestigationDetailPage';
import { InvestigationsPage } from '@/pages/InvestigationsPage';
import { ReportDetailPage } from '@/pages/ReportDetailPage';
import { ReportsPage } from '@/pages/ReportsPage';
import { AppRouter } from '@/routes/AppRouter';
import { ApiClientError } from '@/services/apiClient';
import { projectService } from '@/services/projectService';
import { reportService } from '@/services/reportService';
import { taskService } from '@/services/taskService';
import type { AgentRunResponse, InvestigationReportResponse } from '@/types/workflow';

vi.mock('@monaco-editor/react', () => ({
  default: ({ value }: { value: string }) => <pre data-testid="monaco-mock">{value}</pre>,
}));

const TEST_USER = {
  id: 'u-1',
  email: 'dev@autoops.ai',
  display_name: 'Dev Engineer',
  role: 'developer',
  is_active: true,
  created_at: '2026-12-01T00:00:00Z',
};

function renderWithProviders(
  ui: React.ReactNode,
  route = '/',
  routePath = '/',
  isAuthenticated = true,
) {
  const qc = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  const authValue: AuthContextValue = {
    user: isAuthenticated ? TEST_USER : null,
    isAuthenticated,
    isLoading: false,
    sessionExpired: false,
    login: vi.fn(),
    register: vi.fn(),
    logout: vi.fn(),
    refreshProfile: vi.fn(),
    clearSessionExpiredNotice: vi.fn(),
  };

  return render(
    <QueryClientProvider client={qc}>
      <AuthContext.Provider value={authValue}>
        <MemoryRouter initialEntries={[route]}>
          <Routes>
            <Route path={routePath} element={ui} />
          </Routes>
        </MemoryRouter>
      </AuthContext.Provider>
    </QueryClientProvider>,
  );
}

const SAMPLE_REPORT: InvestigationReportResponse = {
  id: 'rep-1',
  project_id: 'p-1',
  task_id: 't-1',
  agent_run_id: 'run-1',
  report_type: 'root_cause_analysis',
  title: 'Investigation Report: Upstream Timeout',
  summary: 'Gateway times out after 5s waiting for order service.',
  findings: [
    {
      category: 'rag_evidence',
      statement: 'Retrieved 2 matching evidence chunk(s) from authorized workspace.',
      sources: ['gateway.py#c1', 'error.log#c2'],
    },
    {
      category: 'agent_subtask',
      subtask_id: 'sub-1',
      title: 'Analyze gateway error logs',
      assigned_role: 'log_analysis',
      status: 'completed',
      details: { error_pattern: 'TimeoutError after 5s' },
    },
  ],
  evidence_references: ['gateway.py#c1', 'error.log#c2'],
  recommendations: ['Increase upstream timeout from 5s to 15s'],
  confidence_score: 0.82,
  report_metadata: {
    task_description: 'Investigate 502 timeouts on /api/orders',
    root_cause_hypotheses: ['Upstream connection timeout is set too low (5s).'],
    supporting_evidence: [
      {
        source_file: 'gateway.py',
        chunk_id: 'c1',
        score: 0.91,
        snippet: 'raise TimeoutError("Upstream connection timeout after 5s")',
      },
      {
        source_file: 'error.log',
        chunk_id: 'c2',
        score: 0.85,
        snippet: 'ERROR gateway: TimeoutError on /api/orders',
      },
    ],
    limitations: ['Production telemetry metrics were not attached.'],
    provider_info: { provider: 'mock', model: 'autoops-mock-rag-v1', simulated: true },
    execution_metadata: {
      duration_seconds: 0.42,
      subtasks_total: 1,
      evidence_chunks_retrieved: 2,
      participating_agents: [
        { name: 'LogAnalysisAgent', role: 'log_analysis', status: 'completed' },
      ],
    },
  },
  created_at: '2026-12-01T10:00:00Z',
};

afterEach(() => {
  vi.restoreAllMocks();
});

describe('Phase 10.3 Investigation Center, Monitoring, RCA, Evidence & Reports', () => {
  it('lists and filters investigations on InvestigationsPage', async () => {
    vi.spyOn(projectService, 'listProjects').mockResolvedValueOnce([
      {
        id: 'p-1',
        name: 'Order Gateway',
        owner_user_id: 'u-1',
        status: 'active',
        created_at: '2026-12-01T00:00:00Z',
        updated_at: '2026-12-01T00:00:00Z',
      },
    ]);
    vi.spyOn(taskService, 'listProjectTasks').mockResolvedValueOnce([
      {
        id: 't-1',
        project_id: 'p-1',
        title: 'Timeout on /api/orders',
        task_type: 'root_cause_analysis',
        priority: 'high',
        status: 'completed',
        created_at: '2026-12-01T00:00:00Z',
        updated_at: '2026-12-01T00:00:00Z',
      },
    ]);
    vi.spyOn(taskService, 'listTaskRuns').mockResolvedValueOnce([
      {
        id: 'run-1',
        task_id: 't-1',
        project_id: 'p-1',
        agent_name: 'coordinator_orchestrator',
        execution_status: 'completed',
        provider_info: { provider: 'mock' },
        execution_metadata: {},
        created_at: '2026-12-01T10:00:00Z',
        updated_at: '2026-12-01T10:01:00Z',
      },
      {
        id: 'run-2',
        task_id: 't-1',
        project_id: 'p-1',
        agent_name: 'coordinator_orchestrator',
        execution_status: 'failed',
        provider_info: { provider: 'mock' },
        execution_metadata: {},
        error_info: 'Simulated failure',
        created_at: '2026-12-01T09:00:00Z',
        updated_at: '2026-12-01T09:01:00Z',
      },
    ]);

    renderWithProviders(<InvestigationsPage />, '/investigations', '/investigations');

    expect(await screen.findByText(/run-1/i)).toBeInTheDocument();
    expect(screen.getByText(/run-2/i)).toBeInTheDocument();

    // Filter by status = failed
    await userEvent.selectOptions(screen.getByLabelText(/filter by status/i), 'failed');
    expect(screen.queryByText(/run-1/i)).not.toBeInTheDocument();
    expect(screen.getByText(/run-2/i)).toBeInTheDocument();
  });

  it('renders completed InvestigationDetailPage with agent activity, RCA, and evidence', async () => {
    const completedRun: AgentRunResponse = {
      id: 'run-1',
      task_id: 't-1',
      project_id: 'p-1',
      agent_name: 'coordinator_orchestrator',
      execution_status: 'completed',
      provider_info: { provider: 'mock' },
      input_summary: 'root_cause_analysis: Upstream Timeout',
      output_summary: 'Generated report rep-1',
      execution_metadata: { report_id: 'rep-1' },
      started_at: '2026-12-01T10:00:00Z',
      completed_at: '2026-12-01T10:00:05Z',
      created_at: '2026-12-01T10:00:00Z',
      updated_at: '2026-12-01T10:00:05Z',
    };

    vi.spyOn(taskService, 'getAgentRun').mockResolvedValueOnce(completedRun);
    vi.spyOn(reportService, 'getReport').mockResolvedValueOnce(SAMPLE_REPORT);

    renderWithProviders(
      <InvestigationDetailPage />,
      '/investigations/run-1',
      '/investigations/:runId',
    );

    expect(await screen.findByText(/5\.00s/i)).toBeInTheDocument();
    expect(await screen.findByText(/LogAnalysisAgent/i)).toBeInTheDocument();
    expect((await screen.findAllByText(/Analyze gateway error logs/i)).length).toBeGreaterThanOrEqual(1);
    expect(await screen.findByText(/Confidence: 82%/i)).toBeInTheDocument();
    expect(
      (await screen.findAllByText(/Upstream connection timeout is set too low/i)).length,
    ).toBeGreaterThanOrEqual(1);
    expect(await screen.findByText(/Production telemetry metrics were not attached/i)).toBeInTheDocument();
    expect(await screen.findByTestId('monaco-mock')).toHaveTextContent('TimeoutError');
  });

  it('polls while run is queued/running and stops after reaching failed terminal state', async () => {
    const queuedRun: AgentRunResponse = {
      id: 'run-poll',
      task_id: 't-1',
      project_id: 'p-1',
      agent_name: 'coordinator_orchestrator',
      execution_status: 'queued',
      provider_info: {},
      execution_metadata: {},
      created_at: '2026-12-01T10:00:00Z',
      updated_at: '2026-12-01T10:00:00Z',
    };
    const failedRun: AgentRunResponse = {
      ...queuedRun,
      execution_status: 'failed',
      error_info: 'Worker crashed cleanly',
      completed_at: '2026-12-01T10:00:04Z',
    };

    const runSpy = vi
      .spyOn(taskService, 'getAgentRun')
      .mockResolvedValueOnce(queuedRun)
      .mockResolvedValueOnce(failedRun);

    renderWithProviders(
      <InvestigationDetailPage />,
      '/investigations/run-poll',
      '/investigations/:runId',
    );

    expect(await screen.findByText(/live polling/i)).toBeInTheDocument();

    // Wait for the 2.5s poll cycle to transition to terminal 'failed' state
    await waitFor(
      () => expect(screen.getByText(/Worker crashed cleanly/i)).toBeInTheDocument(),
      { timeout: 5000 },
    );
    expect(screen.queryByText(/live polling/i)).not.toBeInTheDocument();
    expect(runSpy).toHaveBeenCalledTimes(2);
  }, 8000);

  it('filters and selects items in EvidenceExplorer', async () => {
    const evidence = [
      {
        source_file: 'gateway.py',
        chunk_id: 'c1',
        score: 0.91,
        snippet: 'def connect_upstream(): pass',
      },
      {
        source_file: 'error.log',
        chunk_id: 'c2',
        score: 0.85,
        snippet: 'ERROR 502 bad gateway',
      },
    ];

    renderWithProviders(
      <EvidenceExplorer
        evidence={evidence}
        evidenceReferences={['gateway.py#c1', 'error.log#c2']}
        hypotheses={['Timeout configured too low']}
      />,
    );

    expect(screen.getByTestId('monaco-mock')).toHaveTextContent('def connect_upstream');

    await userEvent.type(screen.getByPlaceholderText(/filter evidence/i), 'error.log');
    await waitFor(() =>
      expect(screen.getByTestId('monaco-mock')).toHaveTextContent('ERROR 502 bad gateway'),
    );
  });

  it('renders ReportsPage and ReportDetailPage, and handles 403 authorization errors', async () => {
    vi.spyOn(projectService, 'listProjects').mockResolvedValueOnce([
      {
        id: 'p-1',
        name: 'Order Gateway',
        owner_user_id: 'u-1',
        status: 'active',
        created_at: '2026-12-01T00:00:00Z',
        updated_at: '2026-12-01T00:00:00Z',
      },
    ]);
    vi.spyOn(reportService, 'listProjectReports').mockResolvedValueOnce([SAMPLE_REPORT]);

    renderWithProviders(<ReportsPage />, '/reports', '/reports');
    expect(await screen.findByText(/Investigation Report: Upstream Timeout/i)).toBeInTheDocument();

    // ReportDetailPage 403 authorization error
    vi.spyOn(reportService, 'getReport').mockRejectedValueOnce(
      new ApiClientError('Insufficient permissions for this project.', 403, 'FORBIDDEN'),
    );
    renderWithProviders(<ReportDetailPage />, '/reports/rep-secret', '/reports/:reportId');
    expect(await screen.findByText(/failed to load report/i)).toBeInTheDocument();
    expect(await screen.findByText(/insufficient permissions/i)).toBeInTheDocument();
  });

  it('protects /investigations and /reports routes from unauthenticated access', async () => {
    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    const unauthValue: AuthContextValue = {
      user: null,
      isAuthenticated: false,
      isLoading: false,
      sessionExpired: false,
      login: vi.fn(),
      register: vi.fn(),
      logout: vi.fn(),
      refreshProfile: vi.fn(),
      clearSessionExpiredNotice: vi.fn(),
    };

    render(
      <QueryClientProvider client={qc}>
        <AuthContext.Provider value={unauthValue}>
          <MemoryRouter initialEntries={['/investigations']}>
            <AppRouter />
          </MemoryRouter>
        </AuthContext.Provider>
      </QueryClientProvider>,
    );

    expect(await screen.findByText(/sign in to autoops ai/i)).toBeInTheDocument();
  });
});
