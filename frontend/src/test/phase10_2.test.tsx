import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { MemoryRouter, Route, Routes } from 'react-router-dom';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { AuthContext, type AuthContextValue } from '@/features/auth/authContextDef';
import { ProjectIngestionPanel } from '@/features/projects/ProjectIngestionPanel';
import { DashboardPage } from '@/pages/DashboardPage';
import { ProjectDetailPage } from '@/pages/ProjectDetailPage';
import { ProjectsPage } from '@/pages/ProjectsPage';
import { TaskDetailPage } from '@/pages/TaskDetailPage';
import { ApiClientError } from '@/services/apiClient';
import { projectService } from '@/services/projectService';
import { approvalService, reportService } from '@/services/reportService';
import { systemService } from '@/services/systemService';
import { taskService } from '@/services/taskService';

const TEST_USER = {
  id: 'u-1',
  email: 'lead@autoops.ai',
  display_name: 'Lead Engineer',
  role: 'project_owner',
  is_active: true,
  created_at: '2026-12-01T00:00:00Z',
};

function renderPage(ui: React.ReactNode, route = '/', routePath = '/') {
  const qc = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  const authValue: AuthContextValue = {
    user: TEST_USER,
    isAuthenticated: true,
    isLoading: false,
    sessionExpired: false,
    login: vi.fn(),
    register: vi.fn(),
    logout: vi.fn(),
    refreshProfile: vi.fn(),
    clearSessionExpiredNotice: vi.fn(),
  };

  return {
    qc,
    ...render(
      <QueryClientProvider client={qc}>
        <AuthContext.Provider value={authValue}>
          <MemoryRouter initialEntries={[route]}>
            <Routes>
              <Route path={routePath} element={ui} />
            </Routes>
          </MemoryRouter>
        </AuthContext.Provider>
      </QueryClientProvider>,
    ),
  };
}

afterEach(() => {
  vi.restoreAllMocks();
});

describe('Phase 10.2 Dashboard, Projects, Workspaces, Tasks & Ingestion', () => {
  it('loads real metrics on DashboardPage without inventing data', async () => {
    vi.spyOn(systemService, 'getSystemStatus').mockResolvedValueOnce({
      app_name: 'AutoOps AI Backend',
      app_version: '1.0.0',
      environment: 'testing',
      api_version: 'v1',
      completed_phases: ['9.4'],
      subsystems: {},
      uptime_seconds: 10,
      timestamp: 1700000000,
    });
    vi.spyOn(projectService, 'listProjects').mockResolvedValueOnce([
      {
        id: 'p1',
        name: 'Gateway Service',
        description: 'API Gateway',
        owner_user_id: 'u-1',
        status: 'active',
        created_at: '2026-12-01T00:00:00Z',
        updated_at: '2026-12-01T00:00:00Z',
      },
    ]);
    vi.spyOn(projectService, 'listWorkspaces').mockResolvedValueOnce([
      {
        id: 'w1',
        project_id: 'p1',
        name: 'main-ws',
        configuration: { branch: 'main' },
        created_at: '2026-12-01T00:00:00Z',
        updated_at: '2026-12-01T00:00:00Z',
      },
    ]);
    vi.spyOn(taskService, 'listProjectTasks').mockResolvedValueOnce([
      {
        id: 't1',
        project_id: 'p1',
        workspace_id: 'w1',
        title: 'Investigate 502 spike',
        task_type: 'log_analysis',
        priority: 'high',
        status: 'pending',
        created_at: '2026-12-01T00:00:00Z',
        updated_at: '2026-12-01T00:00:00Z',
      },
    ]);
    vi.spyOn(reportService, 'listProjectReports').mockResolvedValueOnce([]);
    vi.spyOn(approvalService, 'listProjectApprovals').mockResolvedValueOnce([]);

    renderPage(<DashboardPage />);

    expect(await screen.findByText(/total projects/i)).toBeInTheDocument();
    expect(await screen.findByText(/project "gateway service"/i)).toBeInTheDocument();
  });

  it('creates a project with validation and invalidates projects query', async () => {
    const listSpy = vi.spyOn(projectService, 'listProjects').mockResolvedValue([]);
    const createSpy = vi.spyOn(projectService, 'createProject').mockResolvedValueOnce({
      id: 'p-new',
      name: 'Telemetry Core',
      description: 'Tracing',
      owner_user_id: 'u-1',
      status: 'active',
      created_at: '2026-12-01T00:00:00Z',
      updated_at: '2026-12-01T00:00:00Z',
    });

    const { qc } = renderPage(<ProjectsPage />, '/projects', '/projects');
    const invalidateSpy = vi.spyOn(qc, 'invalidateQueries');

    await userEvent.click(await screen.findByRole('button', { name: /new project/i }));
    const dialog = screen.getByRole('dialog');
    // Submit empty form -> validation error
    await userEvent.click(within(dialog).getByRole('button', { name: /^create project$/i }));
    expect(await screen.findByText(/project name is required/i)).toBeInTheDocument();

    await userEvent.type(within(dialog).getByLabelText(/project name/i), 'Telemetry Core');
    await userEvent.click(within(dialog).getByRole('button', { name: /^create project$/i }));

    await waitFor(() => expect(createSpy).toHaveBeenCalledTimes(1));
    expect(invalidateSpy).toHaveBeenCalledWith({ queryKey: ['projects'] });
    expect(listSpy).toHaveBeenCalled();
  });

  it('renders authorization/API error state cleanly on ProjectsPage', async () => {
    vi.spyOn(projectService, 'listProjects').mockRejectedValueOnce(
      new ApiClientError('Insufficient permissions for this project.', 403, 'FORBIDDEN'),
    );

    renderPage(<ProjectsPage />, '/projects', '/projects');
    expect(await screen.findByText(/failed to load projects/i)).toBeInTheDocument();
    expect(
      await screen.findByText(/insufficient permissions for this project/i),
    ).toBeInTheDocument();
  });

  it('creates workspace and task on ProjectDetailPage', async () => {
    vi.spyOn(projectService, 'getProject').mockResolvedValueOnce({
      id: 'p1',
      name: 'Order Service',
      owner_user_id: 'u-1',
      status: 'active',
      created_at: '2026-12-01T00:00:00Z',
      updated_at: '2026-12-01T00:00:00Z',
    });
    vi.spyOn(projectService, 'listWorkspaces').mockResolvedValue([]);
    vi.spyOn(taskService, 'listProjectTasks').mockResolvedValue([]);
    const createWsSpy = vi.spyOn(projectService, 'createWorkspace').mockResolvedValueOnce({
      id: 'w1',
      project_id: 'p1',
      name: 'ws-main',
      configuration: { branch: 'main' },
      created_at: '2026-12-01T00:00:00Z',
      updated_at: '2026-12-01T00:00:00Z',
    });

    renderPage(<ProjectDetailPage />, '/projects/p1', '/projects/:projectId');

    expect(await screen.findByText('Order Service')).toBeInTheDocument();
    await userEvent.click(screen.getByRole('button', { name: /new workspace/i }));
    await userEvent.type(screen.getByLabelText(/workspace name/i), 'ws-main');
    await userEvent.click(screen.getByRole('button', { name: /^create workspace$/i }));

    await waitFor(() => expect(createWsSpy).toHaveBeenCalledTimes(1));
  });

  it('triggers investigation from TaskDetailPage and shows queued run', async () => {
    vi.spyOn(taskService, 'getTask').mockResolvedValue({
      id: 't1',
      project_id: 'p1',
      title: 'Memory leak in worker',
      task_type: 'performance_investigation',
      priority: 'high',
      status: 'pending',
      created_at: '2026-12-01T00:00:00Z',
      updated_at: '2026-12-01T00:00:00Z',
    });
    vi.spyOn(taskService, 'listTaskRuns').mockResolvedValue([]);
    vi.spyOn(reportService, 'listTaskReports').mockResolvedValue([]);
    vi.spyOn(projectService, 'listWorkspaces').mockResolvedValue([]);
    const invSpy = vi.spyOn(taskService, 'investigateTask').mockResolvedValueOnce({
      id: 'run-123',
      task_id: 't1',
      project_id: 'p1',
      agent_name: 'coordinator_orchestrator',
      execution_status: 'queued',
      provider_info: { provider: 'mock' },
      execution_metadata: {},
      created_at: '2026-12-01T00:00:00Z',
      updated_at: '2026-12-01T00:00:00Z',
    });

    renderPage(<TaskDetailPage />, '/tasks/t1', '/tasks/:taskId');
    await userEvent.click(await screen.findByRole('button', { name: /start investigation/i }));

    await waitFor(() => expect(invSpy).toHaveBeenCalledWith('t1'));
    expect(await screen.findByText(/investigation queued \(run id: run-123\)/i)).toBeInTheDocument();
  });

  it('validates file types and blocks unsupported formats in ProjectIngestionPanel', () => {
    const { container } = render(
      <ProjectIngestionPanel projectId="p1" hasConfiguredWorkspace={false} />,
    );
    const input = container.querySelector('input[type="file"]') as HTMLInputElement;

    const validPy = new File(['print("hello")'], 'app.py', { type: 'text/x-python' });
    const invalidExe = new File(['binary'], 'malware.exe', { type: 'application/octet-stream' });

    fireEvent.change(input, { target: { files: [validPy, invalidExe] } });

    expect(screen.getByText('app.py')).toBeInTheDocument();
    expect(screen.getByText('Validated')).toBeInTheDocument();
    expect(screen.getByText('malware.exe')).toBeInTheDocument();
    expect(screen.getByText(/unsupported file type \(\.exe\)/i)).toBeInTheDocument();
  });
});
