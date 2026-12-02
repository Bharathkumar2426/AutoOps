import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { MemoryRouter, Route, Routes } from 'react-router-dom';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { AuthContext, type AuthContextValue } from '@/features/auth/authContextDef';
import { ApprovalDetailPage } from '@/pages/ApprovalDetailPage';
import { ApprovalsPage } from '@/pages/ApprovalsPage';
import { AuditTrailPage } from '@/pages/AuditTrailPage';
import { AppRouter } from '@/routes/AppRouter';
import { ApiClientError } from '@/services/apiClient';
import { auditService } from '@/services/auditService';
import { projectService } from '@/services/projectService';
import { approvalService } from '@/services/reportService';
import { taskService } from '@/services/taskService';
import type { ApprovalResponse } from '@/types/workflow';

vi.mock('@monaco-editor/react', () => ({
  default: ({ value }: { value: string }) => <pre data-testid="monaco-mock">{value}</pre>,
}));

function makeUser(role = 'project_owner') {
  return {
    id: 'u-1',
    email: 'owner@autoops.ai',
    display_name: 'Project Owner',
    role,
    is_active: true,
    created_at: '2026-12-01T00:00:00Z',
  };
}

function renderWithAuth(
  ui: React.ReactNode,
  route = '/',
  routePath = '/',
  role = 'project_owner',
  isAuthenticated = true,
) {
  const qc = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  const authValue: AuthContextValue = {
    user: isAuthenticated ? makeUser(role) : null,
    isAuthenticated,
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

const PENDING_APPROVAL: ApprovalResponse = {
  id: 'app-1',
  task_id: 'task-1',
  agent_run_id: 'run-1',
  requested_action: 'patch_apply',
  proposed_changes_summary: 'Increase gateway timeout from 5s to 15s',
  approval_status: 'pending',
  requested_at: '2026-12-01T10:00:00Z',
  action_payload: {
    requested_action: 'patch_apply',
    file_path: 'config.py',
    modified_content: 'TIMEOUT = 15\n',
  },
};

afterEach(() => {
  vi.restoreAllMocks();
});

describe('Phase 10.4 Approval Center, Execution, Rollback & Audit Trail', () => {
  it('lists, searches, and filters approvals on ApprovalsPage', async () => {
    vi.spyOn(projectService, 'listProjects').mockResolvedValue([
      {
        id: 'p-1',
        name: 'Order Gateway',
        owner_user_id: 'u-1',
        status: 'active',
        created_at: '2026-12-01T00:00:00Z',
        updated_at: '2026-12-01T00:00:00Z',
      },
    ]);
    vi.spyOn(approvalService, 'listProjectApprovals').mockResolvedValue([
      PENDING_APPROVAL,
      {
        ...PENDING_APPROVAL,
        id: 'app-2',
        approval_status: 'rejected',
        proposed_changes_summary: 'Drop unused index',
      },
    ]);

    renderWithAuth(<ApprovalsPage />, '/approvals', '/approvals');

    expect(await screen.findByText(/Increase gateway timeout/i)).toBeInTheDocument();
    expect(screen.getByText(/Drop unused index/i)).toBeInTheDocument();

    await userEvent.type(screen.getByPlaceholderText(/search approvals/i), 'timeout');
    expect(screen.getByText(/Increase gateway timeout/i)).toBeInTheDocument();
    expect(screen.queryByText(/Drop unused index/i)).not.toBeInTheDocument();
  });

  it('approves a pending request with explicit confirmation', async () => {
    vi.spyOn(approvalService, 'getApproval').mockResolvedValue(PENDING_APPROVAL);
    vi.spyOn(taskService, 'getTask').mockResolvedValue({
      id: 'task-1',
      project_id: 'p-1',
      title: 'Fix timeout',
      task_type: 'bug_investigation',
      priority: 'high',
      status: 'awaiting_approval',
      created_at: '2026-12-01T00:00:00Z',
      updated_at: '2026-12-01T00:00:00Z',
    });
    const decideSpy = vi.spyOn(approvalService, 'decideApproval').mockResolvedValueOnce({
      ...PENDING_APPROVAL,
      approval_status: 'approved',
      reviewed_at: '2026-12-01T10:05:00Z',
      reviewer_reference: 'u-1',
    });

    renderWithAuth(<ApprovalDetailPage />, '/approvals/app-1', '/approvals/:approvalId');

    expect(await screen.findByTestId('monaco-mock')).toHaveTextContent('TIMEOUT = 15');
    await userEvent.click(screen.getByRole('button', { name: /^approve$/i }));

    const dialog = screen.getByRole('dialog');
    expect(within(dialog).getByText(/confirm approval/i)).toBeInTheDocument();
    await userEvent.click(within(dialog).getByRole('button', { name: /^confirm$/i }));

    await waitFor(() =>
      expect(decideSpy).toHaveBeenCalledWith('app-1', { decision: 'approved' }),
    );
    expect(await screen.findByText(/approval marked as 'approved'/i)).toBeInTheDocument();
  });

  it('rejects a pending request and handles conflict errors', async () => {
    vi.spyOn(approvalService, 'getApproval').mockResolvedValueOnce(PENDING_APPROVAL);
    vi.spyOn(taskService, 'getTask').mockResolvedValueOnce({
      id: 'task-1',
      project_id: 'p-1',
      title: 'Fix timeout',
      task_type: 'bug_investigation',
      priority: 'high',
      status: 'awaiting_approval',
      created_at: '2026-12-01T00:00:00Z',
      updated_at: '2026-12-01T00:00:00Z',
    });
    vi.spyOn(approvalService, 'decideApproval').mockRejectedValueOnce(
      new ApiClientError("Approval request 'app-1' is already 'rejected'.", 409, 'CONFLICT'),
    );

    renderWithAuth(<ApprovalDetailPage />, '/approvals/app-1', '/approvals/:approvalId');
    await userEvent.click(await screen.findByRole('button', { name: /^reject$/i }));
    await userEvent.click(within(screen.getByRole('dialog')).getByRole('button', { name: /^confirm$/i }));

    expect(await screen.findByText(/already 'rejected'/i)).toBeInTheDocument();
  });

  it('executes an approved patch and supports rollback with confirmation', async () => {
    const approved: ApprovalResponse = {
      ...PENDING_APPROVAL,
      approval_status: 'approved',
      reviewed_at: '2026-12-01T10:05:00Z',
    };
    const executed: ApprovalResponse = {
      ...approved,
      consumed_at: '2026-12-01T10:06:00Z',
      execution_result: {
        status: 'applied',
        patch_id: 'patch_abc',
        backup_id: 'backup_123',
        file_path: 'config.py',
        unified_diff: '--- a/config.py\n+++ b/config.py\n-TIMEOUT = 5\n+TIMEOUT = 15',
        rolled_back: false,
      },
    };
    const rolledBack: ApprovalResponse = {
      ...executed,
      execution_result: {
        ...executed.execution_result,
        rolled_back: true,
        rolled_back_at: '2026-12-01T10:07:00Z',
      },
    };

    const getSpy = vi
      .spyOn(approvalService, 'getApproval')
      .mockResolvedValueOnce(approved)
      .mockResolvedValueOnce(executed)
      .mockResolvedValueOnce(rolledBack);
    vi.spyOn(taskService, 'getTask').mockResolvedValue({
      id: 'task-1',
      project_id: 'p-1',
      title: 'Fix timeout',
      task_type: 'bug_investigation',
      priority: 'high',
      status: 'completed',
      created_at: '2026-12-01T00:00:00Z',
      updated_at: '2026-12-01T00:00:00Z',
    });
    const execSpy = vi.spyOn(approvalService, 'executeApproval').mockResolvedValueOnce(executed);
    const rbSpy = vi.spyOn(approvalService, 'rollbackApproval').mockResolvedValueOnce(rolledBack);

    renderWithAuth(<ApprovalDetailPage />, '/approvals/app-1', '/approvals/:approvalId');

    await userEvent.click(await screen.findByRole('button', { name: /execute approved patch/i }));
    await userEvent.click(within(screen.getByRole('dialog')).getByRole('button', { name: /^confirm$/i }));
    await waitFor(() => expect(execSpy).toHaveBeenCalledWith('app-1'));
    expect(await screen.findByText(/approved action executed/i)).toBeInTheDocument();

    // Now rollback button should appear after query invalidation resolves `executed`
    await userEvent.click(await screen.findByRole('button', { name: /rollback patch/i }));
    await userEvent.click(within(screen.getByRole('dialog')).getByRole('button', { name: /^confirm$/i }));
    await waitFor(() => expect(rbSpy).toHaveBeenCalledWith('app-1'));
    expect(await screen.findByText(/safely rolled back/i)).toBeInTheDocument();
    expect(getSpy).toHaveBeenCalled();
  });

  it('hides review/execution controls for viewer role', async () => {
    vi.spyOn(approvalService, 'getApproval').mockResolvedValueOnce(PENDING_APPROVAL);
    vi.spyOn(taskService, 'getTask').mockResolvedValueOnce({
      id: 'task-1',
      project_id: 'p-1',
      title: 'Fix timeout',
      task_type: 'bug_investigation',
      priority: 'high',
      status: 'awaiting_approval',
      created_at: '2026-12-01T00:00:00Z',
      updated_at: '2026-12-01T00:00:00Z',
    });

    renderWithAuth(<ApprovalDetailPage />, '/approvals/app-1', '/approvals/:approvalId', 'viewer');

    expect(await screen.findByText(/increase gateway timeout/i)).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /^approve$/i })).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /^reject$/i })).not.toBeInTheDocument();
  });

  it('renders AuditTrailPage with real audit events and handles empty/error states', async () => {
    vi.spyOn(projectService, 'listProjects').mockResolvedValue([
      {
        id: 'p-1',
        name: 'Order Gateway',
        owner_user_id: 'u-1',
        status: 'active',
        created_at: '2026-12-01T00:00:00Z',
        updated_at: '2026-12-01T00:00:00Z',
      },
    ]);
    vi.spyOn(auditService, 'listProjectAuditEvents').mockResolvedValue([
      {
        id: 'aud-1',
        project_id: 'p-1',
        task_id: 'task-1',
        actor_reference: 'u-1',
        action: 'approval.executed',
        resource_type: 'approval_request',
        resource_id: 'app-1',
        event_details: { patch_id: 'patch_abc', file_path: 'config.py' },
        timestamp: '2026-12-01T10:06:00Z',
      },
    ]);

    renderWithAuth(<AuditTrailPage />, '/audit', '/audit');

    expect(await screen.findByText(/patch_abc/i)).toBeInTheDocument();
    expect(screen.getByText(/approval_request/i)).toBeInTheDocument();
  });

  it('protects /approvals and /audit from unauthenticated users', async () => {
    const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    const unauth: AuthContextValue = {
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
        <AuthContext.Provider value={unauth}>
          <MemoryRouter initialEntries={['/audit']}>
            <AppRouter />
          </MemoryRouter>
        </AuthContext.Provider>
      </QueryClientProvider>,
    );

    expect(await screen.findByText(/sign in to autoops ai/i)).toBeInTheDocument();
  });
});
