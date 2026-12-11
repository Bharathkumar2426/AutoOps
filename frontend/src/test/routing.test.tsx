import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { render, screen } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { describe, expect, it, vi } from 'vitest';
import { AuthContext, type AuthContextValue } from '@/features/auth/authContextDef';
import { AppRouter } from '@/routes/AppRouter';
import { systemService } from '@/services/systemService';

function renderRouter(initialRoute: string, authOverrides?: Partial<AuthContextValue>) {
  const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  const defaultAuth: AuthContextValue = {
    user: null,
    isAuthenticated: false,
    isLoading: false,
    sessionExpired: false,
    login: vi.fn(),
    register: vi.fn(),
    logout: vi.fn(),
    refreshProfile: vi.fn(),
    clearSessionExpiredNotice: vi.fn(),
    ...authOverrides,
  };

  return render(
    <QueryClientProvider client={qc}>
      <AuthContext.Provider value={defaultAuth}>
        <MemoryRouter initialEntries={[initialRoute]}>
          <AppRouter />
        </MemoryRouter>
      </AuthContext.Provider>
    </QueryClientProvider>,
  );
}

describe('AppRouter and route protection', () => {
  it('redirects unauthenticated users from /dashboard to /login', async () => {
    renderRouter('/dashboard', { isAuthenticated: false });
    expect(await screen.findByText(/sign in to autoops ai/i)).toBeInTheDocument();
  });

  it('renders /dashboard with live system status when authenticated', async () => {
    const statusSpy = vi.spyOn(systemService, 'getSystemStatus').mockResolvedValueOnce({
      app_name: 'AutoOps AI Backend',
      app_version: '1.0.0',
      environment: 'testing',
      api_version: 'v1',
      completed_phases: ['9.1', '9.2', '9.3', '9.4'],
      subsystems: {},
      uptime_seconds: 42,
      timestamp: 1700000000,
    });
    const { projectService } = await import('@/services/projectService');
    const projSpy = vi.spyOn(projectService, 'listProjects').mockResolvedValueOnce([]);

    renderRouter('/dashboard', {
      isAuthenticated: true,
      user: {
        id: 'u1',
        email: 'dev@autoops.ai',
        display_name: 'Dev One',
        role: 'developer',
        is_active: true,
        created_at: '2026-12-01T00:00:00Z',
      },
    });

    expect(
      await screen.findByText(/total projects/i, {}, { timeout: 10000 }),
    ).toBeInTheDocument();
    expect(
      await screen.findByText(/engineering tasks by status/i, {}, { timeout: 10000 }),
    ).toBeInTheDocument();
    statusSpy.mockRestore();
    projSpy.mockRestore();
  });

  it('renders ProjectsPage on /projects when authenticated', async () => {
    const { projectService } = await import('@/services/projectService');
    const projSpy = vi.spyOn(projectService, 'listProjects').mockResolvedValueOnce([]);

    renderRouter('/projects', {
      isAuthenticated: true,
      user: {
        id: 'u1',
        email: 'dev@autoops.ai',
        display_name: 'Dev One',
        role: 'developer',
        is_active: true,
        created_at: '2026-12-01T00:00:00Z',
      },
    });
    expect(
      await screen.findByText(/no projects found/i, {}, { timeout: 5000 }),
    ).toBeInTheDocument();
    projSpy.mockRestore();
  });

  it('renders NotFoundPage on unknown routes', async () => {
    renderRouter('/does-not-exist');
    expect(await screen.findByText(/404 — page not found/i)).toBeInTheDocument();
  });
});
