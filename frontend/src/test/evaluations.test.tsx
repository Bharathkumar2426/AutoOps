import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { MemoryRouter, Route, Routes } from 'react-router-dom';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { AuthContext, type AuthContextValue } from '@/features/auth/authContextDef';
import { EvaluationDetailPage } from '@/pages/EvaluationDetailPage';
import { EvaluationsPage } from '@/pages/EvaluationsPage';
import { AppRouter } from '@/routes/AppRouter';
import { evaluationService } from '@/services/evaluationService';
import { projectService } from '@/services/projectService';
import type { EvaluationRunResponse } from '@/types/evaluation';

const AUTH_VALUE: AuthContextValue = {
  user: {
    id: 'user-1',
    email: 'dev@autoops.local',
    display_name: 'Dev User',
    role: 'developer',
    is_active: true,
    created_at: '2026-12-01T00:00:00Z',
    last_login_at: null,
  },
  isAuthenticated: true,
  isLoading: false,
  sessionExpired: false,
  login: vi.fn(),
  register: vi.fn(),
  logout: vi.fn(),
  refreshProfile: vi.fn(),
  clearSessionExpiredNotice: vi.fn(),
};

const SAMPLE_RAG_RUN_1: EvaluationRunResponse = {
  id: 'eval-rag-1',
  project_id: 'proj-1',
  created_by_user_id: 'user-1',
  dataset_id: 'autoops-benchmark-v1',
  dataset_version: '1.0.0',
  execution_mode: 'mock',
  is_simulated: true,
  provider_name: 'mock',
  model_name: 'autoops-mock-rag-v1',
  status: 'completed',
  passed: false,
  config_json: { strategy: 'hybrid', top_k: 3 },
  aggregate_metrics: {
    mean_precision_at_k: 0.45,
    mean_recall_at_k: 0.8,
    mrr: 0.75,
    mean_ndcg_at_k: 0.7,
    mean_factual_correctness: 0.6,
    mean_hallucination_rate: 0.55,
  },
  report_json: {
    failed_criteria: ['mean_hallucination_rate 0.5500 > 0.5000'],
    limitations: ['Mock provider used; live LLM behavior not exercised.'],
  },
  error_info: null,
  created_at: '2026-12-05T10:00:00Z',
};

const SAMPLE_RAG_RUN_2: EvaluationRunResponse = {
  ...SAMPLE_RAG_RUN_1,
  id: 'eval-rag-2',
  passed: true,
  aggregate_metrics: {
    mean_precision_at_k: 0.65,
    mean_recall_at_k: 0.9,
    mrr: 0.85,
    mean_ndcg_at_k: 0.82,
    mean_factual_correctness: 0.78,
    mean_hallucination_rate: 0.2,
  },
  report_json: { failed_criteria: [], limitations: [] },
};

const SAMPLE_AGENT_RUN: EvaluationRunResponse = {
  id: 'eval-agent-1',
  project_id: 'proj-1',
  created_by_user_id: 'user-1',
  dataset_id: 'autoops-agent-benchmark-v1',
  dataset_version: '1.0.0',
  execution_mode: 'mock',
  is_simulated: true,
  provider_name: 'mock',
  model_name: 'deterministic-agent-mock-v1',
  status: 'completed',
  passed: true,
  config_json: {},
  aggregate_metrics: {
    overall_score: 0.8121,
    planning_score: 0.915,
    tool_score: 0.8125,
    coordination_score: 1.0,
    recovery_score: 0.9697,
    decision_score: 0.4573,
    total_token_usage: null,
  },
  report_json: {
    failed_criteria: [],
    limitations: ['Token usage unavailable in mock mode.'],
  },
  error_info: null,
  created_at: '2026-12-05T11:00:00Z',
};

function wrapWithProviders(ui: React.ReactElement, authOverrides?: Partial<AuthContextValue>) {
  const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <QueryClientProvider client={qc}>
      <AuthContext.Provider value={{ ...AUTH_VALUE, ...authOverrides }}>
        {ui}
      </AuthContext.Provider>
    </QueryClientProvider>,
  );
}

describe('Evaluation Dashboard & Detail View', () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    vi.spyOn(projectService, 'listProjects').mockResolvedValue([
      {
        id: 'proj-1',
        name: 'AutoOps Core',
        description: 'Core project',
        owner_user_id: 'user-1',
        status: 'active',
        created_at: '2026-12-01T00:00:00Z',
        updated_at: '2026-12-01T00:00:00Z',
      },
    ]);
    vi.spyOn(evaluationService, 'listRagDatasets').mockResolvedValue([
      {
        dataset_id: 'autoops-benchmark-v1',
        version: '1.0.0',
        name: 'AutoOps Benchmark V1',
        description: 'RAG benchmark',
        document_count: 6,
        case_count: 8,
      },
    ]);
    vi.spyOn(evaluationService, 'listAgentDatasets').mockResolvedValue([
      {
        dataset_id: 'autoops-agent-benchmark-v1',
        version: '1.0.0',
        description: 'Agent benchmark',
        total_scenarios: 11,
        categories: { planning: 3 },
      },
    ]);
    vi.spyOn(evaluationService, 'listProjectEvaluations').mockResolvedValue([
      SAMPLE_RAG_RUN_1,
      SAMPLE_RAG_RUN_2,
      SAMPLE_AGENT_RUN,
    ]);
    vi.spyOn(evaluationService, 'compareRagEvaluations').mockResolvedValue({
      baseline_run_id: 'eval-rag-1',
      candidate_run_id: 'eval-rag-2',
      metric_deltas: {
        mean_precision_at_k: { baseline: 0.45, candidate: 0.65, delta: 0.2, status: 'improved' },
      },
      improved_metrics: ['mean_precision_at_k'],
      regressed_metrics: [],
      unchanged_metrics: [],
    });
  });

  it('redirects unauthenticated users from /evaluations to /login', async () => {
    wrapWithProviders(
      <MemoryRouter initialEntries={['/evaluations']}>
        <AppRouter />
      </MemoryRouter>,
      { isAuthenticated: false, user: null },
    );
    expect(await screen.findByRole('heading', { name: /sign in/i })).toBeInTheDocument();
  });

  it('renders RAG and Agent evaluation history, confirmation modal, and comparison', async () => {
    const runSpy = vi
      .spyOn(evaluationService, 'runRagEvaluation')
      .mockResolvedValue(SAMPLE_RAG_RUN_2);

    wrapWithProviders(
      <MemoryRouter>
        <EvaluationsPage />
      </MemoryRouter>,
    );

    expect(await screen.findByText(/AI & Agent Evaluation Dashboard/i)).toBeInTheDocument();
    expect(await screen.findAllByText('autoops-benchmark-v1')).not.toHaveLength(0);
    // Honest failed badge displayed
    expect(screen.getByText('FAILED')).toBeInTheDocument();

    // Baseline vs Candidate comparison
    const baselineButtons = screen.getAllByText('Set Baseline');
    const candidateButtons = screen.getAllByText('Set Candidate');
    fireEvent.click(baselineButtons[0]!);
    fireEvent.click(candidateButtons[1]!);
    expect(await screen.findByText(/Improved: 1/)).toBeInTheDocument();

    // Explicit confirmation dialog before running
    fireEvent.click(screen.getByRole('button', { name: /^Run$/i }));
    expect(
      await screen.findByText(/Confirm Evaluation Benchmark Execution/i),
    ).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: /Confirm & Execute/i }));

    await waitFor(() => {
      expect(runSpy).toHaveBeenCalledTimes(1);
    });

    // Switch to Agent Evaluation tab
    fireEvent.click(screen.getByRole('button', { name: /Agent Evaluation/i }));
    expect(await screen.findByText('autoops-agent-benchmark-v1')).toBeInTheDocument();
  });

  it('renders EvaluationDetailPage with failed criteria and unavailable metrics', async () => {
    vi.spyOn(evaluationService, 'getEvaluationRun').mockResolvedValue(SAMPLE_AGENT_RUN);
    wrapWithProviders(
      <MemoryRouter initialEntries={['/evaluations/eval-agent-1']}>
        <Routes>
          <Route path="/evaluations/:evaluationId" element={<EvaluationDetailPage />} />
        </Routes>
      </MemoryRouter>,
    );

    expect(
      await screen.findByText(/Evaluation Report: autoops-agent-benchmark-v1/i),
    ).toBeInTheDocument();
    expect(screen.getByText('Unavailable')).toBeInTheDocument();
    expect(screen.getByText(/Token usage unavailable in mock mode/i)).toBeInTheDocument();
  });
});
