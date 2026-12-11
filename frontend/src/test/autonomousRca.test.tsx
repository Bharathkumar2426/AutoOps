import { describe, expect, it, vi, beforeEach } from 'vitest';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { MemoryRouter } from 'react-router-dom';
import { render, screen } from '@testing-library/react';
import { AutonomousRCAPanel } from '@/features/projects/AutonomousRCAPanel';
import { apiClient } from '@/services/apiClient';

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

function renderPanel() {
  const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <MemoryRouter>
      <QueryClientProvider client={qc}>
        <AutonomousRCAPanel projectId="proj-1" />
      </QueryClientProvider>
    </MemoryRouter>,
  );
}

describe('AutonomousRCAPanel (Phase 13.5)', () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it('renders ranked hypotheses, confidence, and safety-classified recommendations', async () => {
    vi.mocked(apiClient.get).mockResolvedValue({
      data: {
        project_id: 'proj-1',
        latest_report_id: 'rep-1',
        latest_report_title: 'DB Pool Report',
        autonomous_rca: {
          correlation_note: 'Correlated signals indicate association.',
          timeline: [],
          ranked_hypotheses: [
            {
              hypothesis_id: 'hyp_database',
              title: 'Database connectivity or connection-pool saturation',
              category: 'database',
              classification: 'inferred_hypothesis',
              confidence: 0.85,
              confidence_explanation: 'Scored from DB logs and incidents.',
              supporting_evidence: ['log:1'],
              contradicting_evidence: [],
            },
          ],
          prioritized_recommendations: [
            {
              priority: 'high',
              action: 'Inspect database connection pool saturation.',
              rationale: 'DB errors ranked highest.',
              safety_classification: 'safe_diagnostic',
            },
          ],
          missing_evidence: [],
          unresolved_questions: [],
        },
      },
    } as never);

    renderPanel();

    expect(
      await screen.findByText(/database connectivity or connection-pool saturation/i),
    ).toBeInTheDocument();
    expect(screen.getByText(/85% confidence/i)).toBeInTheDocument();
    expect(screen.getByText(/safe_diagnostic/i)).toBeInTheDocument();
    expect(screen.getByRole('link', { name: /latest report/i })).toHaveAttribute(
      'href',
      '/reports/rep-1',
    );
  });

  it('renders error state when autonomous summary fails', async () => {
    vi.mocked(apiClient.get).mockRejectedValue(new Error('RCA endpoint unavailable'));
    renderPanel();
    expect(await screen.findByText(/rca endpoint unavailable/i)).toBeInTheDocument();
  });
});
