import { describe, expect, it, vi, beforeEach } from 'vitest';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { RemediationPanel } from '@/features/projects/RemediationPanel';
import { remediationService } from '@/services/remediationService';
import type { RemediationResponse } from '@/types/remediation';

vi.mock('@/services/remediationService', () => ({
  remediationService: {
    listRemediations: vi.fn(),
    decideRemediation: vi.fn(),
    applyRemediation: vi.fn(),
    rollbackRemediation: vi.fn(),
  },
}));

const pendingItem: RemediationResponse = {
  id: 'rem-1',
  project_id: 'proj-1',
  task_id: 'task-1',
  report_id: 'rep-1',
  approval_request_id: 'app-1',
  status: 'pending_approval',
  target_file_path: 'db_pool.py',
  original_file_hash: 'abc123',
  root_cause_summary: 'Added bounded timeout',
  proposed_fix_rationale: 'Added bounded 30s timeout',
  expected_outcome: 'Prevents hangs',
  risks_summary: 'Low risk',
  unified_diff: '--- a/db_pool.py\n+++ b/db_pool.py\n-def f(timeout=None):\n+def f(timeout=30):',
  validation_status: 'partial',
  validation_results: { passed: ['python_syntax'], unavailable: ['pytest'] },
  execution_result: {},
  rollback_result: {},
  decision_reason: null,
  decided_at: null,
  applied_at: null,
  rolled_back_at: null,
  expires_at: null,
  created_at: '2026-12-11T12:00:00Z',
  updated_at: '2026-12-11T12:00:00Z',
};

function renderPanel() {
  const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <QueryClientProvider client={qc}>
      <RemediationPanel projectId="proj-1" />
    </QueryClientProvider>,
  );
}

describe('RemediationPanel (Phase 13.6)', () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it('renders proposal diff, approves, applies, and rolls back', async () => {
    vi.mocked(remediationService.listRemediations)
      .mockResolvedValueOnce([pendingItem])
      .mockResolvedValueOnce([{ ...pendingItem, status: 'approved' }])
      .mockResolvedValueOnce([{ ...pendingItem, status: 'applied' }])
      .mockResolvedValue([{ ...pendingItem, status: 'rolled_back' }]);

    vi.mocked(remediationService.decideRemediation).mockResolvedValue({
      ...pendingItem,
      status: 'approved',
    });
    vi.mocked(remediationService.applyRemediation).mockResolvedValue({
      ...pendingItem,
      status: 'applied',
    });
    vi.mocked(remediationService.rollbackRemediation).mockResolvedValue({
      ...pendingItem,
      status: 'rolled_back',
    });

    renderPanel();

    expect(await screen.findByText(/added bounded 30s timeout/i)).toBeInTheDocument();
    expect(screen.getByText(/\+def f\(timeout=30\):/i)).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: /approve fix/i }));
    await waitFor(() =>
      expect(remediationService.decideRemediation).toHaveBeenCalledWith(
        'proj-1',
        'rem-1',
        'approve',
      ),
    );

    fireEvent.click(await screen.findByRole('button', { name: /apply approved patch/i }));
    await waitFor(() =>
      expect(remediationService.applyRemediation).toHaveBeenCalledWith('proj-1', 'rem-1'),
    );

    fireEvent.click(await screen.findByRole('button', { name: /rollback patch/i }));
    await waitFor(() =>
      expect(remediationService.rollbackRemediation).toHaveBeenCalledWith('proj-1', 'rem-1'),
    );
  });

  it('renders empty state when no remediation proposals exist', async () => {
    vi.mocked(remediationService.listRemediations).mockResolvedValue([]);
    renderPanel();
    expect(await screen.findByText(/no remediation proposals yet/i)).toBeInTheDocument();
  });
});
