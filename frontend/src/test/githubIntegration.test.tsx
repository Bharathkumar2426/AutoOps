import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { GitHubRepositoriesPanel } from '@/features/projects/GitHubRepositoriesPanel';
import { githubService } from '@/services/githubService';

function wrap(ui: React.ReactElement) {
  const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(<QueryClientProvider client={qc}>{ui}</QueryClientProvider>);
}

describe('GitHubRepositoriesPanel (Phase 13.1)', () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  it('connects GitHub account, associates repository, and triggers ingestion', async () => {
    const statusSpy = vi
      .spyOn(githubService, 'getConnectionStatus')
      .mockResolvedValueOnce({ connected: false, connection: null })
      .mockResolvedValue({
        connected: true,
        connection: {
          id: 'conn-1',
          github_user_id: '999',
          github_login: 'acme-dev',
          auth_type: 'fine_grained_pat',
          token_hint: 'gith...7890',
          scopes: ['repo'],
          status: 'active',
          connected_at: '2026-12-10T10:00:00Z',
          last_verified_at: '2026-12-10T10:00:00Z',
        },
      });

    const connectSpy = vi.spyOn(githubService, 'connectGitHub').mockResolvedValue({
      connected: true,
      connection: {
        id: 'conn-1',
        github_user_id: '999',
        github_login: 'acme-dev',
        auth_type: 'fine_grained_pat',
        token_hint: 'gith...7890',
        scopes: ['repo'],
        status: 'active',
        connected_at: '2026-12-10T10:00:00Z',
        last_verified_at: '2026-12-10T10:00:00Z',
      },
    });

    vi.spyOn(githubService, 'listAccessibleRepos').mockResolvedValue([
      {
        github_repo_id: 101,
        full_name: 'acme/payment-service',
        owner: 'acme',
        name: 'payment-service',
        default_branch: 'main',
        is_private: true,
        html_url: 'https://github.com/acme/payment-service',
        description: 'Payment service',
        language: 'Python',
        size_kb: 120,
      },
    ]);

    vi.spyOn(githubService, 'listProjectRepos')
      .mockResolvedValueOnce([])
      .mockResolvedValue([
        {
          id: 'repo-1',
          project_id: 'proj-1',
          connection_id: 'conn-1',
          github_repo_id: 101,
          full_name: 'acme/payment-service',
          owner: 'acme',
          name: 'payment-service',
          default_branch: 'main',
          selected_branch: 'main',
          is_private: true,
          html_url: 'https://github.com/acme/payment-service',
          description: 'Payment service',
          ingestion_status: 'not_indexed',
          last_commit_sha: null,
          last_indexed_at: null,
          indexed_files_count: 0,
          indexed_chunks_count: 0,
          skipped_files_count: 0,
          total_bytes_indexed: 0,
          last_error: null,
          repo_metadata: {},
          created_at: '2026-12-10T10:00:00Z',
          updated_at: '2026-12-10T10:00:00Z',
        },
      ]);

    const assocSpy = vi.spyOn(githubService, 'connectRepoToProject').mockResolvedValue({
      id: 'repo-1',
      project_id: 'proj-1',
      connection_id: 'conn-1',
      github_repo_id: 101,
      full_name: 'acme/payment-service',
      owner: 'acme',
      name: 'payment-service',
      default_branch: 'main',
      selected_branch: 'main',
      is_private: true,
      html_url: 'https://github.com/acme/payment-service',
      description: 'Payment service',
      ingestion_status: 'not_indexed',
      last_commit_sha: null,
      last_indexed_at: null,
      indexed_files_count: 0,
      indexed_chunks_count: 0,
      skipped_files_count: 0,
      total_bytes_indexed: 0,
      last_error: null,
      repo_metadata: {},
      created_at: '2026-12-10T10:00:00Z',
      updated_at: '2026-12-10T10:00:00Z',
    });

    const ingestSpy = vi.spyOn(githubService, 'ingestProjectRepo').mockResolvedValue({
      id: 'repo-1',
      project_id: 'proj-1',
      connection_id: 'conn-1',
      github_repo_id: 101,
      full_name: 'acme/payment-service',
      owner: 'acme',
      name: 'payment-service',
      default_branch: 'main',
      selected_branch: 'main',
      is_private: true,
      html_url: 'https://github.com/acme/payment-service',
      description: 'Payment service',
      ingestion_status: 'completed',
      last_commit_sha: 'abcdef123456',
      last_indexed_at: '2026-12-10T10:05:00Z',
      indexed_files_count: 12,
      indexed_chunks_count: 28,
      skipped_files_count: 3,
      total_bytes_indexed: 4096,
      last_error: null,
      repo_metadata: {},
      created_at: '2026-12-10T10:00:00Z',
      updated_at: '2026-12-10T10:05:00Z',
    });

    wrap(<GitHubRepositoriesPanel projectId="proj-1" />);

    const input = await screen.findByPlaceholderText(/github_pat_/i);
    fireEvent.change(input, { target: { value: 'github_pat_test_1234567890' } });
    fireEvent.click(screen.getByRole('button', { name: /Connect GitHub/i }));

    await waitFor(() => expect(connectSpy).toHaveBeenCalledTimes(1));
    expect(statusSpy).toHaveBeenCalled();

    const connectRepoBtn = await screen.findByRole('button', { name: /Connect to Project/i });
    fireEvent.click(connectRepoBtn);
    await waitFor(() => expect(assocSpy).toHaveBeenCalledTimes(1));

    const ingestBtn = await screen.findByRole('button', { name: /^Ingest$/i });
    fireEvent.click(ingestBtn);
    await waitFor(() => expect(ingestSpy).toHaveBeenCalledTimes(1));
  });
});
