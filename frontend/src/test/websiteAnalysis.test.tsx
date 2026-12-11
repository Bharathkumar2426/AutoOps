import { describe, expect, it, vi, beforeEach } from 'vitest';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { WebsitesPanel } from '@/features/projects/WebsitesPanel';
import { websiteService } from '@/services/websiteService';
import type { ProjectWebsiteResponse } from '@/types/website';

vi.mock('@/services/websiteService', () => ({
  websiteService: {
    listProjectWebsites: vi.fn(),
    registerWebsite: vi.fn(),
    startAnalysis: vi.fn(),
    listAnalyses: vi.fn(),
    listDiscoveredPages: vi.fn(),
    removeProjectWebsite: vi.fn(),
  },
}));

const sampleSite: ProjectWebsiteResponse = {
  id: 'web-1',
  project_id: 'proj-1',
  submitted_url: 'https://acme.example.com',
  normalized_url: 'https://acme.example.com/',
  domain: 'acme.example.com',
  scheme: 'https',
  title: 'Acme Engineering Portal',
  description: 'Acme docs',
  canonical_url: 'https://acme.example.com/',
  analysis_status: 'completed',
  last_analysis_id: 'run-1',
  last_analyzed_at: '2026-12-11T10:00:00Z',
  discovered_pages_count: 2,
  indexed_chunks_count: 3,
  last_error: null,
  website_metadata: {
    technologies: [{ name: 'Next.js', evidence: 'Found __NEXT_DATA__', confidence: 'high' }],
  },
  created_at: '2026-12-11T09:50:00Z',
  updated_at: '2026-12-11T10:00:00Z',
};

function renderPanel() {
  const qc = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  return render(
    <QueryClientProvider client={qc}>
      <WebsitesPanel projectId="proj-1" />
    </QueryClientProvider>,
  );
}

describe('WebsitesPanel (Phase 13.2)', () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it('renders empty state and validates URL input before submission', async () => {
    vi.mocked(websiteService.listProjectWebsites).mockResolvedValue([]);
    renderPanel();

    expect(await screen.findByText(/no websites registered yet/i)).toBeInTheDocument();

    const input = screen.getByLabelText(/website url/i);
    fireEvent.change(input, { target: { value: 'ftp://invalid.local' } });
    fireEvent.submit(input.closest('form')!);

    expect(await screen.findByText(/must start with http:\/\/ or https:\/\//i)).toBeInTheDocument();
    expect(websiteService.registerWebsite).not.toHaveBeenCalled();
  });

  it('registers a website, renders discovery results, re-analyzes, and removes it', async () => {
    vi.mocked(websiteService.listProjectWebsites)
      .mockResolvedValueOnce([])
      .mockResolvedValue([sampleSite]);
    vi.mocked(websiteService.registerWebsite).mockResolvedValue(sampleSite);
    vi.mocked(websiteService.listAnalyses).mockResolvedValue([
      {
        id: 'run-1',
        website_id: 'web-1',
        project_id: 'proj-1',
        status: 'completed',
        max_pages: 20,
        max_depth: 2,
        pages_discovered: 2,
        pages_failed: 0,
        total_bytes_fetched: 2048,
        indexed_chunks_count: 3,
        structured_summary: {},
        warnings: ['SPA warning example'],
        error_message: null,
        rag_index_ref: 'website:proj-1:web-1',
        started_at: '2026-12-11T09:59:00Z',
        completed_at: '2026-12-11T10:00:00Z',
        created_at: '2026-12-11T09:59:00Z',
        updated_at: '2026-12-11T10:00:00Z',
      },
    ]);
    vi.mocked(websiteService.listDiscoveredPages).mockResolvedValue([
      {
        id: 'page-1',
        website_id: 'web-1',
        analysis_run_id: 'run-1',
        project_id: 'proj-1',
        url: 'https://acme.example.com/',
        canonical_url: 'https://acme.example.com/',
        status_code: 200,
        content_type: 'text/html',
        depth: 0,
        title: 'Acme Home',
        meta_description: 'Home',
        page_category: 'landing',
        category_evidence: ['Root path'],
        headings: [{ level: 'h1', text: 'Welcome' }],
        internal_links: ['https://acme.example.com/docs'],
        external_links: [],
        navigation_items: [],
        images: [],
        forms: [],
        technology_indicators: [],
        sanitized_text_excerpt: 'Welcome to Acme',
        chunk_count: 1,
        fetched_at: '2026-12-11T10:00:00Z',
      },
    ]);
    vi.mocked(websiteService.startAnalysis).mockResolvedValue({
      id: 'run-2',
      website_id: 'web-1',
      project_id: 'proj-1',
      status: 'queued',
      max_pages: 20,
      max_depth: 2,
      pages_discovered: 0,
      pages_failed: 0,
      total_bytes_fetched: 0,
      indexed_chunks_count: 0,
      structured_summary: {},
      warnings: [],
      error_message: null,
      rag_index_ref: 'website:proj-1:web-1',
      started_at: null,
      completed_at: null,
      created_at: '2026-12-11T10:05:00Z',
      updated_at: '2026-12-11T10:05:00Z',
    });
    vi.mocked(websiteService.removeProjectWebsite).mockResolvedValue({
      deleted: true,
      website_id: 'web-1',
    });

    renderPanel();
    expect(await screen.findByText(/no websites registered yet/i)).toBeInTheDocument();

    const input = screen.getByLabelText(/website url/i);
    fireEvent.change(input, { target: { value: 'https://acme.example.com' } });
    fireEvent.click(screen.getByRole('button', { name: /add website/i }));

    await waitFor(() => expect(websiteService.registerWebsite).toHaveBeenCalledWith('proj-1', 'https://acme.example.com'));
    expect(await screen.findByText('Acme Home')).toBeInTheDocument();
    expect(screen.getByText(/next\.js \(high\)/i)).toBeInTheDocument();
    expect(screen.getByText(/spa warning example/i)).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: /re-analyze/i }));
    await waitFor(() => expect(websiteService.startAnalysis).toHaveBeenCalledWith('proj-1', 'web-1'));

    fireEvent.click(screen.getByLabelText(/remove acme\.example\.com/i));
    fireEvent.click(screen.getByRole('button', { name: /confirm remove/i }));
    await waitFor(() => expect(websiteService.removeProjectWebsite).toHaveBeenCalledWith('proj-1', 'web-1'));
  });
});
