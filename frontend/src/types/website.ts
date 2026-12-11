export type WebsiteAnalysisStatus = 'pending' | 'queued' | 'running' | 'completed' | 'failed';

export interface ProjectWebsiteResponse {
  id: string;
  project_id: string;
  submitted_url: string;
  normalized_url: string;
  domain: string;
  scheme: string;
  title: string | null;
  description: string | null;
  canonical_url: string | null;
  analysis_status: WebsiteAnalysisStatus;
  last_analysis_id: string | null;
  last_analyzed_at: string | null;
  discovered_pages_count: number;
  indexed_chunks_count: number;
  last_error: string | null;
  website_metadata: {
    technologies?: Array<{ name: string; evidence: string; confidence: string }>;
    page_categories?: Record<string, number>;
    robots_status?: string;
    sitemap_status?: string;
  };
  created_at: string;
  updated_at: string;
}

export interface WebsiteAnalysisRunResponse {
  id: string;
  website_id: string;
  project_id: string;
  status: 'queued' | 'running' | 'completed' | 'failed';
  max_pages: number;
  max_depth: number;
  pages_discovered: number;
  pages_failed: number;
  total_bytes_fetched: number;
  indexed_chunks_count: number;
  structured_summary: {
    website_identity?: {
      url: string;
      domain: string;
      title?: string | null;
      description?: string | null;
      canonical_url?: string | null;
    };
    page_categories?: Record<string, number>;
    technology_indicators?: Array<{ name: string; evidence: string; confidence: string }>;
    forms_detected?: number;
    robots_txt?: { status: string; disallowed_count: number };
    sitemap?: { status: string; urls_discovered: number };
    crawl_stats?: {
      pages_discovered: number;
      pages_failed: number;
      total_bytes_fetched: number;
      max_pages: number;
      max_depth: number;
    };
  };
  warnings: string[];
  error_message: string | null;
  rag_index_ref: string | null;
  started_at: string | null;
  completed_at: string | null;
  created_at: string;
  updated_at: string;
}

export interface WebsitePageResponse {
  id: string;
  website_id: string;
  analysis_run_id: string;
  project_id: string;
  url: string;
  canonical_url: string | null;
  status_code: number | null;
  content_type: string | null;
  depth: number;
  title: string | null;
  meta_description: string | null;
  page_category: string;
  category_evidence: string[];
  headings: Array<{ level: string; text: string }>;
  internal_links: string[];
  external_links: string[];
  navigation_items: Array<{ label: string; url: string }>;
  images: Array<{ src: string; alt: string }>;
  forms: Array<{ action: string; method: string; fields: Array<{ name: string; type: string }> }>;
  technology_indicators: Array<{ name: string; evidence: string; confidence: string }>;
  sanitized_text_excerpt: string | null;
  chunk_count: number;
  fetched_at: string;
}
