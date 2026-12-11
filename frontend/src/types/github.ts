export interface GitHubConnectionInfo {
  id: string;
  github_user_id: string;
  github_login: string;
  auth_type: 'fine_grained_pat' | 'pat' | 'oauth';
  token_hint: string;
  scopes: string[];
  status: string;
  connected_at: string;
  last_verified_at: string | null;
}

export interface GitHubConnectionStatusResponse {
  connected: boolean;
  connection: GitHubConnectionInfo | null;
}

export interface GitHubAccessibleRepo {
  github_repo_id: number;
  full_name: string;
  owner: string;
  name: string;
  default_branch: string;
  is_private: boolean;
  html_url: string | null;
  description: string | null;
  language: string | null;
  size_kb: number;
}

export interface GitHubBranch {
  name: string;
  commit_sha: string;
  protected: boolean;
}

export interface ConnectedRepositoryResponse {
  id: string;
  project_id: string;
  connection_id: string | null;
  github_repo_id: number;
  full_name: string;
  owner: string;
  name: string;
  default_branch: string;
  selected_branch: string;
  is_private: boolean;
  html_url: string | null;
  description: string | null;
  ingestion_status: 'not_indexed' | 'queued' | 'indexing' | 'completed' | 'failed';
  last_commit_sha: string | null;
  last_indexed_at: string | null;
  indexed_files_count: number;
  indexed_chunks_count: number;
  skipped_files_count: number;
  total_bytes_indexed: number;
  last_error: string | null;
  repo_metadata: Record<string, unknown>;
  created_at: string;
  updated_at: string;
}
