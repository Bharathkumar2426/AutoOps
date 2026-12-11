export interface RemediationResponse {
  id: string;
  project_id: string;
  task_id: string;
  report_id: string;
  approval_request_id: string | null;
  status:
    | 'pending_approval'
    | 'approved'
    | 'rejected'
    | 'cancelled'
    | 'applied'
    | 'rolled_back'
    | 'failed'
    | 'expired';
  target_file_path: string;
  original_file_hash: string;
  root_cause_summary: string;
  proposed_fix_rationale: string;
  expected_outcome: string;
  risks_summary: string;
  unified_diff: string;
  validation_status: 'passed' | 'failed' | 'partial' | 'unavailable';
  validation_results: {
    passed?: string[];
    failed?: string[];
    skipped?: string[];
    unavailable?: string[];
  };
  execution_result: Record<string, unknown>;
  rollback_result: Record<string, unknown>;
  decision_reason: string | null;
  decided_at: string | null;
  applied_at: string | null;
  rolled_back_at: string | null;
  expires_at: string | null;
  created_at: string;
  updated_at: string;
}
