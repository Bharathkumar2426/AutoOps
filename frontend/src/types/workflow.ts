export type ProjectStatus = 'active' | 'paused' | 'archived';

export type TaskPriority = 'low' | 'medium' | 'high' | 'critical';

export type TaskStatus =
  | 'pending'
  | 'in_progress'
  | 'awaiting_approval'
  | 'completed'
  | 'failed'
  | 'cancelled';

export type EngineeringTaskType =
  | 'bug_investigation'
  | 'log_analysis'
  | 'root_cause_analysis'
  | 'performance_investigation'
  | 'code_analysis'
  | 'test_failure'
  | 'debugging';

export interface ProjectCreateRequest {
  name: string;
  description?: string | null;
  repository_url?: string | null;
}

export interface ProjectUpdateRequest {
  name?: string;
  description?: string | null;
  repository_url?: string | null;
  status?: string;
}

export interface ProjectResponse {
  id: string;
  name: string;
  description?: string | null;
  repository_url?: string | null;
  owner_user_id: string;
  status: string;
  created_at: string;
  updated_at: string;
}

export interface WorkspaceCreateRequest {
  name: string;
  description?: string | null;
  configuration?: Record<string, unknown>;
}

export interface WorkspaceResponse {
  id: string;
  project_id: string;
  name: string;
  description?: string | null;
  configuration: Record<string, unknown>;
  created_at: string;
  updated_at: string;
}

export interface TaskCreateRequest {
  title: string;
  description?: string | null;
  task_type: string;
  workspace_id?: string | null;
  priority?: string;
}

export interface TaskUpdateRequest {
  title?: string;
  description?: string | null;
  priority?: string;
  status?: string;
}

export interface TaskResponse {
  id: string;
  project_id: string;
  workspace_id?: string | null;
  title: string;
  description?: string | null;
  task_type: string;
  priority: string;
  status: string;
  created_at: string;
  updated_at: string;
}

export interface ProposedPatchInput {
  requested_action?: string;
  file_path: string;
  modified_content: string;
  summary: string;
  explanation?: string | null;
  expected_impact?: string | null;
}

export interface InvestigateTaskRequest {
  proposed_patch?: ProposedPatchInput | null;
  simulate_failure?: boolean;
}

export interface AgentRunResponse {
  id: string;
  task_id: string;
  project_id: string;
  agent_name: string;
  execution_status: string;
  provider_info: Record<string, unknown>;
  input_summary?: string | null;
  output_summary?: string | null;
  execution_metadata: Record<string, unknown>;
  started_at?: string | null;
  completed_at?: string | null;
  error_info?: string | null;
  created_at: string;
  updated_at: string;
}

export interface InvestigationReportResponse {
  id: string;
  project_id: string;
  task_id: string;
  agent_run_id?: string | null;
  report_type: string;
  title: string;
  summary: string;
  findings: unknown[];
  evidence_references: unknown[];
  recommendations: unknown[];
  confidence_score?: number | null;
  report_metadata: Record<string, unknown>;
  created_at: string;
}

export interface ApprovalDecisionRequest {
  decision: 'approved' | 'rejected';
}

export interface ApprovalResponse {
  id: string;
  task_id: string;
  agent_run_id?: string | null;
  requested_action: string;
  proposed_changes_summary: string;
  approval_status: string;
  requested_at: string;
  reviewed_at?: string | null;
  reviewer_reference?: string | null;
  action_payload: Record<string, unknown>;
  execution_result?: Record<string, unknown> | null;
  consumed_at?: string | null;
}

export interface AuditEventResponse {
  id: string;
  project_id?: string | null;
  task_id?: string | null;
  actor_reference: string;
  action: string;
  resource_type: string;
  resource_id: string;
  event_details: Record<string, unknown>;
  timestamp: string;
}

export interface ProjectMemberResponse {
  id: string;
  project_id: string;
  user_id: string;
  role: string;
  created_at: string;
}
