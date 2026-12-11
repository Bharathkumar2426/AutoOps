import type { InvestigationReportResponse } from '@/types/workflow';

export interface RagFindingItem {
  category: 'rag_evidence';
  statement: string;
  sources: string[];
}

export interface AgentSubtaskFinding {
  category: 'agent_subtask';
  subtask_id: string;
  title: string;
  assigned_role: string;
  status: string;
  details: Record<string, unknown>;
}

export interface SupportingEvidenceItem {
  source_file: string;
  chunk_id: string;
  score?: number;
  snippet: string;
}

export interface ParticipatingAgentInfo {
  name: string;
  role: string;
  status: string;
  capabilities?: string[];
}

export interface AutonomousHypothesis {
  hypothesis_id: string;
  title: string;
  category: string;
  classification: string;
  confidence: number;
  confidence_explanation: string;
  supporting_evidence: string[];
  contradicting_evidence: string[];
}

export interface AutonomousTimelineEvent {
  timestamp: string;
  source: string;
  event_type: string;
  severity: string;
  summary: string;
  reference: string;
}

export interface AutonomousRecommendation {
  priority: string;
  action: string;
  rationale: string;
  safety_classification: string;
}

export interface AutonomousRCAData {
  correlation_note: string;
  timeline: AutonomousTimelineEvent[];
  ranked_hypotheses: AutonomousHypothesis[];
  prioritized_recommendations: AutonomousRecommendation[];
  missing_evidence: string[];
  unresolved_questions: string[];
}

export interface ParsedReportData {
  taskDescription: string | null;
  ragFindings: RagFindingItem[];
  agentSubtasks: AgentSubtaskFinding[];
  otherFindings: unknown[];
  hypotheses: string[];
  supportingEvidence: SupportingEvidenceItem[];
  evidenceReferences: string[];
  recommendations: string[];
  limitations: string[];
  participatingAgents: ParticipatingAgentInfo[];
  providerInfo: {
    provider?: string;
    model?: string;
    simulated?: boolean;
  } | null;
  executionMetadata: {
    duration_seconds?: number;
    subtasks_total?: number;
    evidence_chunks_retrieved?: number;
  } | null;
  autonomousRca: AutonomousRCAData | null;
}

/**
 * Safely parses structured sections from backend InvestigationReportResponse
 * without fabricating missing values.
 */
export function parseInvestigationReport(report: InvestigationReportResponse): ParsedReportData {
  const meta = (report.report_metadata ?? {}) as Record<string, unknown>;

  const ragFindings: RagFindingItem[] = [];
  const agentSubtasks: AgentSubtaskFinding[] = [];
  const otherFindings: unknown[] = [];

  for (const item of report.findings ?? []) {
    if (item && typeof item === 'object') {
      const rec = item as Record<string, unknown>;
      if (rec.category === 'rag_evidence') {
        ragFindings.push({
          category: 'rag_evidence',
          statement: String(rec.statement ?? ''),
          sources: Array.isArray(rec.sources) ? rec.sources.map(String) : [],
        });
        continue;
      }
      if (rec.category === 'agent_subtask') {
        agentSubtasks.push({
          category: 'agent_subtask',
          subtask_id: String(rec.subtask_id ?? ''),
          title: String(rec.title ?? ''),
          assigned_role: String(rec.assigned_role ?? 'unknown'),
          status: String(rec.status ?? 'unknown'),
          details:
            rec.details && typeof rec.details === 'object'
              ? (rec.details as Record<string, unknown>)
              : {},
        });
        continue;
      }
    }
    otherFindings.push(item);
  }

  const rawEvidence = Array.isArray(meta.supporting_evidence) ? meta.supporting_evidence : [];
  const supportingEvidence: SupportingEvidenceItem[] = rawEvidence
    .filter((e): e is Record<string, unknown> => Boolean(e && typeof e === 'object'))
    .map((e) => ({
      source_file: String(e.source_file ?? 'unknown'),
      chunk_id: String(e.chunk_id ?? ''),
      score: typeof e.score === 'number' ? e.score : undefined,
      snippet: String(e.snippet ?? ''),
    }));

  const execMeta =
    meta.execution_metadata && typeof meta.execution_metadata === 'object'
      ? (meta.execution_metadata as Record<string, unknown>)
      : null;

  const rawAgents =
    execMeta && Array.isArray(execMeta.participating_agents)
      ? execMeta.participating_agents
      : [];
  const participatingAgents: ParticipatingAgentInfo[] = rawAgents
    .filter((a): a is Record<string, unknown> => Boolean(a && typeof a === 'object'))
    .map((a) => ({
      name: String(a.name ?? 'Agent'),
      role: String(a.role ?? 'unknown'),
      status: String(a.status ?? 'unknown'),
      capabilities: Array.isArray(a.capabilities) ? a.capabilities.map(String) : undefined,
    }));

  const provMeta =
    meta.provider_info && typeof meta.provider_info === 'object'
      ? (meta.provider_info as Record<string, unknown>)
      : null;

  return {
    taskDescription: typeof meta.task_description === 'string' ? meta.task_description : null,
    ragFindings,
    agentSubtasks,
    otherFindings,
    hypotheses: Array.isArray(meta.root_cause_hypotheses)
      ? meta.root_cause_hypotheses.map(String)
      : [],
    supportingEvidence,
    evidenceReferences: (report.evidence_references ?? []).map(String),
    recommendations: (report.recommendations ?? []).map(String),
    limitations: Array.isArray(meta.limitations) ? meta.limitations.map(String) : [],
    participatingAgents,
    providerInfo: provMeta
      ? {
          provider: typeof provMeta.provider === 'string' ? provMeta.provider : undefined,
          model: typeof provMeta.model === 'string' ? provMeta.model : undefined,
          simulated: typeof provMeta.simulated === 'boolean' ? provMeta.simulated : undefined,
        }
      : null,
    executionMetadata: execMeta
      ? {
          duration_seconds:
            typeof execMeta.duration_seconds === 'number' ? execMeta.duration_seconds : undefined,
          subtasks_total:
            typeof execMeta.subtasks_total === 'number' ? execMeta.subtasks_total : undefined,
          evidence_chunks_retrieved:
            typeof execMeta.evidence_chunks_retrieved === 'number'
              ? execMeta.evidence_chunks_retrieved
              : undefined,
        }
      : null,
    autonomousRca:
      meta.autonomous_rca && typeof meta.autonomous_rca === 'object'
        ? (meta.autonomous_rca as AutonomousRCAData)
        : null,
  };
}
