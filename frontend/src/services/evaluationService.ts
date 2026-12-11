import type {
  AgentDatasetSummary,
  AgentEvaluationCreateRequest,
  EvaluationComparisonResponse,
  EvaluationRunResponse,
  RagDatasetSummary,
  RagEvaluationCreateRequest,
} from '@/types/evaluation';
import { apiClient } from './apiClient';

export const evaluationService = {
  async listRagDatasets(): Promise<RagDatasetSummary[]> {
    const res = await apiClient.get<RagDatasetSummary[]>('/api/v1/evaluations/datasets');
    return res.data;
  },

  async listAgentDatasets(): Promise<AgentDatasetSummary[]> {
    const res = await apiClient.get<AgentDatasetSummary[]>('/api/v1/evaluations/agent-datasets');
    return res.data;
  },

  async listProjectEvaluations(
    projectId: string,
    params?: { dataset_id?: string; limit?: number; offset?: number },
  ): Promise<EvaluationRunResponse[]> {
    const res = await apiClient.get<EvaluationRunResponse[]>(
      `/api/v1/projects/${projectId}/evaluations`,
      { params },
    );
    return res.data;
  },

  async getEvaluationRun(evaluationId: string): Promise<EvaluationRunResponse> {
    const res = await apiClient.get<EvaluationRunResponse>(`/api/v1/evaluations/${evaluationId}`);
    return res.data;
  },

  async runRagEvaluation(
    projectId: string,
    payload: RagEvaluationCreateRequest,
  ): Promise<EvaluationRunResponse> {
    const res = await apiClient.post<EvaluationRunResponse>(
      `/api/v1/projects/${projectId}/evaluations`,
      payload,
    );
    return res.data;
  },

  async runAgentEvaluation(
    projectId: string,
    payload: AgentEvaluationCreateRequest,
  ): Promise<EvaluationRunResponse> {
    const res = await apiClient.post<EvaluationRunResponse>(
      `/api/v1/projects/${projectId}/agent-evaluations`,
      payload,
    );
    return res.data;
  },

  async compareRagEvaluations(
    projectId: string,
    baselineId: string,
    candidateId: string,
  ): Promise<EvaluationComparisonResponse> {
    const res = await apiClient.get<EvaluationComparisonResponse>(
      `/api/v1/projects/${projectId}/evaluations/compare`,
      { params: { baseline_id: baselineId, candidate_id: candidateId } },
    );
    return res.data;
  },

  async compareAgentEvaluations(
    projectId: string,
    baselineId: string,
    candidateId: string,
  ): Promise<EvaluationComparisonResponse> {
    const res = await apiClient.get<EvaluationComparisonResponse>(
      `/api/v1/projects/${projectId}/agent-evaluations/compare`,
      { params: { baseline_id: baselineId, candidate_id: candidateId } },
    );
    return res.data;
  },
};
