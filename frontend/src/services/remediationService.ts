import type { RemediationResponse } from '@/types/remediation';
import { apiClient } from './apiClient';

export const remediationService = {
  async listRemediations(projectId: string): Promise<RemediationResponse[]> {
    const res = await apiClient.get<RemediationResponse[]>(
      `/api/v1/projects/${projectId}/remediations`,
    );
    return res.data;
  },

  async proposeRemediation(
    projectId: string,
    payload: { report_id: string; target_file_path?: string },
  ): Promise<RemediationResponse> {
    const res = await apiClient.post<RemediationResponse>(
      `/api/v1/projects/${projectId}/remediations/propose`,
      payload,
    );
    return res.data;
  },

  async decideRemediation(
    projectId: string,
    remediationId: string,
    decision: 'approve' | 'reject' | 'cancel',
    reason?: string,
  ): Promise<RemediationResponse> {
    const res = await apiClient.post<RemediationResponse>(
      `/api/v1/projects/${projectId}/remediations/${remediationId}/decision`,
      { decision, reason },
    );
    return res.data;
  },

  async applyRemediation(projectId: string, remediationId: string): Promise<RemediationResponse> {
    const res = await apiClient.post<RemediationResponse>(
      `/api/v1/projects/${projectId}/remediations/${remediationId}/apply`,
      {},
    );
    return res.data;
  },

  async rollbackRemediation(
    projectId: string,
    remediationId: string,
  ): Promise<RemediationResponse> {
    const res = await apiClient.post<RemediationResponse>(
      `/api/v1/projects/${projectId}/remediations/${remediationId}/rollback`,
      {},
    );
    return res.data;
  },
};
