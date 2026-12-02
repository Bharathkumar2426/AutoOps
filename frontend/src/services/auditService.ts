import type { AuditEventResponse } from '@/types/workflow';
import { apiClient } from './apiClient';

export const auditService = {
  async listProjectAuditEvents(
    projectId: string,
    params?: { action?: string; resource_type?: string; limit?: number; offset?: number },
  ): Promise<AuditEventResponse[]> {
    const res = await apiClient.get<AuditEventResponse[]>(
      `/api/v1/projects/${projectId}/audit-events`,
      { params },
    );
    return res.data;
  },
};
