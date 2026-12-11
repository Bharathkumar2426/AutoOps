import type { MonitoringIncidentResponse, MonitoringOverviewResponse } from '@/types/monitoring';
import { apiClient } from './apiClient';

export const monitoringService = {
  async getProjectOverview(
    projectId: string,
    historyLimit = 20,
  ): Promise<MonitoringOverviewResponse> {
    const res = await apiClient.get<MonitoringOverviewResponse>(
      `/api/v1/projects/${projectId}/monitoring/overview`,
      { params: { history_limit: historyLimit } },
    );
    return res.data;
  },

  async listIncidents(
    projectId: string,
    status?: 'open' | 'resolved',
  ): Promise<MonitoringIncidentResponse[]> {
    const res = await apiClient.get<MonitoringIncidentResponse[]>(
      `/api/v1/projects/${projectId}/monitoring/incidents`,
      { params: status ? { status } : undefined },
    );
    return res.data;
  },

  async evaluateNow(projectId: string): Promise<{ evaluated: boolean; overall_status: string }> {
    const res = await apiClient.post<{ evaluated: boolean; overall_status: string }>(
      `/api/v1/projects/${projectId}/monitoring/evaluate`,
      {},
    );
    return res.data;
  },
};
