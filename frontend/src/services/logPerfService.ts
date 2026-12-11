import type {
  LogAnomalyItem,
  LogEntryResponse,
  LogErrorGroup,
  PerformanceAnalysisResponse,
  PerformanceTestRunResponse,
} from '@/types/logPerf';
import { apiClient } from './apiClient';

export const logPerfService = {
  async ingestLogs(
    projectId: string,
    entries: string[],
    sourceName = 'application',
  ): Promise<{ ingested_count: number; malformed_skipped: number }> {
    const res = await apiClient.post<{ ingested_count: number; malformed_skipped: number }>(
      `/api/v1/projects/${projectId}/logs/ingest`,
      { entries, source_name: sourceName, source_type: 'application' },
    );
    return res.data;
  },

  async searchLogs(
    projectId: string,
    params?: { severity?: string; query?: string; limit?: number },
  ): Promise<{ total: number; items: LogEntryResponse[] }> {
    const res = await apiClient.get<{ total: number; items: LogEntryResponse[] }>(
      `/api/v1/projects/${projectId}/logs`,
      { params },
    );
    return res.data;
  },

  async getErrorGroups(projectId: string): Promise<LogErrorGroup[]> {
    const res = await apiClient.get<LogErrorGroup[]>(
      `/api/v1/projects/${projectId}/logs/error-groups`,
    );
    return res.data;
  },

  async getAnomalies(
    projectId: string,
  ): Promise<{ total_logs_analyzed: number; error_count: number; anomalies: LogAnomalyItem[] }> {
    const res = await apiClient.get<{
      total_logs_analyzed: number;
      error_count: number;
      anomalies: LogAnomalyItem[];
    }>(`/api/v1/projects/${projectId}/logs/anomalies`);
    return res.data;
  },

  async getPerformanceAnalysis(projectId: string): Promise<PerformanceAnalysisResponse> {
    const res = await apiClient.get<PerformanceAnalysisResponse>(
      `/api/v1/projects/${projectId}/performance/analysis`,
    );
    return res.data;
  },

  async listPerformanceTests(projectId: string): Promise<PerformanceTestRunResponse[]> {
    const res = await apiClient.get<PerformanceTestRunResponse[]>(
      `/api/v1/projects/${projectId}/performance/tests`,
    );
    return res.data;
  },

  async startPerformanceTest(
    projectId: string,
    payload: {
      target_type: 'registered_website' | 'internal_health';
      website_id?: string;
      total_requests: number;
      concurrency: number;
    },
  ): Promise<PerformanceTestRunResponse> {
    const res = await apiClient.post<PerformanceTestRunResponse>(
      `/api/v1/projects/${projectId}/performance/tests`,
      payload,
    );
    return res.data;
  },
};
