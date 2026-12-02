import type {
  BackendStatusResponse,
  HealthResponse,
  VersionedHealthResponse,
} from '@/types/api';
import { apiClient } from './apiClient';

export const systemService = {
  async getHealth(): Promise<HealthResponse> {
    const res = await apiClient.get<HealthResponse>('/health');
    return res.data;
  },

  async getV1Health(): Promise<VersionedHealthResponse> {
    const res = await apiClient.get<VersionedHealthResponse>('/api/v1/health');
    return res.data;
  },

  async getSystemStatus(): Promise<BackendStatusResponse> {
    const res = await apiClient.get<BackendStatusResponse>('/api/v1/status');
    return res.data;
  },
};
