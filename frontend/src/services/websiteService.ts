import type {
  ProjectWebsiteResponse,
  WebsiteAnalysisRunResponse,
  WebsitePageResponse,
} from '@/types/website';
import { apiClient } from './apiClient';

export const websiteService = {
  async registerWebsite(projectId: string, url: string): Promise<ProjectWebsiteResponse> {
    const res = await apiClient.post<ProjectWebsiteResponse>(
      `/api/v1/projects/${projectId}/websites`,
      { url },
    );
    return res.data;
  },

  async listProjectWebsites(projectId: string): Promise<ProjectWebsiteResponse[]> {
    const res = await apiClient.get<ProjectWebsiteResponse[]>(
      `/api/v1/projects/${projectId}/websites`,
    );
    return res.data;
  },

  async getProjectWebsite(projectId: string, websiteId: string): Promise<ProjectWebsiteResponse> {
    const res = await apiClient.get<ProjectWebsiteResponse>(
      `/api/v1/projects/${projectId}/websites/${websiteId}`,
    );
    return res.data;
  },

  async removeProjectWebsite(
    projectId: string,
    websiteId: string,
  ): Promise<{ deleted: boolean; website_id: string }> {
    const res = await apiClient.delete<{ deleted: boolean; website_id: string }>(
      `/api/v1/projects/${projectId}/websites/${websiteId}`,
    );
    return res.data;
  },

  async startAnalysis(
    projectId: string,
    websiteId: string,
    options?: { max_pages?: number; max_depth?: number },
  ): Promise<WebsiteAnalysisRunResponse> {
    const res = await apiClient.post<WebsiteAnalysisRunResponse>(
      `/api/v1/projects/${projectId}/websites/${websiteId}/analyze`,
      options ?? {},
    );
    return res.data;
  },

  async listAnalyses(
    projectId: string,
    websiteId: string,
  ): Promise<WebsiteAnalysisRunResponse[]> {
    const res = await apiClient.get<WebsiteAnalysisRunResponse[]>(
      `/api/v1/projects/${projectId}/websites/${websiteId}/analyses`,
    );
    return res.data;
  },

  async getAnalysis(
    projectId: string,
    websiteId: string,
    analysisId: string,
  ): Promise<WebsiteAnalysisRunResponse> {
    const res = await apiClient.get<WebsiteAnalysisRunResponse>(
      `/api/v1/projects/${projectId}/websites/${websiteId}/analyses/${analysisId}`,
    );
    return res.data;
  },

  async listDiscoveredPages(
    projectId: string,
    websiteId: string,
    analysisRunId?: string,
  ): Promise<WebsitePageResponse[]> {
    const res = await apiClient.get<WebsitePageResponse[]>(
      `/api/v1/projects/${projectId}/websites/${websiteId}/pages`,
      { params: analysisRunId ? { analysis_run_id: analysisRunId } : undefined },
    );
    return res.data;
  },
};
