import type {
  AgentRunResponse,
  InvestigateTaskRequest,
  TaskCreateRequest,
  TaskResponse,
  TaskUpdateRequest,
} from '@/types/workflow';
import { apiClient } from './apiClient';

export const taskService = {
  async listProjectTasks(
    projectId: string,
    params?: { status?: string; task_type?: string; limit?: number; offset?: number },
  ): Promise<TaskResponse[]> {
    const res = await apiClient.get<TaskResponse[]>(`/api/v1/projects/${projectId}/tasks`, {
      params,
    });
    return res.data;
  },

  async getTask(taskId: string): Promise<TaskResponse> {
    const res = await apiClient.get<TaskResponse>(`/api/v1/tasks/${taskId}`);
    return res.data;
  },

  async createTask(projectId: string, payload: TaskCreateRequest): Promise<TaskResponse> {
    const res = await apiClient.post<TaskResponse>(`/api/v1/projects/${projectId}/tasks`, payload);
    return res.data;
  },

  async updateTask(taskId: string, payload: TaskUpdateRequest): Promise<TaskResponse> {
    const res = await apiClient.patch<TaskResponse>(`/api/v1/tasks/${taskId}`, payload);
    return res.data;
  },

  async investigateTask(
    taskId: string,
    payload?: InvestigateTaskRequest,
  ): Promise<AgentRunResponse> {
    const res = await apiClient.post<AgentRunResponse>(
      `/api/v1/tasks/${taskId}/investigate`,
      payload ?? {},
    );
    return res.data;
  },

  async listTaskRuns(
    taskId: string,
    params?: { limit?: number; offset?: number },
  ): Promise<AgentRunResponse[]> {
    const res = await apiClient.get<AgentRunResponse[]>(`/api/v1/tasks/${taskId}/runs`, {
      params,
    });
    return res.data;
  },

  async getAgentRun(runId: string): Promise<AgentRunResponse> {
    const res = await apiClient.get<AgentRunResponse>(`/api/v1/runs/${runId}`);
    return res.data;
  },
};
