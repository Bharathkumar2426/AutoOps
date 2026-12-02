import type {
  ApprovalDecisionRequest,
  ApprovalResponse,
  InvestigationReportResponse,
} from '@/types/workflow';
import { apiClient } from './apiClient';

export const reportService = {
  async listProjectReports(
    projectId: string,
    params?: { report_type?: string; task_id?: string; limit?: number; offset?: number },
  ): Promise<InvestigationReportResponse[]> {
    const res = await apiClient.get<InvestigationReportResponse[]>(
      `/api/v1/projects/${projectId}/reports`,
      { params },
    );
    return res.data;
  },

  async listTaskReports(
    taskId: string,
    params?: { limit?: number; offset?: number },
  ): Promise<InvestigationReportResponse[]> {
    const res = await apiClient.get<InvestigationReportResponse[]>(
      `/api/v1/tasks/${taskId}/reports`,
      { params },
    );
    return res.data;
  },

  async getReport(reportId: string): Promise<InvestigationReportResponse> {
    const res = await apiClient.get<InvestigationReportResponse>(`/api/v1/reports/${reportId}`);
    return res.data;
  },
};

export const approvalService = {
  async listProjectApprovals(
    projectId: string,
    params?: { status?: string; limit?: number; offset?: number },
  ): Promise<ApprovalResponse[]> {
    const res = await apiClient.get<ApprovalResponse[]>(
      `/api/v1/projects/${projectId}/approvals`,
      { params },
    );
    return res.data;
  },

  async getApproval(approvalId: string): Promise<ApprovalResponse> {
    const res = await apiClient.get<ApprovalResponse>(`/api/v1/approvals/${approvalId}`);
    return res.data;
  },

  async decideApproval(
    approvalId: string,
    payload: ApprovalDecisionRequest,
  ): Promise<ApprovalResponse> {
    const res = await apiClient.post<ApprovalResponse>(
      `/api/v1/approvals/${approvalId}/decision`,
      payload,
    );
    return res.data;
  },

  async executeApproval(approvalId: string): Promise<ApprovalResponse> {
    const res = await apiClient.post<ApprovalResponse>(`/api/v1/approvals/${approvalId}/execute`);
    return res.data;
  },

  async rollbackApproval(approvalId: string): Promise<ApprovalResponse> {
    const res = await apiClient.post<ApprovalResponse>(`/api/v1/approvals/${approvalId}/rollback`);
    return res.data;
  },
};
