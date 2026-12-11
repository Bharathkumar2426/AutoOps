import React, { Suspense } from 'react';
import { Navigate, Route, Routes } from 'react-router-dom';
import { LoadingSpinner } from '@/components/LoadingSpinner';
import { AppShellLayout } from '@/layouts/AppShellLayout';
import { LoginPage } from '@/pages/LoginPage';
import { NotFoundPage } from '@/pages/NotFoundPage';
import { RegisterPage } from '@/pages/RegisterPage';
import { UnauthorizedPage } from '@/pages/UnauthorizedPage';
import { ProtectedRoute } from './ProtectedRoute';
import { PublicOnlyRoute } from './PublicOnlyRoute';

const DashboardPage = React.lazy(() =>
  import('@/pages/DashboardPage').then((m) => ({ default: m.DashboardPage })),
);
const ProjectsPage = React.lazy(() =>
  import('@/pages/ProjectsPage').then((m) => ({ default: m.ProjectsPage })),
);
const ProjectDetailPage = React.lazy(() =>
  import('@/pages/ProjectDetailPage').then((m) => ({ default: m.ProjectDetailPage })),
);
const WorkspacesPage = React.lazy(() =>
  import('@/pages/WorkspacesPage').then((m) => ({ default: m.WorkspacesPage })),
);
const TasksPage = React.lazy(() =>
  import('@/pages/TasksPage').then((m) => ({ default: m.TasksPage })),
);
const TaskDetailPage = React.lazy(() =>
  import('@/pages/TaskDetailPage').then((m) => ({ default: m.TaskDetailPage })),
);
const InvestigationsPage = React.lazy(() =>
  import('@/pages/InvestigationsPage').then((m) => ({ default: m.InvestigationsPage })),
);
const InvestigationDetailPage = React.lazy(() =>
  import('@/pages/InvestigationDetailPage').then((m) => ({ default: m.InvestigationDetailPage })),
);
const ReportsPage = React.lazy(() =>
  import('@/pages/ReportsPage').then((m) => ({ default: m.ReportsPage })),
);
const ReportDetailPage = React.lazy(() =>
  import('@/pages/ReportDetailPage').then((m) => ({ default: m.ReportDetailPage })),
);
const ApprovalsPage = React.lazy(() =>
  import('@/pages/ApprovalsPage').then((m) => ({ default: m.ApprovalsPage })),
);
const ApprovalDetailPage = React.lazy(() =>
  import('@/pages/ApprovalDetailPage').then((m) => ({ default: m.ApprovalDetailPage })),
);
const AuditTrailPage = React.lazy(() =>
  import('@/pages/AuditTrailPage').then((m) => ({ default: m.AuditTrailPage })),
);
const EvaluationsPage = React.lazy(() =>
  import('@/pages/EvaluationsPage').then((m) => ({ default: m.EvaluationsPage })),
);
const EvaluationDetailPage = React.lazy(() =>
  import('@/pages/EvaluationDetailPage').then((m) => ({ default: m.EvaluationDetailPage })),
);
const SettingsPage = React.lazy(() =>
  import('@/pages/SettingsPage').then((m) => ({ default: m.SettingsPage })),
);

export function AppRouter() {
  return (
    <Suspense fallback={<LoadingSpinner label="Loading view..." />}>
      <Routes>
        <Route path="/" element={<Navigate to="/dashboard" replace />} />

        {/* Public Authentication Routes */}
        <Route element={<PublicOnlyRoute />}>
          <Route path="/login" element={<LoginPage />} />
          <Route path="/register" element={<RegisterPage />} />
        </Route>

        {/* Protected Application Shell Routes */}
        <Route element={<ProtectedRoute />}>
          <Route element={<AppShellLayout />}>
            <Route path="/dashboard" element={<DashboardPage />} />
            <Route path="/projects" element={<ProjectsPage />} />
            <Route path="/projects/:projectId" element={<ProjectDetailPage />} />
            <Route path="/workspaces" element={<WorkspacesPage />} />
            <Route path="/tasks" element={<TasksPage />} />
            <Route path="/tasks/:taskId" element={<TaskDetailPage />} />
            <Route path="/investigations" element={<InvestigationsPage />} />
            <Route path="/investigations/:runId" element={<InvestigationDetailPage />} />
            <Route path="/reports" element={<ReportsPage />} />
            <Route path="/reports/:reportId" element={<ReportDetailPage />} />
            <Route path="/approvals" element={<ApprovalsPage />} />
            <Route path="/approvals/:approvalId" element={<ApprovalDetailPage />} />
            <Route path="/evaluations" element={<EvaluationsPage />} />
            <Route path="/evaluations/:evaluationId" element={<EvaluationDetailPage />} />
            <Route path="/audit" element={<AuditTrailPage />} />
            <Route path="/settings" element={<SettingsPage />} />
            <Route path="/unauthorized" element={<UnauthorizedPage />} />
          </Route>
        </Route>

        <Route path="*" element={<NotFoundPage />} />
      </Routes>
    </Suspense>
  );
}
