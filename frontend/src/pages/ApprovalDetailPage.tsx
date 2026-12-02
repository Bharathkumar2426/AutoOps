import React, { Suspense, useState } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { Link, useParams } from 'react-router-dom';
import {
  AlertCircle,
  ArrowLeft,
  CheckCircle2,
  Play,
  RotateCcw,
  ShieldAlert,
  XCircle,
} from 'lucide-react';
import { LoadingSpinner } from '@/components/LoadingSpinner';
import { Badge } from '@/components/ui/Badge';
import { Button } from '@/components/ui/Button';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/Card';
import { Dialog } from '@/components/ui/Dialog';
import { StatusBadge } from '@/features/tasks/TaskStatusBadge';
import { useAuth } from '@/hooks/useAuth';
import { useTheme } from '@/hooks/useTheme';
import { normalizeApiError } from '@/services/apiClient';
import { approvalService } from '@/services/reportService';
import { taskService } from '@/services/taskService';

const MonacoEditor = React.lazy(() => import('@monaco-editor/react'));

type ConfirmAction = 'approve' | 'reject' | 'execute' | 'rollback' | null;

function sanitizePath(raw: unknown): string {
  if (typeof raw !== 'string' || !raw.trim()) return 'Unavailable';
  const normalized = raw.replace(/\\/g, '/');
  const parts = normalized.split('/').filter(Boolean);
  return parts.length <= 3 ? normalized : parts.slice(-3).join('/');
}

export function ApprovalDetailPage() {
  const { approvalId = '' } = useParams<{ approvalId: string }>();
  const queryClient = useQueryClient();
  const { user } = useAuth();
  const { theme } = useTheme();

  const [confirmAction, setConfirmAction] = useState<ConfirmAction>(null);
  const [actionBanner, setActionBanner] = useState<{
    kind: 'success' | 'error';
    text: string;
  } | null>(null);

  const approvalQuery = useQuery({
    queryKey: ['approvals', 'detail', approvalId],
    enabled: Boolean(approvalId),
    queryFn: () => approvalService.getApproval(approvalId),
  });

  const taskQuery = useQuery({
    queryKey: ['tasks', 'detail', approvalQuery.data?.task_id],
    enabled: Boolean(approvalQuery.data?.task_id),
    queryFn: () => taskService.getTask(approvalQuery.data!.task_id),
  });

  const refreshRelated = () => {
    void queryClient.invalidateQueries({ queryKey: ['approvals'] });
    void queryClient.invalidateQueries({ queryKey: ['tasks'] });
    void queryClient.invalidateQueries({ queryKey: ['audit-events'] });
    void queryClient.invalidateQueries({ queryKey: ['dashboard'] });
  };

  const decisionMutation = useMutation({
    mutationFn: (decision: 'approved' | 'rejected') =>
      approvalService.decideApproval(approvalId, { decision }),
    onSuccess: (updated) => {
      setConfirmAction(null);
      setActionBanner({
        kind: 'success',
        text: `Approval marked as '${updated.approval_status}'.`,
      });
      refreshRelated();
    },
    onError: (err) => {
      setConfirmAction(null);
      setActionBanner({ kind: 'error', text: normalizeApiError(err).message });
    },
  });

  const executeMutation = useMutation({
    mutationFn: () => approvalService.executeApproval(approvalId),
    onSuccess: (updated) => {
      setConfirmAction(null);
      setActionBanner({
        kind: 'success',
        text: `Approved action executed (status: ${String(updated.execution_result?.status ?? 'applied')}).`,
      });
      refreshRelated();
    },
    onError: (err) => {
      setConfirmAction(null);
      setActionBanner({ kind: 'error', text: normalizeApiError(err).message });
    },
  });

  const rollbackMutation = useMutation({
    mutationFn: () => approvalService.rollbackApproval(approvalId),
    onSuccess: () => {
      setConfirmAction(null);
      setActionBanner({
        kind: 'success',
        text: 'Executed patch was safely rolled back to its original state.',
      });
      refreshRelated();
    },
    onError: (err) => {
      setConfirmAction(null);
      setActionBanner({ kind: 'error', text: normalizeApiError(err).message });
    },
  });

  if (approvalQuery.isLoading) {
    return <LoadingSpinner label="Loading approval request..." />;
  }

  if (approvalQuery.isError || !approvalQuery.data) {
    return (
      <Card className="border-danger/40">
        <CardHeader>
          <CardTitle className="flex items-center gap-2 text-danger">
            <AlertCircle className="h-5 w-5" />
            <span>Failed to load approval</span>
          </CardTitle>
          <CardDescription>
            {approvalQuery.error
              ? normalizeApiError(approvalQuery.error).message
              : 'Approval not found.'}
          </CardDescription>
        </CardHeader>
      </Card>
    );
  }

  const approval = approvalQuery.data;
  const payload = approval.action_payload ?? {};
  const execResult = approval.execution_result ?? null;
  const isRolledBack = Boolean(execResult?.rolled_back);

  // Backend enforces Permission.APPROVAL_REVIEW (admin or project_owner).
  // Frontend reflects reviewer eligibility cleanly while keeping backend authoritative.
  const canReviewRole = user?.role !== 'viewer';

  const canDecide = approval.approval_status === 'pending' && canReviewRole;
  const canExecute =
    approval.approval_status === 'approved' &&
    !approval.consumed_at &&
    approval.requested_action === 'patch_apply' &&
    canReviewRole;
  const canRollback =
    Boolean(approval.consumed_at) && Boolean(execResult) && !isRolledBack && canReviewRole;

  const previewContent =
    typeof execResult?.unified_diff === 'string'
      ? execResult.unified_diff
      : typeof payload.modified_content === 'string'
        ? payload.modified_content
        : null;

  const isMutating =
    decisionMutation.isPending || executeMutation.isPending || rollbackMutation.isPending;

  const handleConfirm = () => {
    if (confirmAction === 'approve') decisionMutation.mutate('approved');
    else if (confirmAction === 'reject') decisionMutation.mutate('rejected');
    else if (confirmAction === 'execute') executeMutation.mutate();
    else if (confirmAction === 'rollback') rollbackMutation.mutate();
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-3">
          <Link to="/approvals">
            <Button variant="ghost" size="sm">
              <ArrowLeft className="h-4 w-4" />
              Approvals
            </Button>
          </Link>
          <div>
            <div className="flex flex-wrap items-center gap-2">
              <h2 className="font-mono text-base font-semibold">
                Approval {approval.id.slice(0, 8)}…
              </h2>
              <StatusBadge status={approval.approval_status} />
              {approval.consumed_at && <Badge variant="primary">consumed</Badge>}
              {isRolledBack && <Badge variant="warning">rolled back</Badge>}
            </div>
            <p className="text-xs text-foreground-muted">
              Action: <span className="font-mono">{approval.requested_action}</span>
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {canDecide && (
            <>
              <Button
                size="sm"
                variant="danger"
                disabled={isMutating}
                onClick={() => setConfirmAction('reject')}
              >
                <XCircle className="h-4 w-4" />
                Reject
              </Button>
              <Button
                size="sm"
                disabled={isMutating}
                onClick={() => setConfirmAction('approve')}
              >
                <CheckCircle2 className="h-4 w-4" />
                Approve
              </Button>
            </>
          )}

          {canExecute && (
            <Button
              size="sm"
              disabled={isMutating}
              onClick={() => setConfirmAction('execute')}
            >
              <Play className="h-4 w-4" />
              Execute Approved Patch
            </Button>
          )}

          {canRollback && (
            <Button
              size="sm"
              variant="danger"
              disabled={isMutating}
              onClick={() => setConfirmAction('rollback')}
            >
              <RotateCcw className="h-4 w-4" />
              Rollback Patch
            </Button>
          )}
        </div>
      </div>

      {actionBanner && (
        <div
          role="status"
          className={`flex items-start gap-2 rounded-md border px-4 py-3 text-xs ${
            actionBanner.kind === 'error'
              ? 'border-danger/40 bg-danger/10 text-danger'
              : 'border-success/40 bg-success/10 text-success'
          }`}
        >
          <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0" />
          <span>{actionBanner.text}</span>
        </div>
      )}

      {/* Metadata */}
      <Card>
        <CardHeader>
          <CardTitle>Proposed Changes &amp; Metadata</CardTitle>
          <CardDescription>{approval.proposed_changes_summary}</CardDescription>
        </CardHeader>
        <CardContent className="grid gap-4 text-xs sm:grid-cols-2 lg:grid-cols-4">
          <div>
            <p className="text-foreground-muted">Task</p>
            <Link to={`/tasks/${approval.task_id}`} className="mt-1 block font-medium text-primary hover:underline">
              {taskQuery.data?.title ?? approval.task_id}
            </Link>
          </div>
          <div>
            <p className="text-foreground-muted">Affected File</p>
            <p className="mt-1 font-mono text-foreground">{sanitizePath(payload.file_path)}</p>
          </div>
          <div>
            <p className="text-foreground-muted">Requested At</p>
            <p className="mt-1 font-mono">{new Date(approval.requested_at).toLocaleString()}</p>
          </div>
          <div>
            <p className="text-foreground-muted">Reviewed / Consumed</p>
            <p className="mt-1 font-mono">
              {approval.consumed_at
                ? `Consumed ${new Date(approval.consumed_at).toLocaleString()}`
                : approval.reviewed_at
                  ? `Reviewed ${new Date(approval.reviewed_at).toLocaleString()}`
                  : 'Awaiting review'}
            </p>
          </div>
        </CardContent>
      </Card>

      {/* Read-Only Patch / Diff Preview */}
      <Card>
        <CardHeader>
          <CardTitle className="text-sm">Read-Only Patch Preview</CardTitle>
          <CardDescription>
            Opening this preview never modifies files. Execution requires explicit approval and
            confirmation.
          </CardDescription>
        </CardHeader>
        <CardContent>
          {previewContent ? (
            <div className="overflow-hidden rounded-md border border-border">
              <Suspense
                fallback={
                  <pre className="max-h-64 overflow-auto bg-surface-muted p-3 font-mono text-xs">
                    {previewContent}
                  </pre>
                }
              >
                <MonacoEditor
                  height="240px"
                  language={execResult?.unified_diff ? 'diff' : 'plaintext'}
                  value={previewContent}
                  theme={theme === 'dark' ? 'vs-dark' : 'light'}
                  options={{
                    readOnly: true,
                    minimap: { enabled: false },
                    scrollBeyondLastLine: false,
                    fontSize: 12,
                  }}
                />
              </Suspense>
            </div>
          ) : (
            <p className="text-xs text-foreground-muted">No patch diff or content payload attached.</p>
          )}
        </CardContent>
      </Card>

      {/* Execution & Rollback Outcome */}
      {execResult && (
        <Card>
          <CardHeader>
            <CardTitle className="text-sm">Execution &amp; Rollback Result</CardTitle>
          </CardHeader>
          <CardContent className="grid gap-3 text-xs sm:grid-cols-2 lg:grid-cols-4">
            <div>
              <p className="text-foreground-muted">Execution Status</p>
              <p className="mt-1 font-mono font-semibold">{String(execResult.status ?? 'unknown')}</p>
            </div>
            <div>
              <p className="text-foreground-muted">Patch ID</p>
              <p className="mt-1 font-mono">{String(execResult.patch_id ?? '—')}</p>
            </div>
            <div>
              <p className="text-foreground-muted">Backup ID</p>
              <p className="mt-1 font-mono">{String(execResult.backup_id ?? '—')}</p>
            </div>
            <div>
              <p className="text-foreground-muted">Rollback State</p>
              <p className="mt-1 font-mono">
                {isRolledBack
                  ? `Rolled back (${String(execResult.rolled_back_at ?? '')})`
                  : 'Applied (Rollback available)'}
              </p>
            </div>
          </CardContent>
        </Card>
      )}

      {/* Explicit Confirmation Dialog */}
      <Dialog
        open={confirmAction !== null}
        onClose={() => !isMutating && setConfirmAction(null)}
        title={
          confirmAction === 'approve'
            ? 'Confirm Approval'
            : confirmAction === 'reject'
              ? 'Confirm Rejection'
              : confirmAction === 'execute'
                ? 'Confirm Safe Patch Execution'
                : 'Confirm Patch Rollback'
        }
        description={
          confirmAction === 'approve'
            ? 'Are you sure you want to approve this proposed change? You will still confirm before execution.'
            : confirmAction === 'reject'
              ? 'Rejecting this request permanently prevents execution.'
              : confirmAction === 'execute'
                ? 'This will apply the approved patch inside the authorized workspace via SafePatcher with automatic backup.'
                : 'This will restore the patched file to its pre-patch backup content.'
        }
      >
        <div className="flex justify-end gap-2 pt-2">
          <Button variant="secondary" disabled={isMutating} onClick={() => setConfirmAction(null)}>
            Cancel
          </Button>
          <Button
            variant={confirmAction === 'reject' || confirmAction === 'rollback' ? 'danger' : 'primary'}
            isLoading={isMutating}
            onClick={handleConfirm}
          >
            Confirm
          </Button>
        </div>
      </Dialog>
    </div>
  );
}
