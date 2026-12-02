import { useState } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { Link, useParams } from 'react-router-dom';
import { Activity, AlertCircle, ArrowLeft, FileSearch, Pencil, Play } from 'lucide-react';
import { LoadingSpinner } from '@/components/LoadingSpinner';
import { Badge } from '@/components/ui/Badge';
import { Button } from '@/components/ui/Button';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/Card';
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from '@/components/ui/Table';
import { TaskFormDialog } from '@/features/tasks/TaskFormDialog';
import { PriorityBadge, StatusBadge } from '@/features/tasks/TaskStatusBadge';
import { normalizeApiError } from '@/services/apiClient';
import { projectService } from '@/services/projectService';
import { reportService } from '@/services/reportService';
import { taskService } from '@/services/taskService';

export function TaskDetailPage() {
  const { taskId = '' } = useParams<{ taskId: string }>();
  const queryClient = useQueryClient();
  const [editOpen, setEditOpen] = useState(false);
  const [triggerMsg, setTriggerMsg] = useState<string | null>(null);

  const taskQuery = useQuery({
    queryKey: ['tasks', 'detail', taskId],
    enabled: Boolean(taskId),
    queryFn: () => taskService.getTask(taskId),
  });

  const runsQuery = useQuery({
    queryKey: ['tasks', 'runs', taskId],
    enabled: Boolean(taskId),
    queryFn: () => taskService.listTaskRuns(taskId),
    refetchInterval: (query) => {
      const hasActive = (query.state.data ?? []).some(
        (r) => r.execution_status === 'queued' || r.execution_status === 'running',
      );
      return hasActive ? 3000 : false;
    },
  });

  const reportsQuery = useQuery({
    queryKey: ['tasks', 'reports', taskId],
    enabled: Boolean(taskId),
    queryFn: () => reportService.listTaskReports(taskId),
  });

  const workspacesQuery = useQuery({
    queryKey: ['workspaces', taskQuery.data?.project_id],
    enabled: Boolean(taskQuery.data?.project_id),
    queryFn: () => projectService.listWorkspaces(taskQuery.data!.project_id),
  });

  const investigateMutation = useMutation({
    mutationFn: () => taskService.investigateTask(taskId),
    onSuccess: (run) => {
      setTriggerMsg(`Investigation queued (Run ID: ${run.id}).`);
      void queryClient.invalidateQueries({ queryKey: ['tasks', 'runs', taskId] });
      void queryClient.invalidateQueries({ queryKey: ['tasks', 'detail', taskId] });
    },
    onError: (err) => {
      setTriggerMsg(`Error: ${normalizeApiError(err).message}`);
    },
  });

  if (taskQuery.isLoading) {
    return <LoadingSpinner label="Loading engineering task..." />;
  }

  if (taskQuery.isError || !taskQuery.data) {
    return (
      <Card className="border-danger/40">
        <CardHeader>
          <CardTitle className="flex items-center gap-2 text-danger">
            <AlertCircle className="h-5 w-5" />
            <span>Failed to load task</span>
          </CardTitle>
          <CardDescription>
            {taskQuery.error ? normalizeApiError(taskQuery.error).message : 'Task not found.'}
          </CardDescription>
        </CardHeader>
      </Card>
    );
  }

  const task = taskQuery.data;
  const runs = runsQuery.data ?? [];
  const reports = reportsQuery.data ?? [];

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-3">
          <Link to="/tasks">
            <Button variant="ghost" size="sm">
              <ArrowLeft className="h-4 w-4" />
              Tasks
            </Button>
          </Link>
          <div>
            <div className="flex flex-wrap items-center gap-2">
              <h2 className="text-lg font-semibold">{task.title}</h2>
              <PriorityBadge priority={task.priority} />
              <StatusBadge status={task.status} />
            </div>
            <p className="text-xs text-foreground-muted">
              Type: <span className="font-mono">{task.task_type}</span>
            </p>
          </div>
        </div>
        <div className="flex items-center gap-2">
          <Button variant="secondary" size="sm" onClick={() => setEditOpen(true)}>
            <Pencil className="h-3.5 w-3.5" />
            Edit Task
          </Button>
          <Button
            size="sm"
            isLoading={investigateMutation.isPending}
            onClick={() => investigateMutation.mutate()}
          >
            <Play className="h-3.5 w-3.5" />
            Start Investigation
          </Button>
        </div>
      </div>

      {triggerMsg && (
        <div role="status" className="rounded-md border border-primary/40 bg-primary/10 px-4 py-2 text-xs">
          {triggerMsg}
        </div>
      )}

      <Card>
        <CardHeader>
          <CardTitle>Task Description</CardTitle>
        </CardHeader>
        <CardContent className="text-sm text-foreground-muted">
          {task.description || 'No description provided.'}
        </CardContent>
      </Card>

      {/* Execution History */}
      <Card>
        <CardHeader>
          <CardTitle className="flex items-center gap-2">
            <Activity className="h-4 w-4 text-primary" />
            <span>Investigation Execution History ({runs.length})</span>
          </CardTitle>
          <CardDescription>Agent runs queued and executed for this task.</CardDescription>
        </CardHeader>
        <CardContent>
          {runs.length === 0 ? (
            <p className="text-xs text-foreground-muted">
              No investigation runs yet. Click &ldquo;Start Investigation&rdquo; above to begin.
            </p>
          ) : (
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead>Run ID</TableHead>
                  <TableHead>Agent</TableHead>
                  <TableHead>Status</TableHead>
                  <TableHead>Summary / Error</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {runs.map((run) => (
                  <TableRow key={run.id}>
                    <TableCell className="font-mono text-xs">{run.id.slice(0, 8)}…</TableCell>
                    <TableCell className="text-xs">{run.agent_name}</TableCell>
                    <TableCell>
                      <StatusBadge status={run.execution_status} />
                    </TableCell>
                    <TableCell className="text-xs text-foreground-muted">
                      {run.error_info ? (
                        <span className="text-danger">{run.error_info}</span>
                      ) : (
                        run.output_summary || run.input_summary || '—'
                      )}
                    </TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          )}
        </CardContent>
      </Card>

      {/* Generated Reports */}
      <Card>
        <CardHeader>
          <CardTitle className="flex items-center gap-2">
            <FileSearch className="h-4 w-4 text-primary" />
            <span>Generated Reports ({reports.length})</span>
          </CardTitle>
        </CardHeader>
        <CardContent>
          {reports.length === 0 ? (
            <p className="text-xs text-foreground-muted">No reports generated for this task yet.</p>
          ) : (
            <div className="space-y-3">
              {reports.map((rep) => (
                <div key={rep.id} className="rounded-md border border-border p-4">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <h4 className="text-sm font-semibold">{rep.title}</h4>
                    <div className="flex items-center gap-2">
                      <Badge variant="outline">{rep.report_type}</Badge>
                      {rep.confidence_score != null && (
                        <Badge variant="primary">
                          Confidence: {Math.round(rep.confidence_score * 100)}%
                        </Badge>
                      )}
                    </div>
                  </div>
                  <p className="mt-2 whitespace-pre-line text-xs text-foreground-muted">
                    {rep.summary}
                  </p>
                </div>
              ))}
            </div>
          )}
        </CardContent>
      </Card>

      <TaskFormDialog
        open={editOpen}
        onClose={() => setEditOpen(false)}
        projectId={task.project_id}
        workspaces={workspacesQuery.data ?? []}
        task={task}
      />
    </div>
  );
}
