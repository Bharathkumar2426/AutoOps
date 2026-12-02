import { useMemo, useState } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { Link } from 'react-router-dom';
import { AlertCircle, ListChecks, Pencil, Play, Plus, Search } from 'lucide-react';
import { LoadingSpinner } from '@/components/LoadingSpinner';
import { Button } from '@/components/ui/Button';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/Card';
import { Input } from '@/components/ui/Input';
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from '@/components/ui/Table';
import { TaskFormDialog } from '@/features/tasks/TaskFormDialog';
import { PriorityBadge, StatusBadge } from '@/features/tasks/TaskStatusBadge';
import { normalizeApiError } from '@/services/apiClient';
import { projectService } from '@/services/projectService';
import { taskService } from '@/services/taskService';
import type { TaskResponse } from '@/types/workflow';

export function TasksPage() {
  const queryClient = useQueryClient();
  const [selectedProjectId, setSelectedProjectId] = useState<string>('');
  const [search, setSearch] = useState('');
  const [statusFilter, setStatusFilter] = useState('all');
  const [createOpen, setCreateOpen] = useState(false);
  const [editingTask, setEditingTask] = useState<TaskResponse | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  const projectsQuery = useQuery({
    queryKey: ['projects', 'all'],
    queryFn: () => projectService.listProjects({ limit: 100 }),
  });

  const projects = projectsQuery.data ?? [];
  const activeProjectId = selectedProjectId || projects[0]?.id || '';

  const workspacesQuery = useQuery({
    queryKey: ['workspaces', activeProjectId],
    enabled: Boolean(activeProjectId),
    queryFn: () => projectService.listWorkspaces(activeProjectId),
  });

  const tasksQuery = useQuery({
    queryKey: ['tasks', activeProjectId, statusFilter],
    enabled: Boolean(activeProjectId),
    queryFn: () =>
      taskService.listProjectTasks(activeProjectId, {
        status: statusFilter === 'all' ? undefined : statusFilter,
        limit: 100,
      }),
  });

  const investigateMutation = useMutation({
    mutationFn: (taskId: string) => taskService.investigateTask(taskId),
    onSuccess: (run) => {
      setNotice(`Investigation queued (Run ID: ${run.id}).`);
      void queryClient.invalidateQueries({ queryKey: ['tasks', activeProjectId] });
    },
    onError: (err) => {
      setNotice(`Error: ${normalizeApiError(err).message}`);
    },
  });

  const filteredTasks = useMemo(() => {
    const q = search.trim().toLowerCase();
    return (tasksQuery.data ?? []).filter(
      (t) =>
        !q ||
        t.title.toLowerCase().includes(q) ||
        t.task_type.toLowerCase().includes(q) ||
        (t.description ?? '').toLowerCase().includes(q),
    );
  }, [tasksQuery.data, search]);

  if (projectsQuery.isLoading) {
    return <LoadingSpinner label="Loading engineering tasks..." />;
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2">
          <select
            aria-label="Select project"
            value={activeProjectId}
            onChange={(e) => setSelectedProjectId(e.target.value)}
            className="h-9 rounded-md border border-border bg-surface px-3 text-sm text-foreground"
          >
            {projects.map((p) => (
              <option key={p.id} value={p.id}>
                {p.name}
              </option>
            ))}
          </select>

          <div className="relative w-56">
            <Search className="pointer-events-none absolute left-3 top-2.5 h-4 w-4 text-foreground-muted" />
            <Input
              placeholder="Search tasks..."
              className="pl-9"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
            />
          </div>

          <select
            aria-label="Filter tasks by status"
            value={statusFilter}
            onChange={(e) => setStatusFilter(e.target.value)}
            className="h-9 rounded-md border border-border bg-surface px-3 text-sm text-foreground"
          >
            <option value="all">All Statuses</option>
            <option value="pending">Pending</option>
            <option value="in_progress">In Progress</option>
            <option value="awaiting_approval">Awaiting Approval</option>
            <option value="completed">Completed</option>
            <option value="failed">Failed</option>
          </select>
        </div>

        <Button disabled={!activeProjectId} onClick={() => setCreateOpen(true)}>
          <Plus className="h-4 w-4" />
          New Task
        </Button>
      </div>

      {notice && (
        <div role="status" className="rounded-md border border-primary/40 bg-primary/10 px-4 py-2 text-xs">
          {notice}
        </div>
      )}

      {!activeProjectId ? (
        <Card>
          <CardContent className="py-10 text-center text-sm text-foreground-muted">
            Create a project first to manage engineering tasks.
          </CardContent>
        </Card>
      ) : tasksQuery.isLoading ? (
        <LoadingSpinner label="Loading tasks..." />
      ) : tasksQuery.isError ? (
        <Card className="border-danger/40">
          <CardHeader>
            <CardTitle className="flex items-center gap-2 text-danger">
              <AlertCircle className="h-5 w-5" />
              <span>Failed to load tasks</span>
            </CardTitle>
            <CardDescription>{normalizeApiError(tasksQuery.error).message}</CardDescription>
          </CardHeader>
        </Card>
      ) : filteredTasks.length === 0 ? (
        <Card>
          <CardContent className="flex flex-col items-center py-12 text-center">
            <ListChecks className="h-10 w-10 text-foreground-muted" />
            <h2 className="mt-3 text-base font-semibold">No engineering tasks found</h2>
            <p className="mt-1 text-xs text-foreground-muted">
              Create a task to investigate bugs, analyze logs, or inspect code.
            </p>
          </CardContent>
        </Card>
      ) : (
        <Table>
          <TableHeader>
            <TableRow>
              <TableHead>Title</TableHead>
              <TableHead>Type</TableHead>
              <TableHead>Priority</TableHead>
              <TableHead>Status</TableHead>
              <TableHead className="text-right">Actions</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {filteredTasks.map((task) => (
              <TableRow key={task.id}>
                <TableCell className="font-medium">
                  <Link to={`/tasks/${task.id}`} className="hover:text-primary">
                    {task.title}
                  </Link>
                </TableCell>
                <TableCell className="font-mono text-xs">{task.task_type}</TableCell>
                <TableCell>
                  <PriorityBadge priority={task.priority} />
                </TableCell>
                <TableCell>
                  <StatusBadge status={task.status} />
                </TableCell>
                <TableCell className="space-x-1 text-right">
                  <Button
                    size="sm"
                    variant="ghost"
                    aria-label={`Edit ${task.title}`}
                    onClick={() => setEditingTask(task)}
                  >
                    <Pencil className="h-3.5 w-3.5" />
                  </Button>
                  <Button
                    size="sm"
                    variant="secondary"
                    disabled={task.status === 'in_progress'}
                    onClick={() => investigateMutation.mutate(task.id)}
                  >
                    <Play className="h-3.5 w-3.5" />
                    Investigate
                  </Button>
                </TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      )}

      {activeProjectId && (
        <>
          <TaskFormDialog
            open={createOpen}
            onClose={() => setCreateOpen(false)}
            projectId={activeProjectId}
            workspaces={workspacesQuery.data ?? []}
          />
          <TaskFormDialog
            open={Boolean(editingTask)}
            onClose={() => setEditingTask(null)}
            projectId={activeProjectId}
            workspaces={workspacesQuery.data ?? []}
            task={editingTask}
          />
        </>
      )}
    </div>
  );
}
