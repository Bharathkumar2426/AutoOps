import { useEffect, useState } from 'react';
import { useForm } from 'react-hook-form';
import { zodResolver } from '@hookform/resolvers/zod';
import { useMutation, useQueryClient } from '@tanstack/react-query';
import { z } from 'zod';
import { Button } from '@/components/ui/Button';
import { Dialog } from '@/components/ui/Dialog';
import { Input } from '@/components/ui/Input';
import { normalizeApiError } from '@/services/apiClient';
import { taskService } from '@/services/taskService';
import type { TaskResponse, WorkspaceResponse } from '@/types/workflow';

const TASK_TYPES = [
  { value: 'bug_investigation', label: 'Bug Investigation' },
  { value: 'log_analysis', label: 'Application Log Analysis' },
  { value: 'root_cause_analysis', label: 'Root-Cause Analysis' },
  { value: 'performance_investigation', label: 'Performance Investigation' },
  { value: 'code_analysis', label: 'Code Analysis' },
  { value: 'test_failure', label: 'Test Failure Investigation' },
  { value: 'debugging', label: 'Debugging & Improvement' },
];

const taskSchema = z.object({
  title: z.string().trim().min(1, 'Task title is required.').max(255),
  description: z.string().max(8000).optional(),
  task_type: z.string().min(1),
  priority: z.enum(['low', 'medium', 'high', 'critical']),
  workspace_id: z.string().optional(),
  status: z
    .enum(['pending', 'in_progress', 'awaiting_approval', 'completed', 'failed', 'cancelled'])
    .optional(),
});

type TaskFormValues = z.infer<typeof taskSchema>;

export interface TaskFormDialogProps {
  open: boolean;
  onClose: () => void;
  projectId: string;
  workspaces: WorkspaceResponse[];
  task?: TaskResponse | null;
  onSuccess?: (task: TaskResponse) => void;
}

export function TaskFormDialog({
  open,
  onClose,
  projectId,
  workspaces,
  task,
  onSuccess,
}: TaskFormDialogProps) {
  const queryClient = useQueryClient();
  const [serverError, setServerError] = useState<string | null>(null);
  const isEditing = Boolean(task);

  const {
    register,
    handleSubmit,
    reset,
    formState: { errors },
  } = useForm<TaskFormValues>({
    resolver: zodResolver(taskSchema),
    defaultValues: {
      title: task?.title ?? '',
      description: task?.description ?? '',
      task_type: task?.task_type ?? 'bug_investigation',
      priority: (task?.priority as 'low' | 'medium' | 'high' | 'critical') ?? 'medium',
      workspace_id: task?.workspace_id ?? '',
      status:
        (task?.status as
          | 'pending'
          | 'in_progress'
          | 'awaiting_approval'
          | 'completed'
          | 'failed'
          | 'cancelled') ?? 'pending',
    },
  });

  useEffect(() => {
    if (open) {
      setServerError(null);
      reset({
        title: task?.title ?? '',
        description: task?.description ?? '',
        task_type: task?.task_type ?? 'bug_investigation',
        priority: (task?.priority as 'low' | 'medium' | 'high' | 'critical') ?? 'medium',
        workspace_id: task?.workspace_id ?? '',
        status:
          (task?.status as
            | 'pending'
            | 'in_progress'
            | 'awaiting_approval'
            | 'completed'
            | 'failed'
            | 'cancelled') ?? 'pending',
      });
    }
  }, [open, task, reset]);

  const mutation = useMutation({
    mutationFn: async (values: TaskFormValues) => {
      if (task) {
        return taskService.updateTask(task.id, {
          title: values.title,
          description: values.description || null,
          priority: values.priority,
          status: values.status,
        });
      }
      return taskService.createTask(projectId, {
        title: values.title,
        description: values.description || null,
        task_type: values.task_type,
        priority: values.priority,
        workspace_id: values.workspace_id || null,
      });
    },
    onSuccess: (saved) => {
      void queryClient.invalidateQueries({ queryKey: ['tasks'] });
      void queryClient.invalidateQueries({ queryKey: ['dashboard'] });
      onSuccess?.(saved);
      onClose();
    },
    onError: (err) => {
      setServerError(normalizeApiError(err).message);
    },
  });

  return (
    <Dialog
      open={open}
      onClose={onClose}
      title={isEditing ? 'Edit Engineering Task' : 'Create Engineering Task'}
      description={
        isEditing
          ? 'Update task metadata, priority, or status.'
          : 'Define an engineering investigation or analysis task.'
      }
    >
      <form
        onSubmit={handleSubmit((vals) => mutation.mutate(vals))}
        noValidate
        className="space-y-4"
      >
        {serverError && (
          <p role="alert" className="rounded-md border border-danger/40 bg-danger/10 p-2.5 text-xs text-danger">
            {serverError}
          </p>
        )}

        <Input
          label="Task Title"
          placeholder="e.g. Diagnose 502 spike in gateway service"
          error={errors.title?.message}
          {...register('title')}
        />

        <div className="space-y-1.5">
          <label
            htmlFor="task-desc"
            className="block text-xs font-medium uppercase tracking-wider text-foreground-muted"
          >
            Description
          </label>
          <textarea
            id="task-desc"
            rows={3}
            placeholder="Observed symptoms, affected endpoints, or stack trace context..."
            className="w-full rounded-md border border-border bg-surface px-3 py-2 text-sm text-foreground placeholder:text-foreground-muted/70 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary/40"
            {...register('description')}
          />
        </div>

        <div className="grid gap-3 sm:grid-cols-2">
          {!isEditing && (
            <div className="space-y-1.5">
              <label
                htmlFor="task-type"
                className="block text-xs font-medium uppercase tracking-wider text-foreground-muted"
              >
                Task Type
              </label>
              <select
                id="task-type"
                className="flex h-9 w-full rounded-md border border-border bg-surface px-3 text-sm text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary/40"
                {...register('task_type')}
              >
                {TASK_TYPES.map((t) => (
                  <option key={t.value} value={t.value}>
                    {t.label}
                  </option>
                ))}
              </select>
            </div>
          )}

          <div className="space-y-1.5">
            <label
              htmlFor="task-priority"
              className="block text-xs font-medium uppercase tracking-wider text-foreground-muted"
            >
              Priority
            </label>
            <select
              id="task-priority"
              className="flex h-9 w-full rounded-md border border-border bg-surface px-3 text-sm text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary/40"
              {...register('priority')}
            >
              <option value="low">Low</option>
              <option value="medium">Medium</option>
              <option value="high">High</option>
              <option value="critical">Critical</option>
            </select>
          </div>

          {!isEditing && (
            <div className="space-y-1.5 sm:col-span-2">
              <label
                htmlFor="task-workspace"
                className="block text-xs font-medium uppercase tracking-wider text-foreground-muted"
              >
                Workspace (Optional)
              </label>
              <select
                id="task-workspace"
                className="flex h-9 w-full rounded-md border border-border bg-surface px-3 text-sm text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary/40"
                {...register('workspace_id')}
              >
                <option value="">No workspace attached</option>
                {workspaces.map((ws) => (
                  <option key={ws.id} value={ws.id}>
                    {ws.name}
                  </option>
                ))}
              </select>
            </div>
          )}

          {isEditing && (
            <div className="space-y-1.5">
              <label
                htmlFor="task-status"
                className="block text-xs font-medium uppercase tracking-wider text-foreground-muted"
              >
                Status
              </label>
              <select
                id="task-status"
                className="flex h-9 w-full rounded-md border border-border bg-surface px-3 text-sm text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary/40"
                {...register('status')}
              >
                <option value="pending">Pending</option>
                <option value="in_progress">In Progress</option>
                <option value="awaiting_approval">Awaiting Approval</option>
                <option value="completed">Completed</option>
                <option value="failed">Failed</option>
                <option value="cancelled">Cancelled</option>
              </select>
            </div>
          )}
        </div>

        <div className="flex justify-end gap-2 pt-2">
          <Button variant="secondary" onClick={onClose}>
            Cancel
          </Button>
          <Button type="submit" isLoading={mutation.isPending}>
            {isEditing ? 'Save Changes' : 'Create Task'}
          </Button>
        </div>
      </form>
    </Dialog>
  );
}
