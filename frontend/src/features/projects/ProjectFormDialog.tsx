import { useEffect, useState } from 'react';
import { useForm } from 'react-hook-form';
import { zodResolver } from '@hookform/resolvers/zod';
import { useMutation, useQueryClient } from '@tanstack/react-query';
import { z } from 'zod';
import { Button } from '@/components/ui/Button';
import { Dialog } from '@/components/ui/Dialog';
import { Input } from '@/components/ui/Input';
import { normalizeApiError } from '@/services/apiClient';
import { projectService } from '@/services/projectService';
import type { ProjectResponse } from '@/types/workflow';

const projectSchema = z.object({
  name: z.string().trim().min(1, 'Project name is required.').max(255),
  description: z.string().max(4000).optional(),
  repository_url: z
    .string()
    .trim()
    .max(1024)
    .refine(
      (val) => !val || /^https?:\/\/.+/.test(val),
      'Repository URL must start with http:// or https://',
    )
    .optional(),
  status: z.enum(['active', 'paused', 'archived']).optional(),
});

type ProjectFormValues = z.infer<typeof projectSchema>;

export interface ProjectFormDialogProps {
  open: boolean;
  onClose: () => void;
  project?: ProjectResponse | null;
  onSuccess?: (project: ProjectResponse) => void;
}

export function ProjectFormDialog({ open, onClose, project, onSuccess }: ProjectFormDialogProps) {
  const queryClient = useQueryClient();
  const [serverError, setServerError] = useState<string | null>(null);
  const isEditing = Boolean(project);

  const {
    register,
    handleSubmit,
    reset,
    formState: { errors },
  } = useForm<ProjectFormValues>({
    resolver: zodResolver(projectSchema),
    defaultValues: {
      name: project?.name ?? '',
      description: project?.description ?? '',
      repository_url: project?.repository_url ?? '',
      status: (project?.status as 'active' | 'paused' | 'archived') ?? 'active',
    },
  });

  useEffect(() => {
    if (open) {
      setServerError(null);
      reset({
        name: project?.name ?? '',
        description: project?.description ?? '',
        repository_url: project?.repository_url ?? '',
        status: (project?.status as 'active' | 'paused' | 'archived') ?? 'active',
      });
    }
  }, [open, project, reset]);

  const mutation = useMutation({
    mutationFn: async (values: ProjectFormValues) => {
      if (project) {
        return projectService.updateProject(project.id, {
          name: values.name,
          description: values.description || null,
          repository_url: values.repository_url || null,
          status: values.status,
        });
      }
      return projectService.createProject({
        name: values.name,
        description: values.description || null,
        repository_url: values.repository_url || null,
      });
    },
    onSuccess: (saved) => {
      void queryClient.invalidateQueries({ queryKey: ['projects'] });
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
      title={isEditing ? 'Edit Project' : 'Create Engineering Project'}
      description={
        isEditing
          ? 'Update project metadata and lifecycle status.'
          : 'Register a new software engineering project in AutoOps.'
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
          label="Project Name"
          placeholder="e.g. Payments Gateway"
          error={errors.name?.message}
          {...register('name')}
        />

        <div className="space-y-1.5">
          <label
            htmlFor="project-desc"
            className="block text-xs font-medium uppercase tracking-wider text-foreground-muted"
          >
            Description
          </label>
          <textarea
            id="project-desc"
            rows={3}
            placeholder="Architecture, scope, or service responsibilities..."
            className="w-full rounded-md border border-border bg-surface px-3 py-2 text-sm text-foreground placeholder:text-foreground-muted/70 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary/40"
            {...register('description')}
          />
        </div>

        <Input
          label="Repository URL (Optional)"
          placeholder="https://github.com/org/repo"
          error={errors.repository_url?.message}
          {...register('repository_url')}
        />

        {isEditing && (
          <div className="space-y-1.5">
            <label
              htmlFor="project-status"
              className="block text-xs font-medium uppercase tracking-wider text-foreground-muted"
            >
              Status
            </label>
            <select
              id="project-status"
              className="flex h-9 w-full rounded-md border border-border bg-surface px-3 text-sm text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary/40"
              {...register('status')}
            >
              <option value="active">Active</option>
              <option value="paused">Paused</option>
              <option value="archived">Archived</option>
            </select>
          </div>
        )}

        <div className="flex justify-end gap-2 pt-2">
          <Button variant="secondary" onClick={onClose}>
            Cancel
          </Button>
          <Button type="submit" isLoading={mutation.isPending}>
            {isEditing ? 'Save Changes' : 'Create Project'}
          </Button>
        </div>
      </form>
    </Dialog>
  );
}
