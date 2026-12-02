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
import type { WorkspaceResponse } from '@/types/workflow';

const workspaceSchema = z.object({
  name: z.string().trim().min(1, 'Workspace name is required.').max(255),
  description: z.string().max(4000).optional(),
  root_path: z.string().trim().max(1024).optional(),
  branch: z.string().trim().max(120).optional(),
});

type WorkspaceFormValues = z.infer<typeof workspaceSchema>;

export interface WorkspaceFormDialogProps {
  open: boolean;
  onClose: () => void;
  projectId: string;
  onSuccess?: (workspace: WorkspaceResponse) => void;
}

export function WorkspaceFormDialog({
  open,
  onClose,
  projectId,
  onSuccess,
}: WorkspaceFormDialogProps) {
  const queryClient = useQueryClient();
  const [serverError, setServerError] = useState<string | null>(null);

  const {
    register,
    handleSubmit,
    reset,
    formState: { errors },
  } = useForm<WorkspaceFormValues>({
    resolver: zodResolver(workspaceSchema),
    defaultValues: { name: '', description: '', root_path: '', branch: 'main' },
  });

  useEffect(() => {
    if (open) {
      setServerError(null);
      reset({ name: '', description: '', root_path: '', branch: 'main' });
    }
  }, [open, reset]);

  const mutation = useMutation({
    mutationFn: (values: WorkspaceFormValues) => {
      const configuration: Record<string, unknown> = {};
      if (values.root_path) configuration.root_path = values.root_path;
      if (values.branch) configuration.branch = values.branch;

      return projectService.createWorkspace(projectId, {
        name: values.name,
        description: values.description || null,
        configuration,
      });
    },
    onSuccess: (ws) => {
      void queryClient.invalidateQueries({ queryKey: ['workspaces', projectId] });
      void queryClient.invalidateQueries({ queryKey: ['dashboard'] });
      onSuccess?.(ws);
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
      title="Create Workspace"
      description="Bind a project workspace configuration for RAG indexing and safe patching."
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
          label="Workspace Name"
          placeholder="e.g. main-checkout"
          error={errors.name?.message}
          {...register('name')}
        />

        <Input
          label="Description (Optional)"
          placeholder="Primary development checkout"
          {...register('description')}
        />

        <Input
          label="Authorized Root Path (Optional)"
          placeholder="e.g. /srv/repos/payments-service"
          helperText="Used by backend AuthorizedWorkspace for RAG indexing and SafePatcher."
          {...register('root_path')}
        />

        <Input label="Branch (Optional)" placeholder="main" {...register('branch')} />

        <div className="flex justify-end gap-2 pt-2">
          <Button variant="secondary" onClick={onClose}>
            Cancel
          </Button>
          <Button type="submit" isLoading={mutation.isPending}>
            Create Workspace
          </Button>
        </div>
      </form>
    </Dialog>
  );
}
