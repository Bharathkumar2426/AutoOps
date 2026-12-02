import { useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { AlertCircle, GitBranch, Plus } from 'lucide-react';
import { LoadingSpinner } from '@/components/LoadingSpinner';
import { Button } from '@/components/ui/Button';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/Card';
import { WorkspaceFormDialog } from '@/features/projects/WorkspaceFormDialog';
import { normalizeApiError } from '@/services/apiClient';
import { projectService } from '@/services/projectService';

export function WorkspacesPage() {
  const [selectedProjectId, setSelectedProjectId] = useState<string>('');
  const [createOpen, setCreateOpen] = useState(false);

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

  if (projectsQuery.isLoading) {
    return <LoadingSpinner label="Loading projects and workspaces..." />;
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2">
          <label htmlFor="ws-project-select" className="text-xs font-medium text-foreground-muted">
            Project:
          </label>
          <select
            id="ws-project-select"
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
        </div>
        <Button disabled={!activeProjectId} onClick={() => setCreateOpen(true)}>
          <Plus className="h-4 w-4" />
          New Workspace
        </Button>
      </div>

      {!activeProjectId ? (
        <Card>
          <CardContent className="py-10 text-center text-sm text-foreground-muted">
            Create a project first before adding workspaces.
          </CardContent>
        </Card>
      ) : workspacesQuery.isLoading ? (
        <LoadingSpinner label="Loading workspaces..." />
      ) : workspacesQuery.isError ? (
        <Card className="border-danger/40">
          <CardHeader>
            <CardTitle className="flex items-center gap-2 text-danger">
              <AlertCircle className="h-5 w-5" />
              <span>Failed to load workspaces</span>
            </CardTitle>
            <CardDescription>{normalizeApiError(workspacesQuery.error).message}</CardDescription>
          </CardHeader>
        </Card>
      ) : (workspacesQuery.data ?? []).length === 0 ? (
        <Card>
          <CardContent className="flex flex-col items-center py-12 text-center">
            <GitBranch className="h-10 w-10 text-foreground-muted" />
            <h2 className="mt-3 text-base font-semibold">No workspaces in this project</h2>
            <p className="mt-1 text-xs text-foreground-muted">
              Add a workspace to configure repository paths and branch context.
            </p>
          </CardContent>
        </Card>
      ) : (
        <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-3">
          {(workspacesQuery.data ?? []).map((ws) => (
            <Card key={ws.id}>
              <CardHeader>
                <CardTitle className="text-base">{ws.name}</CardTitle>
                <CardDescription>{ws.description || 'No description provided.'}</CardDescription>
              </CardHeader>
              <CardContent className="space-y-2 text-xs">
                <pre className="overflow-x-auto rounded-md bg-surface-muted p-2.5 font-mono text-[11px]">
                  {JSON.stringify(ws.configuration, null, 2)}
                </pre>
                <p className="text-foreground-muted">
                  Created {new Date(ws.created_at).toLocaleDateString()}
                </p>
              </CardContent>
            </Card>
          ))}
        </div>
      )}

      {activeProjectId && (
        <WorkspaceFormDialog
          open={createOpen}
          onClose={() => setCreateOpen(false)}
          projectId={activeProjectId}
        />
      )}
    </div>
  );
}
