import { useMemo, useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { Link } from 'react-router-dom';
import { AlertCircle, CheckSquare, ExternalLink, Search } from 'lucide-react';
import { LoadingSpinner } from '@/components/LoadingSpinner';
import { Badge } from '@/components/ui/Badge';
import { Button } from '@/components/ui/Button';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/Card';
import { Input } from '@/components/ui/Input';
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from '@/components/ui/Table';
import { StatusBadge } from '@/features/tasks/TaskStatusBadge';
import { normalizeApiError } from '@/services/apiClient';
import { projectService } from '@/services/projectService';
import { approvalService } from '@/services/reportService';
import type { ApprovalResponse } from '@/types/workflow';

const PAGE_SIZE = 25;

interface EnrichedApproval {
  approval: ApprovalResponse;
  projectId: string;
  projectName: string;
}

export function ApprovalsPage() {
  const [selectedProjectId, setSelectedProjectId] = useState<string>('all');
  const [statusFilter, setStatusFilter] = useState<string>('all');
  const [search, setSearch] = useState('');
  const [page, setPage] = useState(0);

  const projectsQuery = useQuery({
    queryKey: ['projects', 'all'],
    queryFn: () => projectService.listProjects({ limit: 100 }),
  });

  const projects = projectsQuery.data ?? [];

  const approvalsQuery = useQuery({
    queryKey: ['approvals', selectedProjectId, statusFilter, page, projects.map((p) => p.id)],
    enabled: projectsQuery.isSuccess,
    queryFn: async (): Promise<EnrichedApproval[]> => {
      const targetProjects =
        selectedProjectId === 'all'
          ? projects
          : projects.filter((p) => p.id === selectedProjectId);

      if (targetProjects.length === 0) return [];

      const apiStatus =
        statusFilter === 'all' || statusFilter === 'consumed' ? undefined : statusFilter;

      const perProject = await Promise.all(
        targetProjects.map(async (proj) => {
          const list = await approvalService.listProjectApprovals(proj.id, {
            status: apiStatus,
            limit: PAGE_SIZE,
            offset: page * PAGE_SIZE,
          });
          return list.map((approval) => ({
            approval,
            projectId: proj.id,
            projectName: proj.name,
          }));
        }),
      );

      return perProject
        .flat()
        .sort(
          (a, b) =>
            new Date(b.approval.requested_at).getTime() -
            new Date(a.approval.requested_at).getTime(),
        );
    },
  });

  const filtered = useMemo(() => {
    const q = search.trim().toLowerCase();
    return (approvalsQuery.data ?? []).filter(({ approval, projectName }) => {
      if (statusFilter === 'consumed' && !approval.consumed_at) return false;
      if (q) {
        const hay = `${approval.id} ${projectName} ${approval.task_id} ${approval.requested_action} ${approval.proposed_changes_summary}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
  }, [approvalsQuery.data, statusFilter, search]);

  if (projectsQuery.isLoading || approvalsQuery.isLoading) {
    return <LoadingSpinner label="Loading approval requests..." />;
  }

  if (projectsQuery.isError || approvalsQuery.isError) {
    const err = projectsQuery.error ?? approvalsQuery.error;
    return (
      <Card className="border-danger/40">
        <CardHeader>
          <CardTitle className="flex items-center gap-2 text-danger">
            <AlertCircle className="h-5 w-5" />
            <span>Failed to load approvals</span>
          </CardTitle>
          <CardDescription>{normalizeApiError(err).message}</CardDescription>
        </CardHeader>
      </Card>
    );
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2">
          <div className="relative w-56">
            <Search className="pointer-events-none absolute left-3 top-2.5 h-4 w-4 text-foreground-muted" />
            <Input
              placeholder="Search approvals..."
              className="pl-9"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
            />
          </div>

          <select
            aria-label="Filter approvals by project"
            value={selectedProjectId}
            onChange={(e) => {
              setSelectedProjectId(e.target.value);
              setPage(0);
            }}
            className="h-9 rounded-md border border-border bg-surface px-3 text-sm text-foreground"
          >
            <option value="all">All Projects</option>
            {projects.map((p) => (
              <option key={p.id} value={p.id}>
                {p.name}
              </option>
            ))}
          </select>

          <select
            aria-label="Filter approvals by status"
            value={statusFilter}
            onChange={(e) => {
              setStatusFilter(e.target.value);
              setPage(0);
            }}
            className="h-9 rounded-md border border-border bg-surface px-3 text-sm text-foreground"
          >
            <option value="all">All Statuses</option>
            <option value="pending">Pending</option>
            <option value="approved">Approved</option>
            <option value="rejected">Rejected</option>
            <option value="consumed">Consumed / Executed</option>
          </select>
        </div>

        <Link to="/audit">
          <Button variant="secondary" size="sm">
            View Audit Trail
          </Button>
        </Link>
      </div>

      {filtered.length === 0 ? (
        <Card>
          <CardContent className="flex flex-col items-center py-12 text-center">
            <CheckSquare className="h-10 w-10 text-foreground-muted" />
            <h2 className="mt-3 text-base font-semibold">No approval requests found</h2>
            <p className="mt-1 max-w-md text-xs text-foreground-muted">
              Approval requests appear here when an engineering investigation proposes a controlled
              workspace modification.
            </p>
          </CardContent>
        </Card>
      ) : (
        <Table>
          <TableHeader>
            <TableRow>
              <TableHead>Approval ID</TableHead>
              <TableHead>Project</TableHead>
              <TableHead>Action</TableHead>
              <TableHead>Summary</TableHead>
              <TableHead>Status</TableHead>
              <TableHead>Requested</TableHead>
              <TableHead className="text-right">Details</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {filtered.map(({ approval, projectName }) => {
              const isRolledBack = Boolean(approval.execution_result?.rolled_back);
              return (
                <TableRow key={approval.id}>
                  <TableCell className="font-mono text-xs">{approval.id.slice(0, 8)}…</TableCell>
                  <TableCell className="text-xs font-medium">{projectName}</TableCell>
                  <TableCell className="font-mono text-xs">{approval.requested_action}</TableCell>
                  <TableCell className="max-w-xs truncate text-xs">
                    {approval.proposed_changes_summary}
                  </TableCell>
                  <TableCell className="space-x-1">
                    <StatusBadge status={approval.approval_status} />
                    {approval.consumed_at && <Badge variant="primary">executed</Badge>}
                    {isRolledBack && <Badge variant="warning">rolled back</Badge>}
                  </TableCell>
                  <TableCell className="text-xs text-foreground-muted">
                    {new Date(approval.requested_at).toLocaleString()}
                  </TableCell>
                  <TableCell className="text-right">
                    <Link to={`/approvals/${approval.id}`}>
                      <Button size="sm" variant="secondary">
                        <span>Review</span>
                        <ExternalLink className="h-3.5 w-3.5" />
                      </Button>
                    </Link>
                  </TableCell>
                </TableRow>
              );
            })}
          </TableBody>
        </Table>
      )}

      <div className="flex items-center justify-end gap-2">
        <Button
          variant="secondary"
          size="sm"
          disabled={page === 0}
          onClick={() => setPage((p) => Math.max(0, p - 1))}
        >
          Previous
        </Button>
        <Button
          variant="secondary"
          size="sm"
          disabled={(approvalsQuery.data?.length ?? 0) < PAGE_SIZE}
          onClick={() => setPage((p) => p + 1)}
        >
          Next
        </Button>
      </div>
    </div>
  );
}
