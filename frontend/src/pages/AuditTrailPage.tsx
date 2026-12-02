import { useMemo, useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { AlertCircle, History, Search } from 'lucide-react';
import { LoadingSpinner } from '@/components/LoadingSpinner';
import { Badge } from '@/components/ui/Badge';
import { Button } from '@/components/ui/Button';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/Card';
import { Input } from '@/components/ui/Input';
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from '@/components/ui/Table';
import { normalizeApiError } from '@/services/apiClient';
import { auditService } from '@/services/auditService';
import { projectService } from '@/services/projectService';

const PAGE_SIZE = 30;

export function AuditTrailPage() {
  const [selectedProjectId, setSelectedProjectId] = useState<string>('');
  const [actionFilter, setActionFilter] = useState<string>('all');
  const [resourceFilter, setResourceFilter] = useState<string>('all');
  const [search, setSearch] = useState('');
  const [page, setPage] = useState(0);

  const projectsQuery = useQuery({
    queryKey: ['projects', 'all'],
    queryFn: () => projectService.listProjects({ limit: 100 }),
  });

  const projects = projectsQuery.data ?? [];
  const activeProjectId = selectedProjectId || projects[0]?.id || '';

  const auditQuery = useQuery({
    queryKey: ['audit-events', activeProjectId, actionFilter, resourceFilter, page],
    enabled: Boolean(activeProjectId),
    queryFn: () =>
      auditService.listProjectAuditEvents(activeProjectId, {
        action: actionFilter === 'all' ? undefined : actionFilter,
        resource_type: resourceFilter === 'all' ? undefined : resourceFilter,
        limit: PAGE_SIZE,
        offset: page * PAGE_SIZE,
      }),
  });

  const filtered = useMemo(() => {
    const q = search.trim().toLowerCase();
    return (auditQuery.data ?? []).filter((ev) => {
      if (!q) return true;
      const hay = `${ev.action} ${ev.actor_reference} ${ev.resource_type} ${ev.resource_id} ${JSON.stringify(ev.event_details)}`.toLowerCase();
      return hay.includes(q);
    });
  }, [auditQuery.data, search]);

  if (projectsQuery.isLoading) {
    return <LoadingSpinner label="Loading audit trail..." />;
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2">
          <select
            aria-label="Select project for audit events"
            value={activeProjectId}
            onChange={(e) => {
              setSelectedProjectId(e.target.value);
              setPage(0);
            }}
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
              placeholder="Search audit events..."
              className="pl-9"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
            />
          </div>

          <select
            aria-label="Filter by resource type"
            value={resourceFilter}
            onChange={(e) => {
              setResourceFilter(e.target.value);
              setPage(0);
            }}
            className="h-9 rounded-md border border-border bg-surface px-3 text-sm text-foreground"
          >
            <option value="all">All Resources</option>
            <option value="project">Project</option>
            <option value="workspace">Workspace</option>
            <option value="engineering_task">Engineering Task</option>
            <option value="agent_run">Agent Run</option>
            <option value="investigation_report">Investigation Report</option>
            <option value="approval_request">Approval Request</option>
          </select>

          <select
            aria-label="Filter by action"
            value={actionFilter}
            onChange={(e) => {
              setActionFilter(e.target.value);
              setPage(0);
            }}
            className="h-9 rounded-md border border-border bg-surface px-3 text-sm text-foreground"
          >
            <option value="all">All Actions</option>
            <option value="approval.requested">approval.requested</option>
            <option value="approval.approved">approval.approved</option>
            <option value="approval.rejected">approval.rejected</option>
            <option value="approval.executed">approval.executed</option>
            <option value="approval.rolled_back">approval.rolled_back</option>
            <option value="investigation.completed">investigation.completed</option>
          </select>
        </div>
      </div>

      {!activeProjectId ? (
        <Card>
          <CardContent className="py-10 text-center text-sm text-foreground-muted">
            Create or select a project to view its audit trail.
          </CardContent>
        </Card>
      ) : auditQuery.isLoading ? (
        <LoadingSpinner label="Loading audit events..." />
      ) : auditQuery.isError ? (
        <Card className="border-danger/40">
          <CardHeader>
            <CardTitle className="flex items-center gap-2 text-danger">
              <AlertCircle className="h-5 w-5" />
              <span>Failed to load audit events</span>
            </CardTitle>
            <CardDescription>{normalizeApiError(auditQuery.error).message}</CardDescription>
          </CardHeader>
        </Card>
      ) : filtered.length === 0 ? (
        <Card>
          <CardContent className="flex flex-col items-center py-12 text-center">
            <History className="h-10 w-10 text-foreground-muted" />
            <h2 className="mt-3 text-base font-semibold">No audit events recorded</h2>
            <p className="mt-1 text-xs text-foreground-muted">
              Engineering actions, approvals, executions, and rollbacks are logged here.
            </p>
          </CardContent>
        </Card>
      ) : (
        <Table>
          <TableHeader>
            <TableRow>
              <TableHead>Action</TableHead>
              <TableHead>Resource</TableHead>
              <TableHead>Actor</TableHead>
              <TableHead>Details</TableHead>
              <TableHead>Timestamp</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {filtered.map((ev) => (
              <TableRow key={ev.id}>
                <TableCell>
                  <Badge variant="outline" className="font-mono">
                    {ev.action}
                  </Badge>
                </TableCell>
                <TableCell className="font-mono text-xs">
                  {ev.resource_type} ({ev.resource_id.slice(0, 8)}…)
                </TableCell>
                <TableCell className="font-mono text-xs text-foreground-muted">
                  {ev.actor_reference.slice(0, 12)}
                </TableCell>
                <TableCell className="max-w-xs truncate font-mono text-[11px] text-foreground-muted">
                  {Object.keys(ev.event_details).length > 0
                    ? JSON.stringify(ev.event_details)
                    : '—'}
                </TableCell>
                <TableCell className="text-xs text-foreground-muted">
                  {new Date(ev.timestamp).toLocaleString()}
                </TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      )}

      {activeProjectId && (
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
            disabled={(auditQuery.data?.length ?? 0) < PAGE_SIZE}
            onClick={() => setPage((p) => p + 1)}
          >
            Next
          </Button>
        </div>
      )}
    </div>
  );
}
