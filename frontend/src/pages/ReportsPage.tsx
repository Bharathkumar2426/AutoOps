import { useMemo, useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { Link } from 'react-router-dom';
import { AlertCircle, ExternalLink, FileSearch, Search } from 'lucide-react';
import { LoadingSpinner } from '@/components/LoadingSpinner';
import { Badge } from '@/components/ui/Badge';
import { Button } from '@/components/ui/Button';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/Card';
import { Input } from '@/components/ui/Input';
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from '@/components/ui/Table';
import { normalizeApiError } from '@/services/apiClient';
import { projectService } from '@/services/projectService';
import { reportService } from '@/services/reportService';

const PAGE_SIZE = 20;

export function ReportsPage() {
  const [selectedProjectId, setSelectedProjectId] = useState<string>('');
  const [reportType, setReportType] = useState<string>('all');
  const [search, setSearch] = useState('');
  const [page, setPage] = useState(0);

  const projectsQuery = useQuery({
    queryKey: ['projects', 'all'],
    queryFn: () => projectService.listProjects({ limit: 100 }),
  });

  const projects = projectsQuery.data ?? [];
  const activeProjectId = selectedProjectId || projects[0]?.id || '';

  const reportsQuery = useQuery({
    queryKey: ['reports', activeProjectId, reportType, page],
    enabled: Boolean(activeProjectId),
    queryFn: () =>
      reportService.listProjectReports(activeProjectId, {
        report_type: reportType === 'all' ? undefined : reportType,
        limit: PAGE_SIZE,
        offset: page * PAGE_SIZE,
      }),
  });

  const filtered = useMemo(() => {
    const q = search.trim().toLowerCase();
    return (reportsQuery.data ?? []).filter(
      (r) =>
        !q ||
        r.title.toLowerCase().includes(q) ||
        r.summary.toLowerCase().includes(q) ||
        r.report_type.toLowerCase().includes(q),
    );
  }, [reportsQuery.data, search]);

  if (projectsQuery.isLoading) {
    return <LoadingSpinner label="Loading investigation reports..." />;
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2">
          <select
            aria-label="Select project"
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
              placeholder="Search reports..."
              className="pl-9"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
            />
          </div>

          <select
            aria-label="Filter by report type"
            value={reportType}
            onChange={(e) => {
              setReportType(e.target.value);
              setPage(0);
            }}
            className="h-9 rounded-md border border-border bg-surface px-3 text-sm text-foreground"
          >
            <option value="all">All Report Types</option>
            <option value="bug_investigation">Bug Investigation</option>
            <option value="log_analysis">Log Analysis</option>
            <option value="root_cause_analysis">Root-Cause Analysis</option>
            <option value="performance_investigation">Performance Investigation</option>
            <option value="code_analysis">Code Analysis</option>
            <option value="test_failure">Test Failure</option>
            <option value="debugging">Debugging</option>
          </select>
        </div>
      </div>

      {!activeProjectId ? (
        <Card>
          <CardContent className="py-10 text-center text-sm text-foreground-muted">
            Create a project and run an investigation to generate reports.
          </CardContent>
        </Card>
      ) : reportsQuery.isLoading ? (
        <LoadingSpinner label="Loading reports..." />
      ) : reportsQuery.isError ? (
        <Card className="border-danger/40">
          <CardHeader>
            <CardTitle className="flex items-center gap-2 text-danger">
              <AlertCircle className="h-5 w-5" />
              <span>Failed to load reports</span>
            </CardTitle>
            <CardDescription>{normalizeApiError(reportsQuery.error).message}</CardDescription>
          </CardHeader>
        </Card>
      ) : filtered.length === 0 ? (
        <Card>
          <CardContent className="flex flex-col items-center py-12 text-center">
            <FileSearch className="h-10 w-10 text-foreground-muted" />
            <h2 className="mt-3 text-base font-semibold">No investigation reports found</h2>
            <p className="mt-1 text-xs text-foreground-muted">
              Reports appear here automatically once an engineering investigation completes.
            </p>
          </CardContent>
        </Card>
      ) : (
        <Table>
          <TableHeader>
            <TableRow>
              <TableHead>Title</TableHead>
              <TableHead>Type</TableHead>
              <TableHead>Evidence</TableHead>
              <TableHead>Confidence</TableHead>
              <TableHead>Created</TableHead>
              <TableHead className="text-right">View</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {filtered.map((rep) => (
              <TableRow key={rep.id}>
                <TableCell className="font-medium">
                  <Link to={`/reports/${rep.id}`} className="hover:text-primary">
                    {rep.title}
                  </Link>
                </TableCell>
                <TableCell className="font-mono text-xs">{rep.report_type}</TableCell>
                <TableCell className="text-xs">
                  <Badge variant="outline">{rep.evidence_references.length} ref(s)</Badge>
                </TableCell>
                <TableCell className="text-xs">
                  {rep.confidence_score != null ? (
                    <Badge variant={rep.confidence_score >= 0.7 ? 'success' : 'warning'}>
                      {Math.round(rep.confidence_score * 100)}%
                    </Badge>
                  ) : (
                    '—'
                  )}
                </TableCell>
                <TableCell className="text-xs text-foreground-muted">
                  {new Date(rep.created_at).toLocaleString()}
                </TableCell>
                <TableCell className="text-right">
                  <Link to={`/reports/${rep.id}`}>
                    <Button size="sm" variant="secondary">
                      <span>Open</span>
                      <ExternalLink className="h-3.5 w-3.5" />
                    </Button>
                  </Link>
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
            disabled={(reportsQuery.data?.length ?? 0) < PAGE_SIZE}
            onClick={() => setPage((p) => p + 1)}
          >
            Next
          </Button>
        </div>
      )}
    </div>
  );
}
