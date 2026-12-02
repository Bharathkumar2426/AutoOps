import { useMemo } from 'react';
import { useQuery } from '@tanstack/react-query';
import { Link, useParams } from 'react-router-dom';
import { AlertCircle, ArrowLeft } from 'lucide-react';
import { LoadingSpinner } from '@/components/LoadingSpinner';
import { Button } from '@/components/ui/Button';
import { Card, CardDescription, CardHeader, CardTitle } from '@/components/ui/Card';
import { EvidenceExplorer } from '@/features/investigations/EvidenceExplorer';
import { parseInvestigationReport } from '@/features/investigations/reportParser';
import { RootCauseAnalysisPanel } from '@/features/investigations/RootCauseAnalysisPanel';
import { normalizeApiError } from '@/services/apiClient';
import { reportService } from '@/services/reportService';

export function ReportDetailPage() {
  const { reportId = '' } = useParams<{ reportId: string }>();

  const reportQuery = useQuery({
    queryKey: ['reports', 'detail', reportId],
    enabled: Boolean(reportId),
    queryFn: () => reportService.getReport(reportId),
  });

  const parsed = useMemo(
    () => (reportQuery.data ? parseInvestigationReport(reportQuery.data) : null),
    [reportQuery.data],
  );

  if (reportQuery.isLoading) {
    return <LoadingSpinner label="Loading investigation report..." />;
  }

  if (reportQuery.isError || !reportQuery.data || !parsed) {
    return (
      <Card className="border-danger/40">
        <CardHeader>
          <CardTitle className="flex items-center gap-2 text-danger">
            <AlertCircle className="h-5 w-5" />
            <span>Failed to load report</span>
          </CardTitle>
          <CardDescription>
            {reportQuery.error ? normalizeApiError(reportQuery.error).message : 'Report not found.'}
          </CardDescription>
        </CardHeader>
      </Card>
    );
  }

  const report = reportQuery.data;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <Link to="/reports">
          <Button variant="ghost" size="sm">
            <ArrowLeft className="h-4 w-4" />
            Reports
          </Button>
        </Link>
        <div className="flex items-center gap-2">
          {report.agent_run_id && (
            <Link to={`/investigations/${report.agent_run_id}`}>
              <Button variant="secondary" size="sm">
                View Agent Run
              </Button>
            </Link>
          )}
          <Link to={`/tasks/${report.task_id}`}>
            <Button variant="secondary" size="sm">
              View Task
            </Button>
          </Link>
        </div>
      </div>

      <RootCauseAnalysisPanel report={report} parsed={parsed} />
      <EvidenceExplorer
        evidence={parsed.supportingEvidence}
        evidenceReferences={parsed.evidenceReferences}
        hypotheses={parsed.hypotheses}
      />
    </div>
  );
}
