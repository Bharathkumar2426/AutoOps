import { Link, useParams } from 'react-router-dom';
import { useQuery } from '@tanstack/react-query';
import { ArrowLeft, CheckCircle2, XCircle } from 'lucide-react';
import { Badge } from '@/components/ui/Badge';
import { Card } from '@/components/ui/Card';
import { evaluationService } from '@/services/evaluationService';

export function EvaluationDetailPage() {
  const { evaluationId = '' } = useParams<{ evaluationId: string }>();

  const runQuery = useQuery({
    queryKey: ['evaluations', 'detail', evaluationId],
    queryFn: () => evaluationService.getEvaluationRun(evaluationId),
    enabled: Boolean(evaluationId),
  });

  if (runQuery.isLoading) {
    return <p className="p-6 text-sm text-slate-500">Loading evaluation report...</p>;
  }

  if (runQuery.isError || !runQuery.data) {
    return (
      <div className="space-y-4 p-6">
        <Link
          to="/evaluations"
          className="inline-flex items-center text-sm text-indigo-600 hover:underline"
        >
          <ArrowLeft className="mr-1 h-4 w-4" /> Back to Evaluations
        </Link>
        <p className="text-sm text-red-600">Unable to load evaluation report.</p>
      </div>
    );
  }

  const run = runQuery.data;
  const report = run.report_json || {};
  const failedCriteria = Array.isArray(report.failed_criteria)
    ? (report.failed_criteria as string[])
    : [];
  const limitations = Array.isArray(report.limitations) ? (report.limitations as string[]) : [];

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <div>
          <Link
            to="/evaluations"
            className="mb-2 inline-flex items-center text-xs font-medium text-indigo-600 hover:underline dark:text-indigo-400"
          >
            <ArrowLeft className="mr-1 h-3.5 w-3.5" /> Back to Evaluation Dashboard
          </Link>
          <h1 className="text-2xl font-bold text-slate-900 dark:text-slate-100">
            Evaluation Report: {run.dataset_id}
          </h1>
          <p className="text-xs text-slate-500">
            Run ID: {run.id} &middot; Version {run.dataset_version} &middot;{' '}
            {new Date(run.created_at).toLocaleString()}
          </p>
        </div>
        <div className="flex items-center gap-2">
          <Badge variant={run.is_simulated ? 'warning' : 'success'}>
            {run.is_simulated ? `${run.execution_mode.toUpperCase()} (SIMULATED)` : 'LIVE PROVIDER'}
          </Badge>
          {run.passed ? (
            <Badge variant="success">
              <CheckCircle2 className="mr-1 inline h-3.5 w-3.5" />
              PASSED
            </Badge>
          ) : (
            <Badge variant="danger">
              <XCircle className="mr-1 inline h-3.5 w-3.5" />
              FAILED
            </Badge>
          )}
        </div>
      </div>

      <Card className="p-5">
        <h2 className="mb-3 text-base font-semibold text-slate-900 dark:text-slate-100">
          Aggregate Metrics ({run.provider_name} / {run.model_name})
        </h2>
        <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 md:grid-cols-4">
          {Object.entries(run.aggregate_metrics || {}).map(([key, val]) => (
            <div
              key={key}
              className="rounded-md border border-slate-200 p-3 dark:border-slate-800"
            >
              <div className="text-xs text-slate-500">{key.replace(/_/g, ' ')}</div>
              <div className="mt-1 text-base font-semibold text-slate-900 dark:text-slate-100">
                {val === null || val === undefined
                  ? 'Unavailable'
                  : typeof val === 'number'
                    ? Number.isInteger(val)
                      ? val
                      : val.toFixed(4)
                    : typeof val === 'object'
                      ? JSON.stringify(val)
                      : String(val)}
              </div>
            </div>
          ))}
        </div>
      </Card>

      {failedCriteria.length > 0 && (
        <Card className="border-red-200 p-5 dark:border-red-900/40">
          <h2 className="mb-2 text-base font-semibold text-red-700 dark:text-red-300">
            Failed Threshold Criteria
          </h2>
          <ul className="list-disc space-y-1 pl-5 text-sm text-red-600 dark:text-red-300">
            {failedCriteria.map((c) => (
              <li key={c}>{c}</li>
            ))}
          </ul>
        </Card>
      )}

      {limitations.length > 0 && (
        <Card className="p-5">
          <h2 className="mb-2 text-base font-semibold text-slate-900 dark:text-slate-100">
            Limitations &amp; Unavailable Metrics
          </h2>
          <ul className="list-disc space-y-1 pl-5 text-sm text-slate-600 dark:text-slate-300">
            {limitations.map((lim) => (
              <li key={lim}>{lim}</li>
            ))}
          </ul>
        </Card>
      )}
    </div>
  );
}
