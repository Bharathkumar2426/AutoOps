import { useQuery } from '@tanstack/react-query';
import { AlertCircle, BrainCircuit, ExternalLink, ShieldQuestion } from 'lucide-react';
import { Link } from 'react-router-dom';
import { Badge } from '@/components/ui/Badge';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/Card';
import type { AutonomousRCAData } from '@/features/investigations/reportParser';
import { apiClient, normalizeApiError } from '@/services/apiClient';

interface AutonomousSummaryResponse {
  project_id: string;
  latest_report_id: string | null;
  latest_report_title: string | null;
  autonomous_rca: AutonomousRCAData;
}

export function AutonomousRCAPanel({ projectId }: { projectId: string }) {
  const summaryQuery = useQuery({
    queryKey: ['autonomous-rca', projectId],
    enabled: Boolean(projectId),
    queryFn: async () => {
      const res = await apiClient.get<AutonomousSummaryResponse>(
        `/api/v1/projects/${projectId}/investigations/autonomous-summary`,
      );
      return res.data;
    },
  });

  const data = summaryQuery.data;
  const rca = data?.autonomous_rca;

  return (
    <Card>
      <CardHeader>
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <CardTitle className="flex items-center gap-2 text-base">
              <BrainCircuit className="h-4 w-4 text-primary" />
              Autonomous Root-Cause Analysis
            </CardTitle>
            <CardDescription>
              Cross-module correlation across GitHub repositories, websites, monitoring incidents,
              logs, and performance tests.
            </CardDescription>
          </div>
          {data?.latest_report_id ? (
            <Link
              to={`/reports/${data.latest_report_id}`}
              className="inline-flex items-center gap-1 text-xs font-medium text-primary hover:underline"
            >
              Latest Report <ExternalLink className="h-3.5 w-3.5" />
            </Link>
          ) : null}
        </div>
      </CardHeader>
      <CardContent className="space-y-3 text-xs">
        {summaryQuery.isLoading ? (
          <p className="text-muted">Correlating project intelligence...</p>
        ) : summaryQuery.isError ? (
          <div className="flex items-center gap-2 rounded-md border border-rose-500/40 bg-rose-500/10 p-3 text-rose-400">
            <AlertCircle className="h-4 w-4 shrink-0" />
            <span>{normalizeApiError(summaryQuery.error).message}</span>
          </div>
        ) : rca ? (
          <>
            <p className="text-muted">{rca.correlation_note}</p>
            <div className="space-y-2">
              {rca.ranked_hypotheses.slice(0, 3).map((hyp) => (
                <div key={hyp.hypothesis_id} className="rounded-md border border-border/60 bg-background/40 p-3">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="flex items-center gap-1.5 font-medium">
                      <ShieldQuestion className="h-3.5 w-3.5 text-amber-400" />
                      {hyp.title}
                    </span>
                    <Badge variant={hyp.confidence >= 0.7 ? 'success' : 'warning'}>
                      {Math.round(hyp.confidence * 100)}% confidence
                    </Badge>
                  </div>
                  <p className="mt-1 text-muted">{hyp.confidence_explanation}</p>
                </div>
              ))}
            </div>
            {rca.prioritized_recommendations.length > 0 ? (
              <div className="space-y-1">
                <div className="font-medium text-muted">Prioritized Recommendations</div>
                {rca.prioritized_recommendations.slice(0, 3).map((rec, idx) => (
                  <div key={idx} className="flex flex-wrap items-center justify-between gap-2 rounded border border-border/50 p-2">
                    <span>{rec.action}</span>
                    <Badge variant={rec.safety_classification === 'safe_diagnostic' ? 'success' : 'warning'}>
                      {rec.priority} · {rec.safety_classification}
                    </Badge>
                  </div>
                ))}
              </div>
            ) : null}
          </>
        ) : null}
      </CardContent>
    </Card>
  );
}
