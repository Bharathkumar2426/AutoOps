import { AlertTriangle, CheckCircle2, Compass, Lightbulb, ShieldQuestion } from 'lucide-react';
import { Badge } from '@/components/ui/Badge';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/Card';
import type { InvestigationReportResponse } from '@/types/workflow';
import type { ParsedReportData } from './reportParser';

export interface RootCauseAnalysisPanelProps {
  report: InvestigationReportResponse;
  parsed: ParsedReportData;
}

export function RootCauseAnalysisPanel({ report, parsed }: RootCauseAnalysisPanelProps) {
  return (
    <div className="space-y-4">
      {/* Executive Summary & Confidence */}
      <Card>
        <CardHeader>
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <CardTitle>{report.title}</CardTitle>
              <CardDescription>
                Report Type: <span className="font-mono">{report.report_type}</span> · Generated{' '}
                {new Date(report.created_at).toLocaleString()}
              </CardDescription>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              {report.confidence_score != null ? (
                <Badge variant={report.confidence_score >= 0.7 ? 'success' : 'warning'}>
                  Confidence: {Math.round(report.confidence_score * 100)}%
                </Badge>
              ) : (
                <Badge variant="outline">Confidence: Unavailable</Badge>
              )}
              {parsed.providerInfo?.provider && (
                <Badge variant={parsed.providerInfo.simulated ? 'warning' : 'primary'}>
                  {parsed.providerInfo.provider}
                  {parsed.providerInfo.model ? ` (${parsed.providerInfo.model})` : ''}
                  {parsed.providerInfo.simulated ? ' · Simulated' : ''}
                </Badge>
              )}
            </div>
          </div>
        </CardHeader>
        <CardContent className="space-y-3 text-sm">
          {parsed.taskDescription && (
            <div className="rounded-md bg-surface-muted/40 p-3 text-xs text-foreground-muted">
              <span className="font-medium text-foreground">Task Description: </span>
              {parsed.taskDescription}
            </div>
          )}
          <p className="whitespace-pre-line text-sm text-foreground">{report.summary}</p>
        </CardContent>
      </Card>

      <div className="grid gap-4 lg:grid-cols-2">
        {/* Confirmed Evidence-Backed Findings */}
        <Card>
          <CardHeader>
            <CardTitle className="flex items-center gap-2 text-sm">
              <CheckCircle2 className="h-4 w-4 text-success" />
              <span>Evidence-Backed Findings</span>
            </CardTitle>
            <CardDescription>
              Direct observations traced to retrieved workspace evidence or agent subtasks.
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-2.5 text-xs">
            {parsed.ragFindings.length === 0 && parsed.agentSubtasks.length === 0 ? (
              <p className="text-foreground-muted">No confirmed findings recorded.</p>
            ) : (
              <>
                {parsed.ragFindings.map((f, idx) => (
                  <div key={idx} className="rounded-md border border-border bg-surface-muted/40 p-3">
                    <p className="font-medium text-foreground">{f.statement}</p>
                    {f.sources.length > 0 && (
                      <p className="mt-1 font-mono text-[11px] text-foreground-muted">
                        Sources: {f.sources.join(', ')}
                      </p>
                    )}
                  </div>
                ))}
                {parsed.agentSubtasks.map((st) => (
                  <div key={st.subtask_id} className="rounded-md border border-border p-3">
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-medium text-foreground">{st.title}</span>
                      <Badge variant="outline">{st.assigned_role}</Badge>
                    </div>
                  </div>
                ))}
              </>
            )}
          </CardContent>
        </Card>

        {/* Root-Cause Hypotheses */}
        <Card>
          <CardHeader>
            <CardTitle className="flex items-center gap-2 text-sm">
              <ShieldQuestion className="h-4 w-4 text-warning" />
              <span>Root-Cause Hypotheses</span>
            </CardTitle>
            <CardDescription>
              Probable causes inferred from evidence; distinguish from verified facts.
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-2 text-xs">
            {parsed.hypotheses.length === 0 ? (
              <p className="text-foreground-muted">No root-cause hypotheses recorded.</p>
            ) : (
              <ul className="space-y-2">
                {parsed.hypotheses.map((hyp, i) => (
                  <li
                    key={i}
                    className="rounded-md border border-warning/30 bg-warning/5 p-2.5 text-foreground"
                  >
                    {hyp}
                  </li>
                ))}
              </ul>
            )}
          </CardContent>
        </Card>

        {/* Recommended Corrective Actions */}
        <Card>
          <CardHeader>
            <CardTitle className="flex items-center gap-2 text-sm">
              <Lightbulb className="h-4 w-4 text-primary" />
              <span>Recommended Actions</span>
            </CardTitle>
          </CardHeader>
          <CardContent className="text-xs">
            {parsed.recommendations.length === 0 ? (
              <p className="text-foreground-muted">No recommendations provided.</p>
            ) : (
              <ul className="space-y-2">
                {parsed.recommendations.map((rec, i) => (
                  <li key={i} className="flex items-start gap-2 rounded-md border border-border p-2.5">
                    <Compass className="mt-0.5 h-3.5 w-3.5 shrink-0 text-primary" />
                    <span>{rec}</span>
                  </li>
                ))}
              </ul>
            )}
          </CardContent>
        </Card>

        {/* Known Limitations & Missing Evidence */}
        <Card>
          <CardHeader>
            <CardTitle className="flex items-center gap-2 text-sm">
              <AlertTriangle className="h-4 w-4 text-danger" />
              <span>Limitations &amp; Missing Evidence</span>
            </CardTitle>
          </CardHeader>
          <CardContent className="text-xs">
            {parsed.limitations.length === 0 ? (
              <p className="text-foreground-muted">No missing-evidence limitations reported.</p>
            ) : (
              <ul className="space-y-2">
                {parsed.limitations.map((lim, i) => (
                  <li
                    key={i}
                    className="rounded-md border border-danger/30 bg-danger/5 p-2.5 text-foreground"
                  >
                    {lim}
                  </li>
                ))}
              </ul>
            )}
          </CardContent>
        </Card>
      </div>

      {parsed.autonomousRca ? (
        <div className="grid gap-4 lg:grid-cols-2">
          <Card>
            <CardHeader>
              <CardTitle className="text-sm">Ranked Root-Cause Hypotheses</CardTitle>
              <CardDescription>{parsed.autonomousRca.correlation_note}</CardDescription>
            </CardHeader>
            <CardContent className="space-y-2.5 text-xs">
              {(parsed.autonomousRca.ranked_hypotheses ?? []).map((h) => (
                <div key={h.hypothesis_id} className="space-y-1 rounded-md border border-border p-3">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="font-semibold text-foreground">{h.title}</span>
                    <Badge variant={h.confidence >= 0.7 ? 'success' : 'warning'}>
                      {Math.round(h.confidence * 100)}% · {h.classification}
                    </Badge>
                  </div>
                  <p className="text-foreground-muted">{h.confidence_explanation}</p>
                  {h.supporting_evidence.length > 0 ? (
                    <div className="text-[11px] text-emerald-400">
                      Supporting: {h.supporting_evidence.join(' | ')}
                    </div>
                  ) : null}
                  {h.contradicting_evidence.length > 0 ? (
                    <div className="text-[11px] text-amber-300">
                      Contradicting: {h.contradicting_evidence.join(' | ')}
                    </div>
                  ) : null}
                </div>
              ))}
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <CardTitle className="text-sm">Chronological Incident Timeline</CardTitle>
              <CardDescription>
                Ordered sequence of correlated logs, incidents, and test/run events.
              </CardDescription>
            </CardHeader>
            <CardContent className="space-y-2 text-xs">
              {(parsed.autonomousRca.timeline ?? []).length === 0 ? (
                <p className="text-foreground-muted">No timestamped failure or recovery events observed.</p>
              ) : (
                <div className="max-h-60 space-y-1.5 overflow-y-auto pr-1">
                  {parsed.autonomousRca.timeline.map((ev, idx) => (
                    <div key={idx} className="rounded border border-border/60 p-2">
                      <div className="flex flex-wrap items-center justify-between gap-1 text-[11px] text-muted">
                        <span className="font-mono">{ev.source}</span>
                        <span>{new Date(ev.timestamp).toLocaleString()}</span>
                      </div>
                      <div className="mt-0.5 font-medium text-foreground">{ev.summary}</div>
                      <div className="font-mono text-[10px] text-muted">{ev.reference}</div>
                    </div>
                  ))}
                </div>
              )}
              {(parsed.autonomousRca.unresolved_questions ?? []).length > 0 ? (
                <div className="rounded border border-amber-500/30 bg-amber-500/10 p-2 text-[11px] text-amber-300">
                  Unresolved: {parsed.autonomousRca.unresolved_questions.join(' ')}
                </div>
              ) : null}
            </CardContent>
          </Card>
        </div>
      ) : null}
    </div>
  );
}
