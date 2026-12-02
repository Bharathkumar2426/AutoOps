import { Bot, Layers } from 'lucide-react';
import { Badge } from '@/components/ui/Badge';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/Card';
import { StatusBadge } from '@/features/tasks/TaskStatusBadge';
import type { AgentRunResponse } from '@/types/workflow';
import type { ParsedReportData } from './reportParser';

export interface AgentActivityPanelProps {
  run: AgentRunResponse;
  parsedReport: ParsedReportData | null;
}

export function AgentActivityPanel({ run, parsedReport }: AgentActivityPanelProps) {
  const agents = parsedReport?.participatingAgents ?? [];
  const subtasks = parsedReport?.agentSubtasks ?? [];

  return (
    <Card>
      <CardHeader>
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <CardTitle className="flex items-center gap-2">
              <Bot className="h-4 w-4 text-primary" />
              <span>AI Agent Orchestration &amp; Activity</span>
            </CardTitle>
            <CardDescription>
              Overall orchestration run status and persisted multi-agent subtask results.
            </CardDescription>
          </div>
          <div className="flex items-center gap-2">
            <span className="text-xs text-foreground-muted">Orchestrator:</span>
            <Badge variant="outline" className="font-mono">
              {run.agent_name}
            </Badge>
            <StatusBadge status={run.execution_status} />
          </div>
        </div>
      </CardHeader>
      <CardContent className="space-y-4">
        {run.execution_status === 'queued' || run.execution_status === 'running' ? (
          <div className="rounded-md border border-border bg-surface-muted/40 p-4 text-xs text-foreground-muted">
            Investigation is currently <strong className="text-foreground">{run.execution_status}</strong>.
            Individual specialized agent subtask results are persisted and displayed once the
            orchestrator completes the investigation report.
          </div>
        ) : agents.length === 0 && subtasks.length === 0 ? (
          <div className="rounded-md border border-border bg-surface-muted/40 p-4 text-xs text-foreground-muted">
            No per-agent subtask breakdown was recorded for this run.
          </div>
        ) : (
          <>
            {agents.length > 0 && (
              <div>
                <p className="mb-2 text-xs font-medium uppercase tracking-wider text-foreground-muted">
                  Participating Agents ({agents.length})
                </p>
                <div className="grid gap-2.5 sm:grid-cols-2 lg:grid-cols-3">
                  {agents.map((ag) => (
                    <div
                      key={`${ag.name}-${ag.role}`}
                      className="rounded-md border border-border bg-surface-muted/40 p-3 text-xs"
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className="font-semibold text-foreground">{ag.name}</span>
                        <StatusBadge status={ag.status} />
                      </div>
                      <p className="mt-1 font-mono text-[11px] text-foreground-muted">
                        Role: {ag.role}
                      </p>
                    </div>
                  ))}
                </div>
              </div>
            )}

            {subtasks.length > 0 && (
              <div>
                <p className="mb-2 flex items-center gap-1.5 text-xs font-medium uppercase tracking-wider text-foreground-muted">
                  <Layers className="h-3.5 w-3.5" />
                  <span>Executed Subtasks ({subtasks.length})</span>
                </p>
                <div className="space-y-2">
                  {subtasks.map((st) => (
                    <div
                      key={st.subtask_id}
                      className="rounded-md border border-border bg-surface p-3 text-xs"
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <span className="font-medium text-foreground">{st.title}</span>
                        <div className="flex items-center gap-2">
                          <Badge variant="outline" className="font-mono">
                            {st.assigned_role}
                          </Badge>
                          <StatusBadge status={st.status} />
                        </div>
                      </div>
                      {Object.keys(st.details).length > 0 && (
                        <dl className="mt-2 space-y-1 border-t border-border pt-2 text-[11px] text-foreground-muted">
                          {Object.entries(st.details).map(([k, v]) => (
                            <div key={k} className="flex gap-2">
                              <dt className="shrink-0 font-medium text-foreground">{k}:</dt>
                              <dd className="break-words">
                                {typeof v === 'string' ? v : JSON.stringify(v)}
                              </dd>
                            </div>
                          ))}
                        </dl>
                      )}
                    </div>
                  ))}
                </div>
              </div>
            )}
          </>
        )}
      </CardContent>
    </Card>
  );
}
