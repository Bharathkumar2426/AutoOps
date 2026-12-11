import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { Activity, AlertCircle, CheckCircle2, Database, RefreshCw, ShieldAlert } from 'lucide-react';
import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { Badge } from '@/components/ui/Badge';
import { Button } from '@/components/ui/Button';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/Card';
import { normalizeApiError } from '@/services/apiClient';
import { monitoringService } from '@/services/monitoringService';

function healthBadge(status: string) {
  if (status === 'healthy') return <Badge variant="success">HEALTHY</Badge>;
  if (status === 'degraded') return <Badge variant="warning">DEGRADED</Badge>;
  return <Badge variant="danger">UNHEALTHY</Badge>;
}

export function MonitoringPanel({ projectId }: { projectId: string }) {
  const queryClient = useQueryClient();

  const overviewQuery = useQuery({
    queryKey: ['monitoring', 'overview', projectId],
    enabled: Boolean(projectId),
    queryFn: () => monitoringService.getProjectOverview(projectId, 20),
    refetchInterval: 15000,
  });

  const evaluateMutation = useMutation({
    mutationFn: () => monitoringService.evaluateNow(projectId),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ['monitoring', 'overview', projectId] });
    },
  });

  const data = overviewQuery.data;

  return (
    <Card>
      <CardHeader>
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <CardTitle className="flex items-center gap-2 text-base">
              <Activity className="h-4 w-4 text-primary" />
              Continuous Monitoring &amp; Observability
            </CardTitle>
            <CardDescription>
              Real-time API latency, error rates, database readiness, executor activity, and
              automated incident lifecycle.
            </CardDescription>
          </div>
          <div className="flex items-center gap-2">
            {data ? healthBadge(data.overall_status) : null}
            <Button
              size="sm"
              variant="secondary"
              disabled={evaluateMutation.isPending}
              onClick={() => evaluateMutation.mutate()}
            >
              <RefreshCw className="h-3.5 w-3.5" />
              {evaluateMutation.isPending ? 'Evaluating...' : 'Run Health Check'}
            </Button>
          </div>
        </div>
      </CardHeader>
      <CardContent className="space-y-4">
        {overviewQuery.isLoading ? (
          <p className="text-xs text-muted">Loading monitoring telemetry...</p>
        ) : overviewQuery.isError ? (
          <div className="flex items-center gap-2 rounded-md border border-rose-500/40 bg-rose-500/10 p-3 text-xs text-rose-400">
            <AlertCircle className="h-4 w-4 shrink-0" />
            <span>{normalizeApiError(overviewQuery.error).message}</span>
          </div>
        ) : data ? (
          <>
            <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
              <div className="rounded-md border border-border/60 bg-background/40 p-3">
                <div className="text-xs text-muted">API Requests / 5xx Rate</div>
                <div className="mt-1 text-lg font-semibold">
                  {data.api_metrics.total_requests}{' '}
                  <span className="text-xs font-normal text-muted">
                    ({(data.api_metrics.error_rate * 100).toFixed(1)}%)
                  </span>
                </div>
              </div>

              <div className="rounded-md border border-border/60 bg-background/40 p-3">
                <div className="text-xs text-muted">Latency (Avg / P95)</div>
                <div className="mt-1 text-lg font-semibold">
                  {data.api_metrics.avg_latency_ms}ms / {data.api_metrics.p95_latency_ms}ms
                </div>
              </div>

              <div className="rounded-md border border-border/60 bg-background/40 p-3">
                <div className="flex items-center gap-1 text-xs text-muted">
                  <Database className="h-3.5 w-3.5" /> Database &amp; Executors
                </div>
                <div className="mt-1 text-sm font-medium">
                  {data.dependencies.database_ok
                    ? `DB OK (${data.dependencies.database_latency_ms ?? '—'}ms)`
                    : 'DB Unavailable'}
                </div>
                <div className="text-[11px] text-muted">
                  Active runs: {data.executor_activity.active_runs}
                </div>
              </div>

              <div className="rounded-md border border-border/60 bg-background/40 p-3">
                <div className="text-xs text-muted">CPU / Memory</div>
                <div className="mt-1 text-sm font-medium">
                  {data.resources.cpu_percent !== null ? `${data.resources.cpu_percent}%` : 'Unavailable'}{' '}
                  /{' '}
                  {data.resources.memory_percent !== null
                    ? `${data.resources.memory_percent}%`
                    : 'Unavailable'}
                </div>
                <div className="text-[11px] text-muted">Source: {data.resources.source}</div>
              </div>
            </div>

            {data.snapshots.length > 0 ? (
              <div className="rounded-md border border-border/60 bg-background/30 p-3">
                <div className="mb-2 text-xs font-medium text-muted">
                  P95 Latency Trend ({data.snapshots.length} snapshots)
                </div>
                <div className="h-44 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart
                      data={data.snapshots.map((s) => ({
                        time: new Date(s.recorded_at).toLocaleTimeString([], {
                          hour: '2-digit',
                          minute: '2-digit',
                        }),
                        p95: s.p95_latency_ms,
                        errorPct: Number((s.error_rate * 100).toFixed(2)),
                      }))}
                    >
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.15)" />
                      <XAxis dataKey="time" tick={{ fontSize: 11 }} />
                      <YAxis tick={{ fontSize: 11 }} />
                      <Tooltip />
                      <Line
                        type="monotone"
                        dataKey="p95"
                        name="P95 Latency (ms)"
                        stroke="#38bdf8"
                        strokeWidth={2}
                        dot={false}
                      />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </div>
            ) : (
              <p className="text-xs text-muted">
                No historical monitoring snapshots recorded yet. Run a health check or wait for the
                periodic collector.
              </p>
            )}

            <div className="space-y-2">
              <div className="flex items-center justify-between text-xs font-medium text-muted">
                <span>Recent Incidents ({data.incidents.length})</span>
                <span>Open: {data.open_incidents_count}</span>
              </div>
              {data.incidents.length === 0 ? (
                <div className="flex items-center gap-2 rounded-md border border-emerald-500/30 bg-emerald-500/10 p-3 text-xs text-emerald-400">
                  <CheckCircle2 className="h-4 w-4 shrink-0" />
                  <span>No operational incidents detected.</span>
                </div>
              ) : (
                <div className="space-y-2">
                  {data.incidents.slice(0, 6).map((inc) => (
                    <div
                      key={inc.id}
                      className="flex flex-wrap items-start justify-between gap-2 rounded-md border border-border/60 bg-card/50 p-2.5 text-xs"
                    >
                      <div className="space-y-0.5">
                        <div className="flex items-center gap-1.5 font-medium">
                          <ShieldAlert className="h-3.5 w-3.5 text-amber-400" />
                          <span>{inc.title}</span>
                          <Badge variant={inc.status === 'open' ? 'danger' : 'success'}>
                            {inc.status.toUpperCase()}
                          </Badge>
                          <Badge variant="default">{inc.severity}</Badge>
                        </div>
                        <p className="text-muted">{inc.description}</p>
                      </div>
                      <div className="text-right text-[11px] text-muted">
                        <div>Occurrences: {inc.occurrence_count}</div>
                        <div>Last seen: {new Date(inc.last_seen_at).toLocaleString()}</div>
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </>
        ) : null}
      </CardContent>
    </Card>
  );
}
