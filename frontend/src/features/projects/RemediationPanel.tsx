import { useState } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { AlertCircle, CheckCircle2, Play, RotateCcw, ShieldCheck, Wrench, XCircle } from 'lucide-react';
import { Badge } from '@/components/ui/Badge';
import { Button } from '@/components/ui/Button';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/Card';
import { normalizeApiError } from '@/services/apiClient';
import { remediationService } from '@/services/remediationService';
import type { RemediationResponse } from '@/types/remediation';

function statusBadge(status: RemediationResponse['status']) {
  if (status === 'applied') return <Badge variant="success">APPLIED</Badge>;
  if (status === 'approved') return <Badge variant="primary">APPROVED</Badge>;
  if (status === 'pending_approval') return <Badge variant="warning">PENDING APPROVAL</Badge>;
  if (status === 'rolled_back') return <Badge variant="default">ROLLED BACK</Badge>;
  return <Badge variant="danger">{status.toUpperCase()}</Badge>;
}

export function RemediationPanel({ projectId }: { projectId: string }) {
  const queryClient = useQueryClient();
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [panelError, setPanelError] = useState<string | null>(null);
  const [panelNotice, setPanelNotice] = useState<string | null>(null);

  const listQuery = useQuery({
    queryKey: ['remediations', projectId],
    enabled: Boolean(projectId),
    queryFn: () => remediationService.listRemediations(projectId),
  });

  const decideMutation = useMutation({
    mutationFn: ({ id, decision }: { id: string; decision: 'approve' | 'reject' | 'cancel' }) =>
      remediationService.decideRemediation(projectId, id, decision),
    onSuccess: (rem) => {
      setPanelError(null);
      setPanelNotice(`Remediation ${rem.id.slice(0, 8)} marked ${rem.status}.`);
      queryClient.invalidateQueries({ queryKey: ['remediations', projectId] });
    },
    onError: (err) => setPanelError(normalizeApiError(err).message),
  });

  const applyMutation = useMutation({
    mutationFn: (id: string) => remediationService.applyRemediation(projectId, id),
    onSuccess: (rem) => {
      setPanelError(null);
      setPanelNotice(`Patch applied safely to ${rem.target_file_path}.`);
      queryClient.invalidateQueries({ queryKey: ['remediations', projectId] });
    },
    onError: (err) => setPanelError(normalizeApiError(err).message),
  });

  const rollbackMutation = useMutation({
    mutationFn: (id: string) => remediationService.rollbackRemediation(projectId, id),
    onSuccess: (rem) => {
      setPanelError(null);
      setPanelNotice(`Rolled back patch on ${rem.target_file_path}.`);
      queryClient.invalidateQueries({ queryKey: ['remediations', projectId] });
    },
    onError: (err) => setPanelError(normalizeApiError(err).message),
  });

  const items = listQuery.data ?? [];
  const active = items.find((i) => i.id === selectedId) ?? (items.length > 0 ? items[0] : null);

  return (
    <Card>
      <CardHeader>
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <CardTitle className="flex items-center gap-2 text-base">
              <Wrench className="h-4 w-4 text-primary" />
              Autonomous Code Remediation &amp; Self-Healing
            </CardTitle>
            <CardDescription>
              Review evidence-backed patches, automated validation results, human approval
              decisions, safe workspace execution, and rollback.
            </CardDescription>
          </div>
          <Badge variant="default">{items.length} proposals</Badge>
        </div>
      </CardHeader>
      <CardContent className="space-y-4 text-xs">
        {panelError ? (
          <div className="flex items-center gap-2 rounded-md border border-rose-500/40 bg-rose-500/10 p-3 text-rose-400">
            <AlertCircle className="h-4 w-4 shrink-0" />
            <span>{panelError}</span>
          </div>
        ) : null}

        {panelNotice ? (
          <div className="flex items-center gap-2 rounded-md border border-emerald-500/40 bg-emerald-500/10 p-3 text-emerald-400">
            <CheckCircle2 className="h-4 w-4 shrink-0" />
            <span>{panelNotice}</span>
          </div>
        ) : null}

        {listQuery.isLoading ? (
          <p className="text-muted">Loading remediation proposals...</p>
        ) : items.length === 0 ? (
          <p className="text-muted">
            No remediation proposals yet. Propose a fix from a completed investigation report to
            review its diff and validation results.
          </p>
        ) : (
          <div className="space-y-3">
            <div className="flex flex-wrap gap-2">
              {items.map((rem) => (
                <button
                  key={rem.id}
                  type="button"
                  onClick={() => setSelectedId(rem.id)}
                  className={`flex items-center gap-2 rounded-md border px-3 py-1.5 text-left ${
                    active?.id === rem.id
                      ? 'border-primary bg-primary/10'
                      : 'border-border/60 bg-background/40'
                  }`}
                >
                  <span className="font-mono">{rem.target_file_path}</span>
                  {statusBadge(rem.status)}
                </button>
              ))}
            </div>

            {active ? (
              <div className="space-y-3 rounded-lg border border-border/70 bg-background/40 p-4">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <div className="font-mono text-sm font-semibold">{active.target_file_path}</div>
                    <div className="text-muted">{active.proposed_fix_rationale}</div>
                  </div>
                  <div className="flex items-center gap-2">
                    {statusBadge(active.status)}
                    <Badge
                      variant={
                        active.validation_status === 'passed'
                          ? 'success'
                          : active.validation_status === 'failed'
                            ? 'danger'
                            : 'warning'
                      }
                    >
                      Validation: {active.validation_status}
                    </Badge>
                  </div>
                </div>

                <div className="grid gap-2 sm:grid-cols-2">
                  <div className="rounded border border-border/50 p-2">
                    <div className="font-medium text-muted">Expected Outcome</div>
                    <div>{active.expected_outcome}</div>
                  </div>
                  <div className="rounded border border-border/50 p-2">
                    <div className="font-medium text-muted">Risk &amp; Impact</div>
                    <div>{active.risks_summary}</div>
                  </div>
                </div>

                <div>
                  <div className="mb-1 font-medium text-muted">Proposed Diff (Read-Only)</div>
                  <pre className="max-h-48 overflow-auto rounded-md border border-border/60 bg-zinc-950 p-3 font-mono text-[11px] text-zinc-200">
                    {active.unified_diff}
                  </pre>
                </div>

                <div className="flex flex-wrap items-center gap-2">
                  {active.status === 'pending_approval' ? (
                    <>
                      <Button
                        size="sm"
                        disabled={
                          active.validation_status === 'failed' || decideMutation.isPending
                        }
                        onClick={() =>
                          decideMutation.mutate({ id: active.id, decision: 'approve' })
                        }
                      >
                        <ShieldCheck className="h-3.5 w-3.5" />
                        Approve Fix
                      </Button>
                      <Button
                        size="sm"
                        variant="danger"
                        disabled={decideMutation.isPending}
                        onClick={() =>
                          decideMutation.mutate({ id: active.id, decision: 'reject' })
                        }
                      >
                        <XCircle className="h-3.5 w-3.5" />
                        Reject
                      </Button>
                    </>
                  ) : null}

                  {active.status === 'approved' ? (
                    <Button
                      size="sm"
                      disabled={applyMutation.isPending}
                      onClick={() => applyMutation.mutate(active.id)}
                    >
                      <Play className="h-3.5 w-3.5" />
                      {applyMutation.isPending ? 'Applying...' : 'Apply Approved Patch'}
                    </Button>
                  ) : null}

                  {active.status === 'applied' ? (
                    <Button
                      size="sm"
                      variant="secondary"
                      disabled={rollbackMutation.isPending}
                      onClick={() => rollbackMutation.mutate(active.id)}
                    >
                      <RotateCcw className="h-3.5 w-3.5" />
                      {rollbackMutation.isPending ? 'Rolling back...' : 'Rollback Patch'}
                    </Button>
                  ) : null}
                </div>
              </div>
            ) : null}
          </div>
        )}
      </CardContent>
    </Card>
  );
}
