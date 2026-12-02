import React, { Suspense, useMemo, useState } from 'react';
import { FileCode2, FileText, Search } from 'lucide-react';
import { Badge } from '@/components/ui/Badge';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/Card';
import { Input } from '@/components/ui/Input';
import { useTheme } from '@/hooks/useTheme';
import { cn } from '@/utils/cn';
import type { SupportingEvidenceItem } from './reportParser';

const MonacoEditor = React.lazy(() => import('@monaco-editor/react'));

function detectLanguage(filePath: string): string {
  const lower = filePath.toLowerCase();
  if (lower.endsWith('.py')) return 'python';
  if (lower.endsWith('.ts') || lower.endsWith('.tsx')) return 'typescript';
  if (lower.endsWith('.js') || lower.endsWith('.jsx')) return 'javascript';
  if (lower.endsWith('.json')) return 'json';
  if (lower.endsWith('.yaml') || lower.endsWith('.yml')) return 'yaml';
  if (lower.endsWith('.md')) return 'markdown';
  return 'plaintext';
}

function sanitizeDisplayPath(filePath: string): string {
  // Strip Windows drive or Unix absolute prefixes if present to avoid exposing server paths
  const normalized = filePath.replace(/\\/g, '/');
  const parts = normalized.split('/').filter(Boolean);
  if (parts.length <= 2) return normalized;
  return parts.slice(-3).join('/');
}

export interface EvidenceExplorerProps {
  evidence: SupportingEvidenceItem[];
  evidenceReferences: string[];
  hypotheses: string[];
}

export function EvidenceExplorer({
  evidence,
  evidenceReferences,
  hypotheses,
}: EvidenceExplorerProps) {
  const { theme } = useTheme();
  const [search, setSearch] = useState('');
  const [selectedIdx, setSelectedIdx] = useState(0);

  const filtered = useMemo(() => {
    const q = search.trim().toLowerCase();
    if (!q) return evidence;
    return evidence.filter(
      (item) =>
        item.source_file.toLowerCase().includes(q) ||
        item.snippet.toLowerCase().includes(q) ||
        item.chunk_id.toLowerCase().includes(q),
    );
  }, [evidence, search]);

  const activeItem = filtered[selectedIdx] ?? filtered[0] ?? null;

  return (
    <Card>
      <CardHeader>
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <CardTitle>Evidence Explorer</CardTitle>
            <CardDescription>
              Retrieved source-code and log excerpts supporting this investigation.
            </CardDescription>
          </div>
          <Badge variant="outline">{evidenceReferences.length} reference(s)</Badge>
        </div>
      </CardHeader>
      <CardContent>
        {evidence.length === 0 ? (
          <div className="rounded-md border border-border bg-surface-muted/40 p-6 text-center text-xs text-foreground-muted">
            No workspace evidence excerpts were returned by the backend for this investigation.
          </div>
        ) : (
          <div className="grid gap-4 lg:grid-cols-12">
            {/* Evidence List */}
            <div className="space-y-3 lg:col-span-5">
              <div className="relative">
                <Search className="pointer-events-none absolute left-3 top-2.5 h-4 w-4 text-foreground-muted" />
                <Input
                  placeholder="Filter evidence by file or content..."
                  className="pl-9"
                  value={search}
                  onChange={(e) => {
                    setSearch(e.target.value);
                    setSelectedIdx(0);
                  }}
                />
              </div>

              {filtered.length === 0 ? (
                <p className="text-xs text-foreground-muted">No matching evidence items.</p>
              ) : (
                <ul className="max-h-80 space-y-1.5 overflow-y-auto pr-1">
                  {filtered.map((item, idx) => {
                    const isLog = item.source_file.toLowerCase().endsWith('.log');
                    const isSelected = activeItem?.chunk_id === item.chunk_id && idx === selectedIdx;
                    return (
                      <li key={`${item.chunk_id}-${idx}`}>
                        <button
                          type="button"
                          onClick={() => setSelectedIdx(idx)}
                          className={cn(
                            'flex w-full items-start justify-between gap-2 rounded-md border p-2.5 text-left text-xs transition-colors',
                            isSelected
                              ? 'border-primary bg-primary/10'
                              : 'border-border bg-surface hover:bg-surface-muted/50',
                          )}
                        >
                          <div className="flex min-w-0 items-center gap-2">
                            {isLog ? (
                              <FileText className="h-4 w-4 shrink-0 text-warning" />
                            ) : (
                              <FileCode2 className="h-4 w-4 shrink-0 text-primary" />
                            )}
                            <div className="min-w-0">
                              <p className="truncate font-mono font-medium text-foreground">
                                {sanitizeDisplayPath(item.source_file)}
                              </p>
                              <p className="truncate text-[11px] text-foreground-muted">
                                Chunk: {item.chunk_id}
                              </p>
                            </div>
                          </div>
                          {item.score != null && (
                            <Badge variant="outline" className="shrink-0">
                              {item.score.toFixed(2)}
                            </Badge>
                          )}
                        </button>
                      </li>
                    );
                  })}
                </ul>
              )}
            </div>

            {/* Detail Panel with Read-Only Monaco Editor */}
            <div className="space-y-3 lg:col-span-7">
              {activeItem ? (
                <>
                  <div className="flex flex-wrap items-center justify-between gap-2 rounded-md border border-border bg-surface-muted/40 px-3 py-2 text-xs">
                    <span className="font-mono font-medium text-foreground">
                      {sanitizeDisplayPath(activeItem.source_file)}
                    </span>
                    <span className="font-mono text-[11px] text-foreground-muted">
                      {activeItem.chunk_id}
                    </span>
                  </div>

                  <div className="overflow-hidden rounded-md border border-border">
                    <Suspense
                      fallback={
                        <pre className="max-h-64 overflow-auto bg-surface-muted p-3 font-mono text-xs">
                          {activeItem.snippet}
                        </pre>
                      }
                    >
                      <MonacoEditor
                        height="240px"
                        language={detectLanguage(activeItem.source_file)}
                        value={activeItem.snippet}
                        theme={theme === 'dark' ? 'vs-dark' : 'light'}
                        options={{
                          readOnly: true,
                          minimap: { enabled: false },
                          scrollBeyondLastLine: false,
                          fontSize: 12,
                          lineNumbers: 'on',
                          wordWrap: 'on',
                        }}
                      />
                    </Suspense>
                  </div>

                  {hypotheses.length > 0 && (
                    <div className="rounded-md border border-border bg-surface-muted/30 p-3 text-xs">
                      <p className="font-medium text-foreground">Related Root-Cause Hypotheses</p>
                      <ul className="mt-1 list-disc space-y-1 pl-4 text-foreground-muted">
                        {hypotheses.slice(0, 3).map((h, i) => (
                          <li key={i}>{h}</li>
                        ))}
                      </ul>
                    </div>
                  )}
                </>
              ) : null}
            </div>
          </div>
        )}
      </CardContent>
    </Card>
  );
}
