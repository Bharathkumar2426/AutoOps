import React, { useState } from 'react';
import { AlertTriangle, FileArchive, FileCode2, FileText, Info, Trash2, UploadCloud } from 'lucide-react';
import { Badge } from '@/components/ui/Badge';
import { Button } from '@/components/ui/Button';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/Card';

const MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024; // 10 MB (aligned with RepositoryIndexer)
const ALLOWED_EXTENSIONS = new Set([
  '.py',
  '.ts',
  '.tsx',
  '.js',
  '.jsx',
  '.json',
  '.md',
  '.yaml',
  '.yml',
  '.log',
  '.txt',
  '.zip',
]);

interface ValidatedFileEntry {
  id: string;
  file: File;
  category: 'code' | 'log' | 'archive';
  status: 'validated' | 'rejected';
  reason?: string;
}

function getExtension(name: string): string {
  const idx = name.lastIndexOf('.');
  return idx >= 0 ? name.slice(idx).toLowerCase() : '';
}

function hasUnsafePathSegments(name: string): boolean {
  return name.includes('..') || name.includes('/') || name.includes('\\');
}

function classifyFile(ext: string): 'code' | 'log' | 'archive' {
  if (ext === '.zip') return 'archive';
  if (ext === '.log' || ext === '.txt') return 'log';
  return 'code';
}

export function ProjectIngestionPanel({
  projectId,
  hasConfiguredWorkspace,
}: {
  projectId: string;
  hasConfiguredWorkspace: boolean;
}) {
  const [entries, setEntries] = useState<ValidatedFileEntry[]>([]);
  const [uploadFeedback, setUploadFeedback] = useState<string | null>(null);

  const handleFilesSelected = (files: FileList | null) => {
    if (!files || files.length === 0) return;
    setUploadFeedback(null);

    const next: ValidatedFileEntry[] = [];
    for (const file of Array.from(files)) {
      const ext = getExtension(file.name);
      let status: 'validated' | 'rejected' = 'validated';
      let reason: string | undefined;

      if (hasUnsafePathSegments(file.name)) {
        status = 'rejected';
        reason = 'Unsafe path characters detected in filename.';
      } else if (!ALLOWED_EXTENSIONS.has(ext)) {
        status = 'rejected';
        reason = `Unsupported file type (${ext || 'no extension'}).`;
      } else if (file.size > MAX_FILE_SIZE_BYTES) {
        status = 'rejected';
        reason = 'Exceeds 10 MB per-file safety limit.';
      } else if (file.size === 0) {
        status = 'rejected';
        reason = 'File is empty (0 bytes).';
      }

      next.push({
        id: `${file.name}-${file.size}-${file.lastModified}`,
        file,
        category: classifyFile(ext),
        status,
        reason,
      });
    }

    setEntries((prev) => [...prev, ...next]);
  };

  const validCount = entries.filter((e) => e.status === 'validated').length;
  const rejectedCount = entries.filter((e) => e.status === 'rejected').length;

  const handleStageNotice = () => {
    setUploadFeedback(
      `Validated ${validCount} file(s) for project ${projectId}. Direct browser multipart upload is not yet exposed by the Phase 9 backend API (see capability note below).`,
    );
  };

  const renderIcon = (cat: ValidatedFileEntry['category']) => {
    if (cat === 'archive') return <FileArchive className="h-4 w-4 text-warning" />;
    if (cat === 'log') return <FileText className="h-4 w-4 text-primary" />;
    return <FileCode2 className="h-4 w-4 text-success" />;
  };

  return (
    <Card>
      <CardHeader>
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <CardTitle>Project Ingestion Foundation</CardTitle>
            <CardDescription>
              Select source files, ZIP archives, or application logs for validation and RAG staging.
            </CardDescription>
          </div>
          <Badge variant={hasConfiguredWorkspace ? 'success' : 'warning'}>
            {hasConfiguredWorkspace ? 'Workspace Path Indexing Active' : 'No Workspace Root Configured'}
          </Badge>
        </div>
      </CardHeader>
      <CardContent className="space-y-4">
        <div className="flex items-start gap-2.5 rounded-md border border-border bg-surface-muted/50 p-3 text-xs text-foreground-muted">
          <Info className="mt-0.5 h-4 w-4 shrink-0 text-primary" />
          <div className="space-y-1">
            <p className="font-medium text-foreground">Supported Backend Ingestion Mode</p>
            <p>
              Phase 9.4 currently indexes authorized server-side directories configured via a
              project Workspace (<code className="font-mono">configuration.root_path</code>) when an
              investigation runs. A dedicated authenticated browser upload endpoint (
              <code className="font-mono">POST /api/v1/projects/&#123;id&#125;/ingest</code>) is not
              yet exposed by the backend, so this interface validates files client-side without
              claiming server ingestion.
            </p>
          </div>
        </div>

        <label className="flex cursor-pointer flex-col items-center justify-center rounded-lg border-2 border-dashed border-border bg-surface-muted/30 px-4 py-6 text-center transition-colors hover:border-primary/60">
          <UploadCloud className="h-7 w-7 text-primary" />
          <span className="mt-2 text-sm font-medium">
            Select source files, .zip archives, or .log files
          </span>
          <span className="mt-1 text-xs text-foreground-muted">
            Allowed: .py, .ts, .tsx, .js, .json, .md, .yaml, .log, .txt, .zip (max 10 MB each)
          </span>
          <input
            type="file"
            multiple
            accept=".py,.ts,.tsx,.js,.jsx,.json,.md,.yaml,.yml,.log,.txt,.zip"
            className="sr-only"
            onChange={(e: React.ChangeEvent<HTMLInputElement>) => {
              handleFilesSelected(e.target.files);
              e.target.value = '';
            }}
          />
        </label>

        {entries.length > 0 && (
          <div className="space-y-2">
            <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
              <span className="text-foreground-muted">
                {validCount} validated · {rejectedCount} rejected
              </span>
              <div className="flex gap-2">
                <Button variant="ghost" size="sm" onClick={() => setEntries([])}>
                  Clear All
                </Button>
                <Button
                  size="sm"
                  disabled={validCount === 0}
                  onClick={handleStageNotice}
                >
                  Validate &amp; Check Upload Availability
                </Button>
              </div>
            </div>

            <ul className="divide-y divide-border rounded-md border border-border">
              {entries.map((entry) => (
                <li
                  key={entry.id}
                  className="flex items-center justify-between gap-3 px-3 py-2 text-xs"
                >
                  <div className="flex min-w-0 items-center gap-2.5">
                    {renderIcon(entry.category)}
                    <span className="truncate font-mono text-foreground">{entry.file.name}</span>
                    <span className="shrink-0 text-foreground-muted">
                      {(entry.file.size / 1024).toFixed(1)} KB
                    </span>
                  </div>
                  <div className="flex items-center gap-2">
                    {entry.status === 'validated' ? (
                      <Badge variant="success">Validated</Badge>
                    ) : (
                      <Badge variant="danger" title={entry.reason}>
                        {entry.reason}
                      </Badge>
                    )}
                    <button
                      type="button"
                      aria-label={`Remove ${entry.file.name}`}
                      onClick={() =>
                        setEntries((prev) => prev.filter((item) => item.id !== entry.id))
                      }
                      className="rounded p-1 text-foreground-muted hover:bg-surface-muted hover:text-danger"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  </div>
                </li>
              ))}
            </ul>
          </div>
        )}

        {uploadFeedback && (
          <div
            role="status"
            className="flex items-start gap-2 rounded-md border border-warning/40 bg-warning/10 p-3 text-xs text-warning"
          >
            <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
            <span>{uploadFeedback}</span>
          </div>
        )}
      </CardContent>
    </Card>
  );
}
