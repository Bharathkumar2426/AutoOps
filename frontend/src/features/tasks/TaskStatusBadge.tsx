import { Badge, type BadgeVariant } from '@/components/ui/Badge';

const STATUS_VARIANTS: Record<string, BadgeVariant> = {
  completed: 'success',
  active: 'success',
  approved: 'success',
  running: 'primary',
  in_progress: 'primary',
  queued: 'warning',
  pending: 'warning',
  awaiting_approval: 'warning',
  paused: 'warning',
  failed: 'danger',
  rejected: 'danger',
  cancelled: 'outline',
  archived: 'outline',
};

const PRIORITY_VARIANTS: Record<string, BadgeVariant> = {
  critical: 'danger',
  high: 'warning',
  medium: 'primary',
  low: 'outline',
};

export function StatusBadge({ status }: { status: string }) {
  const variant = STATUS_VARIANTS[status.toLowerCase()] ?? 'default';
  return <Badge variant={variant}>{status}</Badge>;
}

export function PriorityBadge({ priority }: { priority: string }) {
  const variant = PRIORITY_VARIANTS[priority.toLowerCase()] ?? 'default';
  return <Badge variant={variant}>{priority}</Badge>;
}
