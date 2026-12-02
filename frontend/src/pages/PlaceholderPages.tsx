import { PlaceholderPage } from '@/components/PlaceholderPage';

export function ApprovalsPage() {
  return (
    <PlaceholderPage
      title="Human Approvals"
      description="Review, approve, execute, and rollback controlled workspace modifications."
      targetPhase="Phase 10.4"
      plannedCapabilities={[
        'Pending approval queue & diff preview',
        'Explicit approve / reject decisions',
        'SafePatcher execution & verification status',
        'One-click rollback & audit trail',
      ]}
    />
  );
}
