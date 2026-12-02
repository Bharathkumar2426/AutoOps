import { Construction } from 'lucide-react';
import { Badge } from '@/components/ui/Badge';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/Card';

export interface PlaceholderPageProps {
  title: string;
  description: string;
  targetPhase: string;
  plannedCapabilities: string[];
}

export function PlaceholderPage({
  title,
  description,
  targetPhase,
  plannedCapabilities,
}: PlaceholderPageProps) {
  return (
    <div className="space-y-6">
      <Card className="border-dashed">
        <CardHeader>
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2.5">
              <div className="rounded-md bg-warning/15 p-2 text-warning">
                <Construction className="h-5 w-5" />
              </div>
              <div>
                <CardTitle>{title}</CardTitle>
                <CardDescription>{description}</CardDescription>
              </div>
            </div>
            <Badge variant="warning">Placeholder · {targetPhase}</Badge>
          </div>
        </CardHeader>
        <CardContent className="space-y-3">
          <p className="text-sm text-foreground-muted">
            This view is scaffolded as part of the Phase 10.1 application shell. No synthetic
            project data is displayed here; live Phase 9 API integration for this module will be
            connected in {targetPhase}.
          </p>
          <div>
            <p className="mb-2 text-xs font-medium uppercase tracking-wider text-foreground-muted">
              Planned Integration Scope
            </p>
            <ul className="grid gap-1.5 text-sm text-foreground sm:grid-cols-2">
              {plannedCapabilities.map((item) => (
                <li key={item} className="flex items-center gap-2">
                  <span className="h-1.5 w-1.5 rounded-full bg-primary" />
                  <span>{item}</span>
                </li>
              ))}
            </ul>
          </div>
        </CardContent>
      </Card>
    </div>
  );
}
