import { ShieldCheck } from 'lucide-react';
import { Badge } from '@/components/ui/Badge';
import { Button } from '@/components/ui/Button';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/Card';
import { useAuth } from '@/hooks/useAuth';
import { useTheme } from '@/hooks/useTheme';

export function SettingsPage() {
  const { user, refreshProfile } = useAuth();
  const { theme, toggleTheme } = useTheme();

  return (
    <div className="space-y-6">
      <Card>
        <CardHeader>
          <CardTitle>User Profile</CardTitle>
          <CardDescription>Authenticated account details from GET /api/v1/auth/me</CardDescription>
        </CardHeader>
        <CardContent className="space-y-3 text-sm">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-border pb-2">
            <span className="text-foreground-muted">Display Name</span>
            <span className="font-medium">{user?.display_name}</span>
          </div>
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-border pb-2">
            <span className="text-foreground-muted">Email</span>
            <span className="font-mono text-xs">{user?.email}</span>
          </div>
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-border pb-2">
            <span className="text-foreground-muted">Platform Role</span>
            <Badge variant="primary">{user?.role}</Badge>
          </div>
          <div className="pt-1">
            <Button variant="secondary" size="sm" onClick={() => void refreshProfile()}>
              Refresh Profile
            </Button>
          </div>
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <CardTitle className="flex items-center gap-2">
            <ShieldCheck className="h-4 w-4 text-primary" />
            <span>Appearance & Session Security</span>
          </CardTitle>
          <CardDescription>
            Tokens are held in memory only; refresh tokens are never persisted in localStorage.
          </CardDescription>
        </CardHeader>
        <CardContent className="flex items-center justify-between gap-4">
          <div>
            <p className="text-sm font-medium">Color Theme</p>
            <p className="text-xs text-foreground-muted">Current mode: {theme}</p>
          </div>
          <Button variant="secondary" size="sm" onClick={toggleTheme}>
            Switch to {theme === 'dark' ? 'Light' : 'Dark'}
          </Button>
        </CardContent>
      </Card>
    </div>
  );
}
