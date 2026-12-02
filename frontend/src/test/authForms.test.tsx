import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { MemoryRouter } from 'react-router-dom';
import { describe, expect, it, vi } from 'vitest';
import { AuthProvider } from '@/features/auth/AuthContext';
import { LoginPage } from '@/pages/LoginPage';
import { RegisterPage } from '@/pages/RegisterPage';
import { authService } from '@/services/authService';

function renderWithAuth(ui: React.ReactNode) {
  const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <QueryClientProvider client={qc}>
      <AuthProvider>
        <MemoryRouter>{ui}</MemoryRouter>
      </AuthProvider>
    </QueryClientProvider>,
  );
}

describe('LoginPage and RegisterPage validation', () => {
  it('validates LoginPage email and required password', async () => {
    renderWithAuth(<LoginPage />);
    await userEvent.click(screen.getByRole('button', { name: /sign in/i }));

    expect(await screen.findByText(/please enter a valid email address/i)).toBeInTheDocument();
    expect(await screen.findByText(/password is required/i)).toBeInTheDocument();
  });

  it('submits valid login credentials via authService', async () => {
    const spy = vi.spyOn(authService, 'login').mockResolvedValueOnce({
      access_token: 'acc.jwt.token',
      refresh_token: 'ref_token_value',
      token_type: 'bearer',
      expires_in: 1800,
      user: {
        id: 'u1',
        email: 'dev@autoops.ai',
        display_name: 'Dev User',
        role: 'developer',
        is_active: true,
        created_at: '2026-12-01T00:00:00Z',
      },
    });

    renderWithAuth(<LoginPage />);
    await userEvent.type(screen.getByLabelText(/email/i), 'dev@autoops.ai');
    await userEvent.type(screen.getByLabelText(/password/i), 'StrongPass!2026');
    await userEvent.click(screen.getByRole('button', { name: /sign in/i }));

    await waitFor(() => expect(spy).toHaveBeenCalledTimes(1));
    spy.mockRestore();
  });

  it('validates RegisterPage password strength requirements', async () => {
    renderWithAuth(<RegisterPage />);
    await userEvent.type(screen.getByLabelText(/display name/i), 'Jane');
    await userEvent.type(screen.getByLabelText(/email/i), 'jane@autoops.ai');
    await userEvent.type(screen.getByLabelText(/password/i), 'weak');
    await userEvent.click(screen.getByRole('button', { name: /create account/i }));

    expect(
      await screen.findByText(/password must be at least 10 characters long/i),
    ).toBeInTheDocument();
  });
});
