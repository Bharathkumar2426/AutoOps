import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it, vi } from 'vitest';
import { Badge } from '@/components/ui/Badge';
import { Button } from '@/components/ui/Button';
import { Dialog } from '@/components/ui/Dialog';
import { Dropdown } from '@/components/ui/Dropdown';
import { Input } from '@/components/ui/Input';

describe('UI primitives', () => {
  it('renders Button with loading state and disables interaction', async () => {
    const onClick = vi.fn();
    render(
      <Button isLoading onClick={onClick}>
        Save
      </Button>,
    );
    const btn = screen.getByRole('button', { name: /save/i });
    expect(btn).toBeDisabled();
    await userEvent.click(btn);
    expect(onClick).not.toHaveBeenCalled();
  });

  it('renders Input with label and validation error', () => {
    render(<Input label="Email" error="Invalid email" />);
    const input = screen.getByLabelText(/email/i);
    expect(input).toHaveAttribute('aria-invalid', 'true');
    expect(screen.getByRole('alert')).toHaveTextContent('Invalid email');
  });

  it('renders Badge variants', () => {
    render(<Badge variant="success">operational</Badge>);
    expect(screen.getByText('operational')).toBeInTheDocument();
  });

  it('opens and closes Dialog', async () => {
    const onClose = vi.fn();
    render(
      <Dialog open onClose={onClose} title="Confirm Action">
        <p>Dialog body</p>
      </Dialog>,
    );
    expect(screen.getByRole('dialog')).toBeInTheDocument();
    await userEvent.click(screen.getByRole('button', { name: /close dialog/i }));
    expect(onClose).toHaveBeenCalledTimes(1);
  });

  it('opens Dropdown and triggers item callback', async () => {
    const onSelect = vi.fn();
    render(
      <Dropdown
        trigger={<button type="button">Menu</button>}
        items={[{ label: 'Settings', onSelect }]}
      />,
    );
    await userEvent.click(screen.getByText('Menu'));
    await userEvent.click(screen.getByRole('menuitem', { name: 'Settings' }));
    expect(onSelect).toHaveBeenCalledTimes(1);
  });
});
