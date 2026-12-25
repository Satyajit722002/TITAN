import { describe, expect, it, vi, beforeEach } from 'vitest';
import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { TitanAPIError } from '@/lib/apiClient';
import { formatBytes, formatMs, formatPct } from '@/lib/utils';
import { useAuthStore } from '@/stores/appStore';
import { StatusBadge } from '@/components/ui/Primitives';
import { statusTone } from '@/components/ui/statusTone';
import LoginPage from '@/pages/LoginPage';

describe('TITAN workstation utilities & error normalization', () => {
  beforeEach(() => {
    useAuthStore.getState().clearSession();
    vi.restoreAllMocks();
  });

  it('formats bytes, latency, and percentages deterministically', () => {
    expect(formatBytes(512)).toBe('512 B');
    expect(formatBytes(2048)).toBe('2.0 KiB');
    expect(formatBytes(null)).toBe('—');
    expect(formatMs(42.34)).toBe('42.3 ms');
    expect(formatMs(1250)).toBe('1.25 s');
    expect(formatPct(0.6568)).toBe('65.68%');
  });

  it('detects gpu_busy errors explicitly', () => {
    const err = new TitanAPIError(429, 'gpu_busy', 'GPU is busy', 'req-123');
    expect(err.isGpuBusy).toBe(true);
    expect(err.requestId).toBe('req-123');

    const other = new TitanAPIError(403, 'forbidden', 'Denied');
    expect(other.isGpuBusy).toBe(false);
  });

  it('maps status badges accurately without relying on color alone', () => {
    expect(statusTone('completed')).toBe('ok');
    expect(statusTone('running')).toBe('info');
    expect(statusTone('stopping')).toBe('warn');
    expect(statusTone('failed')).toBe('error');

    render(<StatusBadge label="STOPPED" />);
    expect(screen.getByText('STOPPED')).toBeInTheDocument();
  });

  it('validates login form and stores access token strictly in memory', async () => {
    render(
      <MemoryRouter>
        <LoginPage />
      </MemoryRouter>,
    );

    fireEvent.click(screen.getByRole('button', { name: /sign in/i }));
    await waitFor(() => {
      expect(screen.getByText('Username is required')).toBeInTheDocument();
      expect(screen.getByText('Password is required')).toBeInTheDocument();
    });

    useAuthStore.getState().setSession('tok-abc', {
      user_id: 'u1',
      username: 'admin',
      email: null,
      role: 'admin',
      is_active: true,
      created_at: null,
      last_login_at: null,
    });
    expect(useAuthStore.getState().accessToken).toBe('tok-abc');
    expect(window.localStorage?.getItem('access_token') ?? null).toBeNull();
    useAuthStore.getState().clearSession();
    expect(useAuthStore.getState().accessToken).toBeNull();
  });
});
