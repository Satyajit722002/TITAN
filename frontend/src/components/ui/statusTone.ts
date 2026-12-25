export type BadgeTone = 'ok' | 'warn' | 'error' | 'info' | 'muted';

export function statusTone(status: string | undefined | null): BadgeTone {
  const s = (status ?? '').toLowerCase();
  if (['ok', 'healthy', 'completed', 'early_stopped', 'connected', 'ready', 'true'].includes(s)) return 'ok';
  if (['running', 'starting', 'queued', 'reconnecting', 'connecting'].includes(s)) return 'info';
  if (['stopping', 'stopped', 'interrupted', 'pilot', 'warning', 'low'].includes(s)) return 'warn';
  if (['failed', 'error', 'degraded', 'disconnected', 'cancelled'].includes(s)) return 'error';
  return 'muted';
}
