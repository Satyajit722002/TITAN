import { apiRequest } from '@/lib/apiClient';
import type { WSEnvelope } from '@/lib/types';

export type WSConnectionState = 'connecting' | 'connected' | 'reconnecting' | 'disconnected' | 'error';

interface WSClientOptions {
  path: string;
  onMessage: (event: WSEnvelope) => void;
  onStateChange: (state: WSConnectionState) => void;
  onReconnect?: () => void;
  maxSeenIds?: number;
}

function resolveWSUrl(path: string, ticket: string): string {
  const envBase = (import.meta.env.VITE_WS_BASE_URL as string | undefined)?.replace(/\/$/, '');
  const base =
    envBase && envBase.length > 0
      ? envBase
      : `${window.location.protocol === 'https:' ? 'wss:' : 'ws:'}//${window.location.host}`;
  return `${base}${path}?ticket=${encodeURIComponent(ticket)}`;
}

/**
 * Single-use-ticket WebSocket lifecycle manager with exponential backoff + jitter,
 * sequence deduplication, and REST reconciliation callback on reconnect.
 */
export function createManagedWebSocket(options: WSClientOptions): { close: () => void } {
  let closed = false;
  let attempt = 0;
  let socket: WebSocket | null = null;
  let timer: number | null = null;
  let hasConnectedOnce = false;
  const seenSeq = new Set<number>();
  const maxSeen = options.maxSeenIds ?? 512;

  const scheduleReconnect = () => {
    if (closed) return;
    attempt += 1;
    const baseMs = Math.min(30_000, 1000 * 2 ** Math.min(attempt, 5));
    const jitter = Math.floor(Math.random() * 400);
    options.onStateChange('reconnecting');
    timer = window.setTimeout(() => {
      void connect();
    }, baseMs + jitter);
  };

  const connect = async () => {
    if (closed) return;
    options.onStateChange(hasConnectedOnce ? 'reconnecting' : 'connecting');
    try {
      // Always mint a fresh single-use ticket for every connection attempt.
      const { ticket } = await apiRequest<{ ticket: string; expires_in: number }>(
        '/api/v1/auth/ws-ticket',
        { method: 'POST' },
      );
      if (closed) return;

      const ws = new WebSocket(resolveWSUrl(options.path, ticket));
      socket = ws;

      ws.onopen = () => {
        if (closed) {
          ws.close();
          return;
        }
        attempt = 0;
        const isReconnect = hasConnectedOnce;
        hasConnectedOnce = true;
        options.onStateChange('connected');
        if (isReconnect) options.onReconnect?.();
      };

      ws.onmessage = (ev) => {
        try {
          const parsed = JSON.parse(String(ev.data)) as WSEnvelope;
          if (typeof parsed.seq === 'number') {
            if (seenSeq.has(parsed.seq)) return;
            if (seenSeq.size >= maxSeen) {
              const first = seenSeq.values().next().value;
              if (first !== undefined) seenSeq.delete(first);
            }
            seenSeq.add(parsed.seq);
          }
          options.onMessage(parsed);
        } catch {
          // Ignore malformed transient frames
        }
      };

      ws.onerror = () => {
        if (!closed) options.onStateChange('error');
      };

      ws.onclose = () => {
        socket = null;
        if (!closed) scheduleReconnect();
      };
    } catch {
      if (!closed) scheduleReconnect();
    }
  };

  void connect();

  return {
    close: () => {
      closed = true;
      if (timer !== null) {
        window.clearTimeout(timer);
        timer = null;
      }
      if (socket) {
        socket.close();
        socket = null;
      }
      options.onStateChange('disconnected');
    },
  };
}
