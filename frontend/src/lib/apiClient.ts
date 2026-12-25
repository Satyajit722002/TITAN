import { useAuthStore } from '@/stores/appStore';
import type { APIErrorPayload, TokenResponse } from '@/lib/types';

const API_BASE = (import.meta.env.VITE_API_BASE_URL as string | undefined)?.replace(/\/$/, '') ?? '';

export class TitanAPIError extends Error {
  readonly status: number;
  readonly errorCode: string;
  readonly requestId: string | null;

  constructor(status: number, errorCode: string, message: string, requestId: string | null = null) {
    super(message);
    this.name = 'TitanAPIError';
    this.status = status;
    this.errorCode = errorCode;
    this.requestId = requestId;
  }

  get isGpuBusy(): boolean {
    return this.status === 429 && this.errorCode === 'gpu_busy';
  }
}

let refreshInFlight: Promise<string | null> | null = null;

export async function refreshAccessToken(): Promise<string | null> {
  if (refreshInFlight) return refreshInFlight;
  refreshInFlight = (async () => {
    try {
      const resp = await fetch(`${API_BASE}/api/v1/auth/refresh`, {
        method: 'POST',
        credentials: 'include',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({}),
      });
      if (!resp.ok) {
        useAuthStore.getState().clearSession();
        return null;
      }
      const data = (await resp.json()) as TokenResponse;
      useAuthStore.getState().setSession(data.access_token, data.user);
      return data.access_token;
    } catch {
      useAuthStore.getState().clearSession();
      return null;
    } finally {
      refreshInFlight = null;
    }
  })();
  return refreshInFlight;
}

interface RequestOptions extends Omit<RequestInit, 'body'> {
  body?: BodyInit | Record<string, unknown> | null;
  skipAuth?: boolean;
  retryOn401?: boolean;
  timeoutMs?: number;
}

async function parseError(resp: Response): Promise<TitanAPIError> {
  let payload: Partial<APIErrorPayload> = {};
  try {
    payload = (await resp.json()) as Partial<APIErrorPayload>;
  } catch {
    // Non-JSON error body
  }
  const message =
    typeof payload.message === 'string' && payload.message.length > 0
      ? payload.message
      : `Request failed with HTTP ${resp.status}`;
  return new TitanAPIError(
    resp.status,
    typeof payload.error_code === 'string' ? payload.error_code : 'http_error',
    message,
    payload.request_id ?? resp.headers.get('X-Request-ID'),
  );
}

export async function apiRequest<T>(path: string, options: RequestOptions = {}): Promise<T> {
  const {
    body,
    skipAuth = false,
    retryOn401 = true,
    timeoutMs = 90_000,
    headers: rawHeaders,
    signal: externalSignal,
    ...rest
  } = options;

  const headers = new Headers(rawHeaders);
  const token = useAuthStore.getState().accessToken;
  if (!skipAuth && token) {
    headers.set('Authorization', `Bearer ${token}`);
  }

  let fetchBody: BodyInit | null | undefined;
  if (body instanceof FormData || body instanceof Blob || typeof body === 'string') {
    fetchBody = body;
  } else if (body != null) {
    if (!headers.has('Content-Type')) {
      headers.set('Content-Type', 'application/json');
    }
    fetchBody = JSON.stringify(body);
  }

  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(), timeoutMs);
  const onExternalAbort = () => controller.abort();
  externalSignal?.addEventListener('abort', onExternalAbort, { once: true });

  try {
    const resp = await fetch(`${API_BASE}${path}`, {
      ...rest,
      headers,
      body: fetchBody,
      credentials: 'include',
      signal: controller.signal,
    });

    if (resp.status === 401 && !skipAuth && retryOn401) {
      const nextToken = await refreshAccessToken();
      if (nextToken) {
        return apiRequest<T>(path, { ...options, retryOn401: false });
      }
    }

    if (!resp.ok) {
      throw await parseError(resp);
    }

    return (await resp.json()) as T;
  } catch (err) {
    if (err instanceof TitanAPIError) throw err;
    if (err instanceof DOMException && err.name === 'AbortError') {
      throw new TitanAPIError(0, 'aborted', 'Request was cancelled or timed out.');
    }
    throw new TitanAPIError(0, 'network_error', err instanceof Error ? err.message : 'Network failure');
  } finally {
    window.clearTimeout(timer);
    externalSignal?.removeEventListener('abort', onExternalAbort);
  }
}

export async function fetchArtifactBlobUrl(artifactId: string, signal?: AbortSignal): Promise<string> {
  const token = useAuthStore.getState().accessToken;
  const headers = new Headers();
  if (token) headers.set('Authorization', `Bearer ${token}`);
  const resp = await fetch(`${API_BASE}/api/v1/artifacts/${encodeURIComponent(artifactId)}`, {
    headers,
    credentials: 'include',
    signal,
  });
  if (!resp.ok) {
    throw await parseError(resp);
  }
  const blob = await resp.blob();
  return URL.createObjectURL(blob);
}
