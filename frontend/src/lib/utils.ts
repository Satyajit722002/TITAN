import { clsx, type ClassValue } from 'clsx';
import { twMerge } from 'tailwind-merge';

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs));
}

export function formatBytes(bytes: number | null | undefined): string {
  if (bytes == null || !Number.isFinite(bytes)) return '—';
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KiB`;
  if (bytes < 1024 ** 3) return `${(bytes / 1024 ** 2).toFixed(2)} MiB`;
  return `${(bytes / 1024 ** 3).toFixed(2)} GiB`;
}

export function formatMs(ms: number | null | undefined): string {
  if (ms == null || !Number.isFinite(ms)) return '—';
  return ms >= 1000 ? `${(ms / 1000).toFixed(2)} s` : `${ms.toFixed(1)} ms`;
}

export function formatPct(value: number | null | undefined, isUnit = true): string {
  if (value == null || !Number.isFinite(value)) return '—';
  const pct = isUnit ? value * 100 : value;
  return `${pct.toFixed(2)}%`;
}

export function formatDateTime(iso: string | null | undefined): string {
  if (!iso) return '—';
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return d.toLocaleString(undefined, {
    year: 'numeric',
    month: 'short',
    day: '2-digit',
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
  });
}

export const MODEL_PARAMETER_COUNTS: Record<string, number> = {
  convnext_tiny: 27_895_012,
  convnext_small: 49_529_572,
  swin_tiny: 27_574_318,
  swin_small: 48_874_942,
};

export const MODEL_LABELS: Record<string, string> = {
  convnext_tiny: 'ConvNeXt Tiny',
  convnext_small: 'ConvNeXt Small',
  swin_tiny: 'Swin Transformer Tiny',
  swin_small: 'Swin Transformer Small',
};

export const XAI_METHOD_LABELS: Record<string, string> = {
  gradcam: 'Grad-CAM',
  gradcam_plus_plus: 'Grad-CAM++',
  saliency: 'Input Saliency',
  integrated_gradients: 'Integrated Gradients',
  occlusion: 'Occlusion Sensitivity',
};
