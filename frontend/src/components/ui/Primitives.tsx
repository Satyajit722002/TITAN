import type { ButtonHTMLAttributes, ReactNode } from 'react';
import { AlertCircle, Inbox } from 'lucide-react';
import { cn } from '@/lib/utils';
import { statusTone, type BadgeTone } from '@/components/ui/statusTone';

export function Panel({
  className,
  children,
}: {
  className?: string;
  children: ReactNode;
}) {
  return (
    <div
      className={cn(
        'rounded-lg border border-[#263344] bg-[#131C29] text-[#EDF2F8]',
        className,
      )}
    >
      {children}
    </div>
  );
}

export function PageHeader({
  title,
  description,
  actions,
}: {
  title: string;
  description?: string;
  actions?: ReactNode;
}) {
  return (
    <div className="mb-5 flex flex-col gap-3 border-b border-[#263344] pb-4 sm:flex-row sm:items-center sm:justify-between">
      <div>
        <h1 className="text-lg font-semibold tracking-tight text-[#EDF2F8]">{title}</h1>
        {description ? <p className="mt-1 text-xs text-[#8EA0B8]">{description}</p> : null}
      </div>
      {actions ? <div className="flex flex-wrap items-center gap-2">{actions}</div> : null}
    </div>
  );
}

export function MetricCard({
  label,
  value,
  subvalue,
  tone = 'neutral',
  icon,
}: {
  label: string;
  value: string | number;
  subvalue?: string;
  tone?: 'neutral' | 'ok' | 'warn' | 'error' | 'accent';
  icon?: ReactNode;
}) {
  const toneClass = {
    neutral: 'text-[#EDF2F8]',
    ok: 'text-[#4ADE80]',
    warn: 'text-[#E2B96B]',
    error: 'text-[#F87171]',
    accent: 'text-[#5DE4C7]',
  }[tone];

  return (
    <Panel className="p-4">
      <div className="flex items-center justify-between gap-2 text-[11px] font-medium uppercase tracking-wider text-[#8EA0B8]">
        <span>{label}</span>
        {icon}
      </div>
      <div className={cn('font-mono-num mt-2 text-2xl font-semibold', toneClass)}>{value}</div>
      {subvalue ? <div className="mt-1 truncate text-xs text-[#8EA0B8]">{subvalue}</div> : null}
    </Panel>
  );
}

const BADGE_STYLES: Record<BadgeTone, string> = {
  ok: 'border-[#4ADE80]/30 bg-[#4ADE80]/10 text-[#4ADE80]',
  warn: 'border-[#E2B96B]/30 bg-[#E2B96B]/10 text-[#E2B96B]',
  error: 'border-[#F87171]/30 bg-[#F87171]/10 text-[#F87171]',
  info: 'border-[#8496FF]/30 bg-[#8496FF]/10 text-[#8496FF]',
  muted: 'border-[#263344] bg-[#182334] text-[#8EA0B8]',
};

export function StatusBadge({ label, tone }: { label: string; tone?: BadgeTone }) {
  const resolved = tone ?? statusTone(label);
  return (
    <span
      className={cn(
        'inline-flex items-center gap-1.5 rounded border px-2 py-0.5 font-mono text-[11px] font-medium uppercase tracking-wide',
        BADGE_STYLES[resolved],
      )}
    >
      <span className="h-1.5 w-1.5 rounded-full bg-current" aria-hidden="true" />
      {label}
    </span>
  );
}

export function Button({
  variant = 'primary',
  className,
  ...props
}: ButtonHTMLAttributes<HTMLButtonElement> & {
  variant?: 'primary' | 'secondary' | 'danger' | 'ghost';
}) {
  const variants = {
    primary: 'bg-[#5DE4C7] text-[#0B1017] hover:bg-[#4cd3b6] font-medium',
    secondary: 'border border-[#263344] bg-[#182334] text-[#EDF2F8] hover:bg-[#202f45]',
    danger: 'border border-[#F87171]/40 bg-[#F87171]/15 text-[#F87171] hover:bg-[#F87171]/25',
    ghost: 'text-[#8EA0B8] hover:bg-[#182334] hover:text-[#EDF2F8]',
  };
  return (
    <button
      {...props}
      className={cn(
        'inline-flex cursor-pointer items-center justify-center gap-2 rounded-md px-3 py-1.5 text-xs transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#5DE4C7] disabled:cursor-not-allowed disabled:opacity-50',
        variants[variant],
        className,
      )}
    />
  );
}

export function EmptyState({
  title,
  description,
  action,
}: {
  title: string;
  description: string;
  action?: ReactNode;
}) {
  return (
    <Panel className="flex flex-col items-center justify-center px-6 py-12 text-center">
      <Inbox className="mb-3 h-8 w-8 text-[#8EA0B8]/60" aria-hidden="true" />
      <h3 className="text-sm font-medium text-[#EDF2F8]">{title}</h3>
      <p className="mt-1 max-w-md text-xs text-[#8EA0B8]">{description}</p>
      {action ? <div className="mt-4">{action}</div> : null}
    </Panel>
  );
}

export function ErrorBanner({
  title = 'Operation failed',
  message,
  requestId,
}: {
  title?: string;
  message: string;
  requestId?: string | null;
}) {
  return (
    <div
      role="alert"
      className="flex items-start gap-2.5 rounded-md border border-[#F87171]/40 bg-[#F87171]/10 px-3.5 py-2.5 text-xs text-[#FCA5A5]"
    >
      <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-[#F87171]" aria-hidden="true" />
      <div className="min-w-0">
        <div className="font-medium text-[#F87171]">{title}</div>
        <div className="mt-0.5 break-words">{message}</div>
        {requestId ? (
          <div className="font-mono-num mt-1 text-[10px] text-[#F87171]/75">
            Request ID: {requestId}
          </div>
        ) : null}
      </div>
    </div>
  );
}

export function Skeleton({ className }: { className?: string }) {
  return <div className={cn('animate-pulse rounded bg-[#182334]', className)} />;
}
