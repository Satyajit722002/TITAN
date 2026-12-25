import { useState } from 'react';
import { NavLink, Outlet, useNavigate } from 'react-router-dom';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import {
  Activity,
  BarChart3,
  Cpu,
  FlaskConical,
  GitCompare,
  History,
  LayoutDashboard,
  Layers,
  LogOut,
  Menu,
  PlayCircle,
  Settings,
  X,
} from 'lucide-react';
import { titanApi } from '@/lib/titanApi';
import { useAuthStore, useUIStore } from '@/stores/appStore';
import { cn } from '@/lib/utils';
import { Button, StatusBadge } from '@/components/ui/Primitives';

const NAV_ITEMS = [
  { to: '/', label: 'Command Center', icon: LayoutDashboard, end: true },
  { to: '/models', label: 'Model Registry', icon: Layers },
  { to: '/inference', label: 'Inference Studio', icon: Activity },
  { to: '/explainability', label: 'Explainability Lab', icon: FlaskConical },
  { to: '/training', label: 'Training Control', icon: PlayCircle },
  { to: '/gpu', label: 'GPU Observatory', icon: Cpu },
  { to: '/analytics', label: 'Experiment Analytics', icon: BarChart3 },
  { to: '/comparison', label: 'Comparison', icon: GitCompare },
  { to: '/history', label: 'History', icon: History },
  { to: '/settings', label: 'Admin & Settings', icon: Settings },
];

export function AppShell() {
  const [mobileOpen, setMobileOpen] = useState(false);
  const { user, clearSession } = useAuthStore();
  const { sidebarCollapsed } = useUIStore();
  const navigate = useNavigate();
  const qc = useQueryClient();

  const healthQuery = useQuery({
    queryKey: ['health'],
    queryFn: titanApi.health,
    refetchInterval: 15_000,
    retry: 1,
  });

  const handleLogout = async () => {
    try {
      await titanApi.logout();
    } catch {
      // Clear local session regardless
    }
    clearSession();
    qc.clear();
    navigate('/login', { replace: true });
  };

  const navContent = (
    <div className="flex h-full flex-col">
      <div className="flex h-14 items-center gap-2.5 border-b border-[#263344] px-4">
        <div className="flex h-7 w-7 items-center justify-center rounded border border-[#5DE4C7]/50 bg-[#5DE4C7]/10 font-mono text-xs font-bold text-[#5DE4C7]">
          T
        </div>
        {!sidebarCollapsed ? (
          <div className="min-w-0">
            <div className="truncate text-sm font-semibold tracking-wider text-[#EDF2F8]">TITAN</div>
            <div className="truncate font-mono text-[10px] text-[#8EA0B8]">ML WORKSTATION</div>
          </div>
        ) : null}
      </div>
      <nav aria-label="Primary" className="flex-1 space-y-0.5 overflow-y-auto p-2">
        {NAV_ITEMS.map(({ to, label, icon: Icon, end }) => (
          <NavLink
            key={to}
            to={to}
            end={end}
            onClick={() => setMobileOpen(false)}
            className={({ isActive }) =>
              cn(
                'flex items-center gap-2.5 rounded-md px-2.5 py-2 text-xs font-medium transition-colors',
                isActive
                  ? 'border border-[#5DE4C7]/30 bg-[#5DE4C7]/10 text-[#5DE4C7]'
                  : 'border border-transparent text-[#8EA0B8] hover:bg-[#182334] hover:text-[#EDF2F8]',
              )
            }
          >
            <Icon className="h-4 w-4 shrink-0" aria-hidden="true" />
            {!sidebarCollapsed ? <span className="truncate">{label}</span> : null}
          </NavLink>
        ))}
      </nav>
      <div className="border-t border-[#263344] p-3 text-[11px] text-[#8EA0B8]">
        <div className="font-mono text-[#EDF2F8]">{user?.username ?? '—'}</div>
        <div className="mt-0.5 flex items-center justify-between gap-2">
          <StatusBadge label={user?.role ?? 'unknown'} tone="info" />
          <Button variant="ghost" onClick={handleLogout} aria-label="Sign out" className="px-2 py-1">
            <LogOut className="h-3.5 w-3.5" />
          </Button>
        </div>
      </div>
    </div>
  );

  return (
    <div className="flex h-full min-h-screen bg-[#0B1017] text-[#EDF2F8]">
      {/* Desktop sidebar */}
      <aside
        className={cn(
          'hidden shrink-0 border-r border-[#263344] bg-[#0F1621] md:block',
          sidebarCollapsed ? 'w-16' : 'w-56',
        )}
      >
        {navContent}
      </aside>

      {/* Mobile drawer */}
      {mobileOpen ? (
        <div className="fixed inset-0 z-50 flex md:hidden">
          <div className="w-60 border-r border-[#263344] bg-[#0F1621]">{navContent}</div>
          <button
            type="button"
            aria-label="Close navigation menu"
            className="flex-1 bg-black/60"
            onClick={() => setMobileOpen(false)}
          />
        </div>
      ) : null}

      <div className="flex min-w-0 flex-1 flex-col">
        <header className="flex h-14 shrink-0 items-center justify-between gap-3 border-b border-[#263344] bg-[#0F1621]/90 px-4">
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => setMobileOpen((v) => !v)}
              className="rounded p-1.5 text-[#8EA0B8] hover:bg-[#182334] hover:text-[#EDF2F8] md:hidden"
              aria-label="Toggle navigation menu"
            >
              {mobileOpen ? <X className="h-4 w-4" /> : <Menu className="h-4 w-4" />}
            </button>
            <span className="font-mono text-[11px] text-[#8EA0B8]">
              Quadro T1000 · CIFAR-100 · FastAPI v1
            </span>
          </div>
          <div className="flex items-center gap-2">
            <StatusBadge
              label={
                healthQuery.isLoading
                  ? 'checking'
                  : healthQuery.data?.status === 'ok'
                    ? 'api ok'
                    : 'api offline'
              }
            />
            {healthQuery.data?.gpu_coordinator.busy ? (
              <StatusBadge label="gpu busy" tone="warn" />
            ) : (
              <StatusBadge label="gpu idle" tone="ok" />
            )}
          </div>
        </header>
        <main className="min-w-0 flex-1 overflow-y-auto p-4 sm:p-6">
          <Outlet />
        </main>
      </div>
    </div>
  );
}
