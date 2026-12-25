import { useQuery } from '@tanstack/react-query';
import { titanApi } from '@/lib/titanApi';
import { useAuthStore } from '@/stores/appStore';
import { PageHeader, Panel, StatusBadge } from '@/components/ui/Primitives';

export default function SettingsPage() {
  const user = useAuthStore((s) => s.user);
  const healthQ = useQuery({ queryKey: ['health'], queryFn: titanApi.health });

  return (
    <div className="space-y-5">
      <PageHeader
        title="Administration & Settings"
        description="Active session identity, RBAC role, backend connectivity, and documented platform limitations."
      />

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <Panel className="space-y-3 p-4 text-xs">
          <h2 className="text-sm font-medium">Current Account</h2>
          <div className="flex justify-between"><span className="text-[#8EA0B8]">Username</span><span className="font-mono">{user?.username ?? '—'}</span></div>
          <div className="flex justify-between"><span className="text-[#8EA0B8]">Role</span><StatusBadge label={user?.role ?? 'unknown'} tone="info" /></div>
          <div className="flex justify-between"><span className="text-[#8EA0B8]">Status</span><StatusBadge label={user?.is_active ? 'active' : 'inactive'} tone={user?.is_active ? 'ok' : 'error'} /></div>
          <p className="pt-2 text-[11px] text-[#8EA0B8]">
            User provisioning is managed exclusively via <code className="font-mono text-[#EDF2F8]">scripts/create_admin.py</code>; no user-mutation endpoints are exposed to the browser.
          </p>
        </Panel>

        <Panel className="space-y-3 p-4 text-xs">
          <h2 className="text-sm font-medium">Backend & Database</h2>
          <div className="flex justify-between"><span className="text-[#8EA0B8]">API Status</span><StatusBadge label={healthQ.data?.status ?? 'checking'} /></div>
          <div className="flex justify-between"><span className="text-[#8EA0B8]">Python</span><span className="font-mono">{healthQ.data?.python ?? '—'}</span></div>
          <div className="flex justify-between"><span className="text-[#8EA0B8]">Database</span><span className="font-mono">{healthQ.data?.database.database ?? '—'} ({healthQ.data?.database.user ?? '—'})</span></div>
          <div className="flex justify-between"><span className="text-[#8EA0B8]">Pool Size</span><span className="font-mono-num">{healthQ.data?.database.pool?.size ?? '—'}</span></div>
        </Panel>
      </div>
    </div>
  );
}
