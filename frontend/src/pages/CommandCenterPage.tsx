import { Link } from 'react-router-dom';
import { useQuery } from '@tanstack/react-query';
import { Activity, Cpu, Database, Layers, PlayCircle } from 'lucide-react';
import { titanApi } from '@/lib/titanApi';
import { formatDateTime, formatPct } from '@/lib/utils';
import {
  ErrorBanner,
  MetricCard,
  PageHeader,
  Panel,
  Skeleton,
  StatusBadge,
} from '@/components/ui/Primitives';

export default function CommandCenterPage() {
  const healthQ = useQuery({ queryKey: ['health'], queryFn: titanApi.health, refetchInterval: 15_000 });
  const modelsQ = useQuery({ queryKey: ['models'], queryFn: titanApi.listModels });
  const queueQ = useQuery({ queryKey: ['training-queue'], queryFn: titanApi.trainingQueue, refetchInterval: 10_000 });
  const predsQ = useQuery({ queryKey: ['recent-predictions'], queryFn: () => titanApi.listPredictions({ limit: 5, offset: 0 }) });
  const explQ = useQuery({ queryKey: ['recent-explanations'], queryFn: () => titanApi.listExplanations({ limit: 5, offset: 0 }) });

  const readyModels = modelsQ.data?.models.filter((m) => m.ready).length ?? 0;
  const totalModels = modelsQ.data?.models.length ?? 4;

  return (
    <div className="space-y-5">
      <PageHeader
        title="Command Center"
        description="Live backend health, PostgreSQL status, GPU ownership, model readiness, and recent activity."
      />

      {healthQ.isError ? (
        <ErrorBanner
          title="Backend unreachable"
          message={healthQ.error instanceof Error ? healthQ.error.message : 'Unable to fetch /api/v1/health.'}
        />
      ) : null}

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <MetricCard
          label="API & PostgreSQL"
          value={healthQ.data?.database.healthy ? 'Healthy' : healthQ.isLoading ? '…' : 'Degraded'}
          subvalue={
            healthQ.data?.database.latency_ms != null
              ? `${healthQ.data.database.database} · ${healthQ.data.database.latency_ms.toFixed(1)} ms`
              : 'Waiting for probe'
          }
          tone={healthQ.data?.database.healthy ? 'ok' : 'warn'}
          icon={<Database className="h-4 w-4 text-[#5DE4C7]" />}
        />
        <MetricCard
          label="GPU Coordinator"
          value={healthQ.data?.gpu_coordinator.busy ? 'Busy' : 'Idle'}
          subvalue={
            healthQ.data?.gpu_coordinator.external_owner ??
            (healthQ.data?.gpu_coordinator.owner
              ? `${healthQ.data.gpu_coordinator.owner.owner_kind}:${healthQ.data.gpu_coordinator.owner.owner_id}`
              : `Queue ${healthQ.data?.gpu_coordinator.waiting ?? 0}/${healthQ.data?.gpu_coordinator.max_queue_size ?? 8}`)
          }
          tone={healthQ.data?.gpu_coordinator.busy ? 'warn' : 'ok'}
          icon={<Cpu className="h-4 w-4 text-[#8496FF]" />}
        />
        <MetricCard
          label="Ready Architectures"
          value={modelsQ.isLoading ? '…' : `${readyModels}/${totalModels}`}
          subvalue="Completed CIFAR-100 checkpoints"
          tone="accent"
          icon={<Layers className="h-4 w-4 text-[#5DE4C7]" />}
        />
        <MetricCard
          label="Active / Queued Jobs"
          value={queueQ.isLoading ? '…' : (queueQ.data?.total ?? 0)}
          subvalue="Persistent PostgreSQL training queue"
          tone={queueQ.data?.total ? 'warn' : 'neutral'}
          icon={<PlayCircle className="h-4 w-4 text-[#8496FF]" />}
        />
      </div>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <Panel className="p-4">
          <div className="mb-3 flex items-center justify-between">
            <h2 className="flex items-center gap-2 text-sm font-medium">
              <Activity className="h-4 w-4 text-[#5DE4C7]" />
              Recent Predictions
            </h2>
            <Link to="/history" className="text-xs text-[#5DE4C7] hover:underline">
              View all
            </Link>
          </div>
          {predsQ.isLoading ? (
            <Skeleton className="h-32 w-full" />
          ) : predsQ.data?.items.length ? (
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-[#263344] text-[11px] uppercase text-[#8EA0B8]">
                  <tr>
                    <th className="py-2 pr-3">Model</th>
                    <th className="py-2 pr-3">Predicted Class</th>
                    <th className="py-2 pr-3">Confidence</th>
                    <th className="py-2">Time</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#263344]/60">
                  {predsQ.data.items.map((p, idx) => (
                    <tr key={p.prediction_id ?? idx}>
                      <td className="py-2 pr-3 font-mono text-[#EDF2F8]">{p.model_name}</td>
                      <td className="py-2 pr-3">{p.predicted_class_name ?? `#${p.predicted_class_index}`}</td>
                      <td className="font-mono-num py-2 pr-3 text-[#5DE4C7]">{formatPct(p.confidence)}</td>
                      <td className="py-2 text-[#8EA0B8]">{formatDateTime(p.created_at)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <p className="py-6 text-center text-xs text-[#8EA0B8]">No persisted predictions recorded yet.</p>
          )}
        </Panel>

        <Panel className="p-4">
          <div className="mb-3 flex items-center justify-between">
            <h2 className="text-sm font-medium">Recent Explanations</h2>
            <Link to="/explainability" className="text-xs text-[#5DE4C7] hover:underline">
              Open Lab
            </Link>
          </div>
          {explQ.isLoading ? (
            <Skeleton className="h-32 w-full" />
          ) : explQ.data?.items.length ? (
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-[#263344] text-[11px] uppercase text-[#8EA0B8]">
                  <tr>
                    <th className="py-2 pr-3">Method</th>
                    <th className="py-2 pr-3">Model</th>
                    <th className="py-2 pr-3">Target</th>
                    <th className="py-2">Latency</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#263344]/60">
                  {explQ.data.items.map((e) => (
                    <tr key={e.explanation_id}>
                      <td className="py-2 pr-3">
                        <StatusBadge label={e.method} tone="info" />
                      </td>
                      <td className="py-2 pr-3 font-mono">{e.model_name}</td>
                      <td className="py-2 pr-3">{e.target_class_name}</td>
                      <td className="font-mono-num py-2 text-[#8EA0B8]">{e.latency_ms.toFixed(1)} ms</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <p className="py-6 text-center text-xs text-[#8EA0B8]">No persisted explanations recorded yet.</p>
          )}
        </Panel>
      </div>
    </div>
  );
}
