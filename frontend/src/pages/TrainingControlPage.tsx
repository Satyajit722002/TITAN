import { useEffect, useMemo, useState } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { Play, RotateCcw, Square, X } from 'lucide-react';
import type { EChartsOption } from 'echarts';
import { titanApi } from '@/lib/titanApi';
import { createManagedWebSocket, type WSConnectionState } from '@/lib/wsClient';
import { formatBytes, formatDateTime } from '@/lib/utils';
import type { ModelName, TrainingJob } from '@/lib/types';
import { useAuthStore } from '@/stores/appStore';
import { EChartBox } from '@/components/charts/EChartBox';
import { Button, ErrorBanner, PageHeader, Panel, StatusBadge } from '@/components/ui/Primitives';

export default function TrainingControlPage() {
  const user = useAuthStore((s) => s.user);
  const canControl = user?.role === 'admin' || user?.role === 'operator';
  const qc = useQueryClient();

  const [selectedJobId, setSelectedJobId] = useState<string | null>(null);
  const [wsState, setWsState] = useState<WSConnectionState>('disconnected');
  const [liveLines, setLiveLines] = useState<string[]>([]);
  const [modelName, setModelName] = useState<ModelName>('convnext_tiny');
  const [epochs, setEpochs] = useState(2);
  const [isSmoke, setIsSmoke] = useState(true);
  const [actionError, setActionError] = useState<string | null>(null);

  const jobsQ = useQuery({
    queryKey: ['training-jobs'],
    queryFn: () => titanApi.listJobs({ limit: 50 }),
    refetchInterval: 8_000,
  });

  const detailQ = useQuery({
    queryKey: ['training-job', selectedJobId],
    queryFn: () => titanApi.getJob(selectedJobId!),
    enabled: Boolean(selectedJobId),
    refetchInterval: 5_000,
  });

  const ckptsQ = useQuery({
    queryKey: ['training-ckpts', selectedJobId],
    queryFn: () => titanApi.jobCheckpoints(selectedJobId!),
    enabled: Boolean(selectedJobId),
  });

  const logsQ = useQuery({
    queryKey: ['training-logs', selectedJobId],
    queryFn: () => titanApi.jobLogs(selectedJobId!, 100),
    enabled: Boolean(selectedJobId),
  });

  const metricsQ = useQuery({
    queryKey: ['training-metrics', selectedJobId],
    queryFn: () => titanApi.jobMetrics(selectedJobId!),
    enabled: Boolean(selectedJobId),
    refetchInterval: 8_000,
  });

  const metricsOption = useMemo<EChartsOption | null>(() => {
    const eps = metricsQ.data?.epochs ?? [];
    if (!eps.length) return null;
    return {
      tooltip: { trigger: 'axis' },
      legend: { textStyle: { color: '#8EA0B8' } },
      grid: { left: 48, right: 20, top: 32, bottom: 26 },
      xAxis: { type: 'category', data: eps.map((e, i) => `E${e.epoch ?? i + 1}`), axisLabel: { color: '#8EA0B8' } },
      yAxis: { type: 'value', axisLabel: { color: '#8EA0B8' }, splitLine: { lineStyle: { color: '#263344' } } },
      series: [
        { name: 'Train Loss', type: 'line', data: eps.map((e) => (e.train_loss ?? null) as number | null), lineStyle: { color: '#5DE4C7' }, itemStyle: { color: '#5DE4C7' } },
        { name: 'Val Loss', type: 'line', data: eps.map((e) => (e.val_loss ?? null) as number | null), lineStyle: { color: '#F87171' }, itemStyle: { color: '#F87171' } },
      ],
    };
  }, [metricsQ.data]);

  useEffect(() => {
    if (!selectedJobId) {
      setWsState('disconnected');
      setLiveLines([]);
      return;
    }
    const client = createManagedWebSocket({
      path: `/ws/v1/training/${encodeURIComponent(selectedJobId)}`,
      onStateChange: setWsState,
      onReconnect: () => {
        void qc.invalidateQueries({ queryKey: ['training-job', selectedJobId] });
        void qc.invalidateQueries({ queryKey: ['training-jobs'] });
      },
      onMessage: (ev) => {
        if (ev.event_type === 'progress' && typeof ev.payload?.line === 'string') {
          setLiveLines((prev) => [...prev.slice(-199), String(ev.payload!.line)]);
        } else if (ev.event_type.startsWith('job_') || ev.event_type === 'snapshot') {
          void qc.invalidateQueries({ queryKey: ['training-job', selectedJobId] });
          void qc.invalidateQueries({ queryKey: ['training-jobs'] });
          void qc.invalidateQueries({ queryKey: ['training-ckpts', selectedJobId] });
        }
      },
    });
    return () => client.close();
  }, [selectedJobId, qc]);

  const submitMut = useMutation({
    mutationFn: () =>
      titanApi.createJob({
        model_name: modelName,
        profile: 'optimized',
        device: 'cuda:0',
        epochs,
        is_smoke_test: isSmoke,
        auto_start: true,
      }),
    onSuccess: (res) => {
      setActionError(null);
      setSelectedJobId(res.job.job_id);
      void qc.invalidateQueries({ queryKey: ['training-jobs'] });
    },
    onError: (err) => setActionError(err instanceof Error ? err.message : 'Submit failed.'),
  });

  const stopMut = useMutation({
    mutationFn: (id: string) => titanApi.stopJob(id, 'operator_stop', false),
    onSuccess: () => void qc.invalidateQueries({ queryKey: ['training-jobs'] }),
    onError: (err) => setActionError(err instanceof Error ? err.message : 'Stop failed.'),
  });

  const resumeMut = useMutation({
    mutationFn: (id: string) => titanApi.resumeJob(id),
    onSuccess: () => void qc.invalidateQueries({ queryKey: ['training-jobs'] }),
    onError: (err) => setActionError(err instanceof Error ? err.message : 'Resume failed.'),
  });

  const cancelMut = useMutation({
    mutationFn: (id: string) => titanApi.cancelJob(id),
    onSuccess: () => void qc.invalidateQueries({ queryKey: ['training-jobs'] }),
    onError: (err) => setActionError(err instanceof Error ? err.message : 'Cancel failed.'),
  });

  const activeJob: TrainingJob | undefined = detailQ.data?.job;
  const combinedLogs = liveLines.length > 0 ? liveLines : (logsQ.data?.lines ?? []);

  return (
    <div className="space-y-5">
      <PageHeader
        title="Training Control Center"
        description="Persistent PostgreSQL job queue, isolated subprocess supervision, dynamic epoch-boundary stop, and live WebSocket streaming."
        actions={selectedJobId ? <StatusBadge label={`ws: ${wsState}`} /> : undefined}
      />

      {actionError ? <ErrorBanner message={actionError} /> : null}

      <div className="grid grid-cols-1 gap-5 lg:grid-cols-3">
        <Panel className="space-y-4 p-4">
          <h2 className="text-sm font-medium">Submit Training Job</h2>
          <div>
            <label htmlFor="tr-model" className="mb-1 block text-xs text-[#8EA0B8]">Architecture</label>
            <select
              id="tr-model"
              value={modelName}
              onChange={(e) => setModelName(e.target.value as ModelName)}
              className="w-full rounded border border-[#263344] bg-[#0B1017] px-2.5 py-2 text-xs"
            >
              <option value="convnext_tiny">ConvNeXt Tiny</option>
              <option value="convnext_small">ConvNeXt Small</option>
              <option value="swin_tiny">Swin Transformer Tiny</option>
              <option value="swin_small">Swin Transformer Small</option>
            </select>
          </div>
          <div>
            <label htmlFor="tr-epochs" className="mb-1 block text-xs text-[#8EA0B8]">Epochs</label>
            <input
              id="tr-epochs"
              type="number"
              min={1}
              max={200}
              value={epochs}
              onChange={(e) => setEpochs(Number(e.target.value))}
              className="w-full rounded border border-[#263344] bg-[#0B1017] px-2.5 py-2 text-xs"
            />
          </div>
          <label className="flex items-center gap-2 text-xs text-[#8EA0B8]">
            <input type="checkbox" checked={isSmoke} onChange={(e) => setIsSmoke(e.target.checked)} />
            Isolated smoke-test workload
          </label>
          <p className="text-[11px] text-[#8EA0B8]">
            Cooperative stop requests take effect safely at the end of the current committed epoch.
          </p>
          <Button
            onClick={() => submitMut.mutate()}
            disabled={!canControl || submitMut.isPending}
            className="w-full"
          >
            <Play className="h-3.5 w-3.5" />
            {submitMut.isPending ? 'Submitting…' : 'Submit Job (202)'}
          </Button>
        </Panel>

        <Panel className="p-4 lg:col-span-2">
          <h2 className="mb-3 text-sm font-medium">Persistent Training Jobs</h2>
          {jobsQ.data?.items.length ? (
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-[#263344] text-[11px] uppercase text-[#8EA0B8]">
                  <tr>
                    <th className="py-2 pr-3">Model</th>
                    <th className="py-2 pr-3">Status</th>
                    <th className="py-2 pr-3">Experiment</th>
                    <th className="py-2">Created</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#263344]/60">
                  {jobsQ.data.items.map((j) => (
                    <tr
                      key={j.job_id}
                      onClick={() => { setSelectedJobId(j.job_id); setLiveLines([]); }}
                      className={`cursor-pointer transition-colors hover:bg-[#182334] ${selectedJobId === j.job_id ? 'bg-[#182334]' : ''}`}
                    >
                      <td className="py-2 pr-3 font-mono">{j.model_name} {j.is_smoke_test ? '(smoke)' : ''}</td>
                      <td className="py-2 pr-3"><StatusBadge label={j.status} /></td>
                      <td className="py-2 pr-3 font-mono text-[11px] text-[#8EA0B8]">{j.experiment_id ?? '—'}</td>
                      <td className="py-2 text-[#8EA0B8]">{formatDateTime(j.created_at)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <p className="py-10 text-center text-xs text-[#8EA0B8]">No training jobs recorded in PostgreSQL yet.</p>
          )}
        </Panel>
      </div>

      {activeJob ? (
        <Panel className="space-y-4 p-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <div className="flex items-center gap-2">
                <h2 className="font-mono text-sm font-semibold">{activeJob.job_id}</h2>
                <StatusBadge label={activeJob.status} />
              </div>
              <div className="mt-1 font-mono text-[11px] text-[#8EA0B8]">
                Experiment: {activeJob.experiment_id ?? 'pending'} · Profile: {activeJob.profile}
              </div>
            </div>
            {canControl ? (
              <div className="flex flex-wrap gap-2">
                <Button
                  variant="danger"
                  disabled={!['RUNNING', 'STARTING'].includes(activeJob.status) || stopMut.isPending}
                  onClick={() => stopMut.mutate(activeJob.job_id)}
                >
                  <Square className="h-3.5 w-3.5" />
                  Stop
                </Button>
                <Button
                  variant="secondary"
                  disabled={!['STOPPED', 'INTERRUPTED'].includes(activeJob.status) || !activeJob.experiment_id || resumeMut.isPending}
                  onClick={() => resumeMut.mutate(activeJob.job_id)}
                >
                  <RotateCcw className="h-3.5 w-3.5" />
                  Resume
                </Button>
                <Button
                  variant="ghost"
                  disabled={activeJob.status !== 'QUEUED' || cancelMut.isPending}
                  onClick={() => cancelMut.mutate(activeJob.job_id)}
                >
                  <X className="h-3.5 w-3.5" />
                  Cancel
                </Button>
              </div>
            ) : null}
          </div>

          <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
            <div>
              <h3 className="mb-2 text-xs font-medium uppercase tracking-wider text-[#8EA0B8]">
                Checkpoints (metadata only)
              </h3>
              {ckptsQ.data?.checkpoints.length ? (
                <div className="space-y-2">
                  {ckptsQ.data.checkpoints.map((c) => (
                    <div key={c.checkpoint_name} className="flex items-center justify-between rounded border border-[#263344] bg-[#0B1017] px-3 py-2 text-xs">
                      <span className="font-mono">{c.checkpoint_name}</span>
                      <span className="font-mono-num text-[#8EA0B8]">{formatBytes(c.size_bytes)}</span>
                    </div>
                  ))}
                </div>
              ) : (
                <p className="text-xs text-[#8EA0B8]">No checkpoints written yet.</p>
              )}
            </div>

            <div>
              <h3 className="mb-2 text-xs font-medium uppercase tracking-wider text-[#8EA0B8]">
                Live Stream & Logs
              </h3>
              <pre className="h-44 overflow-y-auto rounded border border-[#263344] bg-[#0B1017] p-3 font-mono text-[11px] leading-relaxed text-[#8EA0B8]">
                {combinedLogs.length ? combinedLogs.join('\n') : 'Waiting for log output…'}
              </pre>
            </div>
          </div>

          {metricsOption ? (
            <div>
              <h3 className="mb-2 text-xs font-medium uppercase tracking-wider text-[#8EA0B8]">
                Persisted Epoch Metrics ({metricsQ.data?.total_epochs ?? 0} epochs)
              </h3>
              <EChartBox option={metricsOption} ariaLabel="Persisted training job loss curves" className="h-56" />
            </div>
          ) : null}
        </Panel>
      ) : null}
    </div>
  );
}
