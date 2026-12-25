import { useEffect, useMemo, useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { Cpu } from 'lucide-react';
import type { EChartsOption } from 'echarts';
import { titanApi } from '@/lib/titanApi';
import { createManagedWebSocket, type WSConnectionState } from '@/lib/wsClient';
import { EChartBox } from '@/components/charts/EChartBox';
import { MetricCard, PageHeader, Panel, StatusBadge } from '@/components/ui/Primitives';

interface SamplePoint {
  time: string;
  freeMiB: number | null;
  allocMiB: number | null;
  reservedMiB: number | null;
}

export default function GPUObservatoryPage() {
  const [wsState, setWsState] = useState<WSConnectionState>('disconnected');
  const [history, setHistory] = useState<SamplePoint[]>([]);

  const statusQ = useQuery({
    queryKey: ['gpu-status'],
    queryFn: titanApi.gpuStatus,
    refetchInterval: 4_000,
  });

  useEffect(() => {
    const client = createManagedWebSocket({
      path: '/ws/v1/gpu',
      onStateChange: setWsState,
      onMessage: () => {
        void statusQ.refetch();
      },
    });
    return () => client.close();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    if (!statusQ.data?.cuda.available) return;
    const now = new Date().toLocaleTimeString();
    setHistory((prev) => [
      ...prev.slice(-29),
      {
        time: now,
        freeMiB: statusQ.data.cuda.free_vram_mib ?? null,
        allocMiB: statusQ.data.cuda.allocated_mib ?? null,
        reservedMiB: statusQ.data.cuda.reserved_mib ?? null,
      },
    ]);
  }, [statusQ.data]);

  const cuda = statusQ.data?.cuda;
  const coord = statusQ.data?.coordinator;

  const option = useMemo<EChartsOption>(
    () => ({
      tooltip: { trigger: 'axis' },
      legend: { textStyle: { color: '#8EA0B8' } },
      grid: { left: 56, right: 20, top: 36, bottom: 28 },
      xAxis: { type: 'category', data: history.map((h) => h.time), axisLabel: { color: '#8EA0B8', fontSize: 10 } },
      yAxis: {
        type: 'value',
        name: 'MiB',
        nameTextStyle: { color: '#8EA0B8' },
        axisLabel: { color: '#8EA0B8' },
        splitLine: { lineStyle: { color: '#263344' } },
      },
      series: [
        { name: 'Device Free', type: 'line', data: history.map((h) => h.freeMiB), smooth: true, lineStyle: { color: '#5DE4C7' }, itemStyle: { color: '#5DE4C7' } },
        { name: 'PyTorch Reserved', type: 'line', data: history.map((h) => h.reservedMiB), smooth: true, lineStyle: { color: '#8496FF' }, itemStyle: { color: '#8496FF' } },
        { name: 'PyTorch Allocated', type: 'line', data: history.map((h) => h.allocMiB), smooth: true, lineStyle: { color: '#E2B96B' }, itemStyle: { color: '#E2B96B' } },
      ],
    }),
    [history],
  );

  return (
    <div className="space-y-5">
      <PageHeader
        title="GPU Observatory"
        description="Real-time CUDA memory telemetry and atomic PostgreSQL advisory-lock ownership. Thermal floor: 80.0 °C · VRAM floor: 512.0 MiB."
        actions={<StatusBadge label={`ws: ${wsState}`} />}
      />

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <MetricCard
          label="GPU Device"
          value={cuda?.available ? (cuda.device_name ?? 'CUDA') : 'Unavailable'}
          subvalue={coord?.busy ? `Owner: ${coord.external_owner ?? coord.owner?.owner_kind}` : 'Idle — lock free'}
          tone={cuda?.available ? 'accent' : 'warn'}
          icon={<Cpu className="h-4 w-4 text-[#5DE4C7]" />}
        />
        <MetricCard
          label="Free VRAM (Device)"
          value={cuda?.free_vram_mib != null ? `${cuda.free_vram_mib.toFixed(0)} MiB` : '—'}
          subvalue={cuda?.total_vram_mib != null ? `Total ${cuda.total_vram_mib.toFixed(0)} MiB` : 'Sensor unavailable'}
          tone="ok"
        />
        <MetricCard
          label="PyTorch Allocated"
          value={cuda?.allocated_mib != null ? `${cuda.allocated_mib.toFixed(1)} MiB` : '—'}
          subvalue="Active process tensor allocations"
        />
        <MetricCard
          label="PyTorch Reserved"
          value={cuda?.reserved_mib != null ? `${cuda.reserved_mib.toFixed(1)} MiB` : '—'}
          subvalue={`Cache hits: ${statusQ.data?.cache.hits ?? 0} · Resident: ${statusQ.data?.cache.resident ?? 0}`}
        />
      </div>

      <Panel className="p-4">
        <h2 className="mb-2 text-sm font-medium">VRAM History (bounded 30 samples)</h2>
        {history.length ? (
          <EChartBox option={option} ariaLabel="GPU VRAM trend chart" className="h-72" />
        ) : (
          <p className="py-16 text-center text-xs text-[#8EA0B8]">Waiting for live CUDA telemetry samples…</p>
        )}
      </Panel>
    </div>
  );
}
