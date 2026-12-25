import { useMemo, useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import type { EChartsOption } from 'echarts';
import { titanApi } from '@/lib/titanApi';
import { EChartBox } from '@/components/charts/EChartBox';
import { PageHeader, Panel, Skeleton } from '@/components/ui/Primitives';

const DEFAULT_EXPS = [
  'convnext_tiny_20261218T200724_6d91e57b',
  'swin_tiny_20261218T211614_a8df7492',
];

export default function AnalyticsPage() {
  const [expId, setExpId] = useState(DEFAULT_EXPS[0]);

  const metricsQ = useQuery({
    queryKey: ['exp-metrics', expId],
    queryFn: () => titanApi.experimentMetrics(expId),
  });

  const epochs = useMemo(() => {
    const raw = metricsQ.data?.history;
    if (Array.isArray(raw)) return raw as Array<Record<string, unknown>>;
    if (raw && typeof raw === 'object' && Array.isArray((raw as { epochs?: unknown }).epochs)) {
      return (raw as { epochs: Array<Record<string, unknown>> }).epochs;
    }
    return [];
  }, [metricsQ.data]);

  const lossOption = useMemo<EChartsOption>(
    () => ({
      tooltip: { trigger: 'axis' },
      legend: { textStyle: { color: '#8EA0B8' } },
      grid: { left: 48, right: 20, top: 36, bottom: 28 },
      xAxis: { type: 'category', data: epochs.map((e, i) => `E${e.epoch ?? i + 1}`), axisLabel: { color: '#8EA0B8' } },
      yAxis: { type: 'value', axisLabel: { color: '#8EA0B8' }, splitLine: { lineStyle: { color: '#263344' } } },
      series: [
        { name: 'Train Loss', type: 'line', data: epochs.map((e) => (e.train_loss ?? null) as number | null), lineStyle: { color: '#5DE4C7' }, itemStyle: { color: '#5DE4C7' } },
        { name: 'Val Loss', type: 'line', data: epochs.map((e) => (e.val_loss ?? null) as number | null), lineStyle: { color: '#F87171' }, itemStyle: { color: '#F87171' } },
      ],
    }),
    [epochs],
  );

  const accOption = useMemo<EChartsOption>(
    () => ({
      tooltip: { trigger: 'axis' },
      legend: { textStyle: { color: '#8EA0B8' } },
      grid: { left: 48, right: 20, top: 36, bottom: 28 },
      xAxis: { type: 'category', data: epochs.map((e, i) => `E${e.epoch ?? i + 1}`), axisLabel: { color: '#8EA0B8' } },
      yAxis: { type: 'value', max: 100, axisLabel: { color: '#8EA0B8', formatter: '{value}%' }, splitLine: { lineStyle: { color: '#263344' } } },
      series: [
        { name: 'Train Top-1', type: 'line', data: epochs.map((e) => (e.train_top1 ?? e.train_accuracy ?? null) as number | null), lineStyle: { color: '#8496FF' }, itemStyle: { color: '#8496FF' } },
        { name: 'Val Top-1', type: 'line', data: epochs.map((e) => (e.val_top1 ?? e.val_accuracy ?? null) as number | null), lineStyle: { color: '#5DE4C7' }, itemStyle: { color: '#5DE4C7' } },
      ],
    }),
    [epochs],
  );

  return (
    <div className="space-y-5">
      <PageHeader
        title="Experiment Analytics"
        description="Training and validation learning curves read directly from persisted experiment history. Missing epochs are never interpolated."
        actions={
          <select
            aria-label="Select experiment"
            value={expId}
            onChange={(e) => setExpId(e.target.value)}
            className="rounded border border-[#263344] bg-[#0F1621] px-2.5 py-1.5 font-mono text-[11px]"
          >
            {DEFAULT_EXPS.map((id) => (
              <option key={id} value={id}>{id}</option>
            ))}
          </select>
        }
      />

      {metricsQ.isLoading ? (
        <Skeleton className="h-72 w-full" />
      ) : epochs.length ? (
        <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
          <Panel className="p-4">
            <h2 className="mb-2 text-sm font-medium">Loss Curves</h2>
            <EChartBox option={lossOption} ariaLabel="Training and validation loss" />
          </Panel>
          <Panel className="p-4">
            <h2 className="mb-2 text-sm font-medium">Top-1 Accuracy Curves</h2>
            <EChartBox option={accOption} ariaLabel="Training and validation Top-1 accuracy" />
          </Panel>
        </div>
      ) : (
        <Panel className="p-8 text-center text-xs text-[#8EA0B8]">No epoch history found for this experiment.</Panel>
      )}
    </div>
  );
}
