import { useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { titanApi } from '@/lib/titanApi';
import { formatDateTime, formatPct } from '@/lib/utils';
import { Button, PageHeader, Panel, Skeleton, StatusBadge } from '@/components/ui/Primitives';

const PAGE_SIZE = 20;

export default function HistoryPage() {
  const [tab, setTab] = useState<'predictions' | 'explanations'>('predictions');
  const [offset, setOffset] = useState(0);
  const [modelFilter, setModelFilter] = useState('');

  const predsQ = useQuery({
    queryKey: ['history-preds', modelFilter, offset],
    queryFn: () => titanApi.listPredictions({ model_name: modelFilter || undefined, limit: PAGE_SIZE, offset }),
    enabled: tab === 'predictions',
  });

  const explsQ = useQuery({
    queryKey: ['history-expls', modelFilter, offset],
    queryFn: () => titanApi.listExplanations({ model_name: modelFilter || undefined, limit: PAGE_SIZE, offset }),
    enabled: tab === 'explanations',
  });

  const total = tab === 'predictions' ? (predsQ.data?.total ?? 0) : (explsQ.data?.total ?? 0);

  return (
    <div className="space-y-5">
      <PageHeader
        title="Inference & Explainability History"
        description="Server-side paginated PostgreSQL history records."
        actions={
          <div className="flex items-center gap-2">
            <select
              aria-label="Filter by model"
              value={modelFilter}
              onChange={(e) => { setModelFilter(e.target.value); setOffset(0); }}
              className="rounded border border-[#263344] bg-[#0F1621] px-2.5 py-1.5 text-xs"
            >
              <option value="">All models</option>
              <option value="convnext_tiny">convnext_tiny</option>
              <option value="swin_tiny">swin_tiny</option>
            </select>
            <div className="flex rounded-md border border-[#263344] bg-[#0F1621] p-0.5 text-xs">
              <button
                type="button"
                onClick={() => { setTab('predictions'); setOffset(0); }}
                className={`rounded px-3 py-1 ${tab === 'predictions' ? 'bg-[#5DE4C7]/15 text-[#5DE4C7]' : 'text-[#8EA0B8]'}`}
              >
                Predictions
              </button>
              <button
                type="button"
                onClick={() => { setTab('explanations'); setOffset(0); }}
                className={`rounded px-3 py-1 ${tab === 'explanations' ? 'bg-[#5DE4C7]/15 text-[#5DE4C7]' : 'text-[#8EA0B8]'}`}
              >
                Explanations
              </button>
            </div>
          </div>
        }
      />

      <Panel className="p-4">
        {tab === 'predictions' ? (
          predsQ.isLoading ? (
            <Skeleton className="h-48 w-full" />
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-[#263344] text-[11px] uppercase text-[#8EA0B8]">
                  <tr>
                    <th className="py-2 pr-3">Model</th>
                    <th className="py-2 pr-3">Class</th>
                    <th className="py-2 pr-3">Confidence</th>
                    <th className="py-2 pr-3">Device</th>
                    <th className="py-2">Timestamp</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#263344]/60">
                  {(predsQ.data?.items ?? []).map((p, idx) => (
                    <tr key={p.prediction_id ?? idx}>
                      <td className="py-2 pr-3 font-mono">{p.model_name}</td>
                      <td className="py-2 pr-3">{p.predicted_class_name ?? `#${p.predicted_class_index}`}</td>
                      <td className="font-mono-num py-2 pr-3 text-[#5DE4C7]">{formatPct(p.confidence)}</td>
                      <td className="py-2 pr-3 font-mono text-[#8EA0B8]">{p.device ?? '—'}</td>
                      <td className="py-2 text-[#8EA0B8]">{formatDateTime(p.created_at)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )
        ) : explsQ.isLoading ? (
          <Skeleton className="h-48 w-full" />
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-[#263344] text-[11px] uppercase text-[#8EA0B8]">
                <tr>
                  <th className="py-2 pr-3">Method</th>
                  <th className="py-2 pr-3">Model</th>
                  <th className="py-2 pr-3">Target</th>
                  <th className="py-2 pr-3">Latency</th>
                  <th className="py-2">Timestamp</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#263344]/60">
                {(explsQ.data?.items ?? []).map((e) => (
                  <tr key={e.explanation_id}>
                    <td className="py-2 pr-3"><StatusBadge label={e.method} tone="info" /></td>
                    <td className="py-2 pr-3 font-mono">{e.model_name}</td>
                    <td className="py-2 pr-3">{e.target_class_name}</td>
                    <td className="font-mono-num py-2 pr-3">{e.latency_ms.toFixed(1)} ms</td>
                    <td className="py-2 text-[#8EA0B8]">{formatDateTime(e.created_at)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        <div className="mt-4 flex items-center justify-between border-t border-[#263344] pt-3 text-xs text-[#8EA0B8]">
          <span>Total records: {total}</span>
          <div className="flex gap-2">
            <Button variant="secondary" disabled={offset === 0} onClick={() => setOffset(Math.max(0, offset - PAGE_SIZE))}>
              Previous
            </Button>
            <Button variant="secondary" disabled={offset + PAGE_SIZE >= total} onClick={() => setOffset(offset + PAGE_SIZE)}>
              Next
            </Button>
          </div>
        </div>
      </Panel>
    </div>
  );
}
