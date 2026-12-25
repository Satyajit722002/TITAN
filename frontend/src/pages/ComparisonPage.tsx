import { useQuery } from '@tanstack/react-query';
import { titanApi } from '@/lib/titanApi';
import { MODEL_LABELS, MODEL_PARAMETER_COUNTS } from '@/lib/utils';
import { PageHeader, Panel, Skeleton, StatusBadge } from '@/components/ui/Primitives';

export default function ComparisonPage() {
  const modelsQ = useQuery({ queryKey: ['models'], queryFn: titanApi.listModels });
  const benchQ = useQuery({ queryKey: ['benchmarks'], queryFn: titanApi.benchmarks });

  const benchMap = (benchQ.data?.inference_verification as { benchmarks?: Record<string, Record<string, unknown>> } | null)?.benchmarks ?? {};

  return (
    <div className="space-y-5">
      <PageHeader
        title="Architecture Comparison"
        description="Controlled comparison of completed Tiny architectures on NVIDIA Quadro T1000 (fp32, CIFAR-100). Pilot models are marked separately."
      />

      <Panel className="p-4">
        <h2 className="mb-3 text-sm font-medium">Verified Parameter Counts & Readiness</h2>
        {modelsQ.isLoading ? (
          <Skeleton className="h-40 w-full" />
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-[#263344] text-[11px] uppercase text-[#8EA0B8]">
                <tr>
                  <th className="py-2 pr-3">Architecture</th>
                  <th className="py-2 pr-3">Parameters</th>
                  <th className="py-2 pr-3">Readiness</th>
                  <th className="py-2 pr-3">Cold Start</th>
                  <th className="py-2 pr-3">Warm E2E Median</th>
                  <th className="py-2">Peak Alloc VRAM</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#263344]/60">
                {(modelsQ.data?.models ?? []).map((m) => {
                  const b = benchMap[m.model_name] as {
                    cold_start_ms?: number;
                    warm_end_to_end?: { median_ms?: number };
                    peak_allocated_mib?: number;
                  } | undefined;
                  return (
                    <tr key={m.model_name}>
                      <td className="py-2 pr-3 font-medium">{MODEL_LABELS[m.model_name]}</td>
                      <td className="font-mono-num py-2 pr-3">{(MODEL_PARAMETER_COUNTS[m.model_name] ?? 0).toLocaleString()}</td>
                      <td className="py-2 pr-3">
                        <StatusBadge label={m.ready ? 'completed' : 'pilot only'} tone={m.ready ? 'ok' : 'warn'} />
                      </td>
                      <td className="font-mono-num py-2 pr-3">{b?.cold_start_ms != null ? `${b.cold_start_ms.toFixed(1)} ms` : '—'}</td>
                      <td className="font-mono-num py-2 pr-3 text-[#5DE4C7]">{b?.warm_end_to_end?.median_ms != null ? `${b.warm_end_to_end.median_ms.toFixed(2)} ms` : '—'}</td>
                      <td className="font-mono-num py-2">{b?.peak_allocated_mib != null ? `${b.peak_allocated_mib.toFixed(1)} MiB` : '—'}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </Panel>
    </div>
  );
}
