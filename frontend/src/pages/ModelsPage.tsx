import { Link } from 'react-router-dom';
import { useQuery } from '@tanstack/react-query';
import { ArrowRight } from 'lucide-react';
import { titanApi } from '@/lib/titanApi';
import { MODEL_LABELS, MODEL_PARAMETER_COUNTS } from '@/lib/utils';
import { ErrorBanner, PageHeader, Panel, Skeleton, StatusBadge } from '@/components/ui/Primitives';

export default function ModelsPage() {
  const modelsQ = useQuery({ queryKey: ['models'], queryFn: titanApi.listModels });
  const expsQ = useQuery({ queryKey: ['experiments'], queryFn: () => titanApi.listExperiments() });

  return (
    <div className="space-y-5">
      <PageHeader
        title="Model Registry & Experiment Explorer"
        description="Discovered CIFAR-100 architectures and checkpoints. Completed models are distinguished from pilot/interrupted runs."
      />

      {modelsQ.isError ? <ErrorBanner message="Failed to load model registry." /> : null}

      <div className="grid grid-cols-1 gap-4 md:grid-cols-2 xl:grid-cols-4">
        {modelsQ.isLoading
          ? Array.from({ length: 4 }).map((_, i) => <Skeleton key={i} className="h-36 w-full" />)
          : modelsQ.data?.models.map((m) => (
              <Panel key={m.model_name} className="flex flex-col justify-between p-4">
                <div>
                  <div className="flex items-start justify-between gap-2">
                    <h2 className="text-sm font-semibold">{MODEL_LABELS[m.model_name] ?? m.model_name}</h2>
                    <StatusBadge label={m.ready ? 'ready' : 'pilot only'} tone={m.ready ? 'ok' : 'warn'} />
                  </div>
                  <div className="font-mono-num mt-2 text-xs text-[#8EA0B8]">
                    {(MODEL_PARAMETER_COUNTS[m.model_name] ?? 0).toLocaleString()} params
                  </div>
                  <div className="mt-1 font-mono text-[11px] text-[#8EA0B8]">
                    {m.ready_experiments} ready / {m.discovered_experiments} discovered
                  </div>
                </div>
                <div className="mt-4 flex items-center gap-3 text-xs">
                  <Link
                    to={`/inference?model=${m.model_name}${m.latest_ready_experiment ? `&exp=${m.latest_ready_experiment}` : ''}`}
                    className="inline-flex items-center gap-1 text-[#5DE4C7] hover:underline"
                  >
                    Inference <ArrowRight className="h-3 w-3" />
                  </Link>
                  <Link
                    to={`/explainability?model=${m.model_name}${m.latest_ready_experiment ? `&exp=${m.latest_ready_experiment}` : ''}`}
                    className="inline-flex items-center gap-1 text-[#8496FF] hover:underline"
                  >
                    XAI Lab <ArrowRight className="h-3 w-3" />
                  </Link>
                </div>
              </Panel>
            ))}
      </div>

      <Panel className="p-4">
        <h2 className="mb-3 text-sm font-medium">Discovered Experiments</h2>
        {expsQ.isLoading ? (
          <Skeleton className="h-40 w-full" />
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-[#263344] text-[11px] uppercase text-[#8EA0B8]">
                <tr>
                  <th className="py-2 pr-3">Experiment ID</th>
                  <th className="py-2 pr-3">Architecture</th>
                  <th className="py-2 pr-3">Readiness</th>
                  <th className="py-2 pr-3">Status</th>
                  <th className="py-2 pr-3">Epochs</th>
                  <th className="py-2">Best Val Acc</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#263344]/60">
                {expsQ.data?.experiments.map((e) => {
                  const ready = Boolean(e.inference_ready ?? e.training_finished ?? e.finished);
                  const st = String(e.status ?? e.training_status ?? (ready ? 'completed' : 'interrupted'));
                  const acc = typeof e.best_accuracy === 'number' ? `${e.best_accuracy.toFixed(2)}%` : '—';
                  const completed = e.completed_epochs ?? e.epochs_completed;
                  const scheduled = e.scheduled_epochs;
                  const epochsLabel =
                    completed != null && scheduled != null
                      ? `${completed} / ${scheduled}`
                      : completed != null
                        ? String(completed)
                        : '—';
                  return (
                    <tr key={String(e.experiment_id)}>
                      <td className="py-2 pr-3 font-mono text-[11px] text-[#EDF2F8]">{String(e.experiment_id)}</td>
                      <td className="py-2 pr-3 font-mono">{String(e.model_name)}</td>
                      <td className="py-2 pr-3">
                        <StatusBadge label={ready ? 'completed' : 'pilot'} tone={ready ? 'ok' : 'warn'} />
                      </td>
                      <td className="py-2 pr-3">
                        <StatusBadge label={st} />
                      </td>
                      <td className="font-mono-num py-2 pr-3">{epochsLabel}</td>
                      <td className="font-mono-num py-2 text-[#5DE4C7]">{acc}</td>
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
