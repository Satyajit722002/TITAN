import { useEffect, useMemo, useRef, useState } from 'react';
import { useSearchParams } from 'react-router-dom';
import { useQuery } from '@tanstack/react-query';
import { Upload, XCircle } from 'lucide-react';
import type { EChartsOption } from 'echarts';
import { titanApi } from '@/lib/titanApi';
import { TitanAPIError } from '@/lib/apiClient';
import { formatMs, formatPct } from '@/lib/utils';
import type { PredictionRecord } from '@/lib/types';
import { useAuthStore } from '@/stores/appStore';
import { EChartBox } from '@/components/charts/EChartBox';
import { Button, ErrorBanner, PageHeader, Panel, StatusBadge } from '@/components/ui/Primitives';

const DEFAULT_EXPS: Record<string, string> = {
  convnext_tiny: 'convnext_tiny_20261218T200724_6d91e57b',
  swin_tiny: 'swin_tiny_20261218T211614_a8df7492',
};

export default function InferenceStudioPage() {
  const [params] = useSearchParams();
  const user = useAuthStore((s) => s.user);
  const canPersist = user?.role === 'admin' || user?.role === 'operator';

  const [mode, setMode] = useState<'single' | 'batch'>('single');
  const [modelName, setModelName] = useState(params.get('model') ?? 'convnext_tiny');
  const [experimentId, setExperimentId] = useState(params.get('exp') ?? DEFAULT_EXPS.convnext_tiny);
  const [device, setDevice] = useState<'cuda:0' | 'cpu'>('cuda:0');
  const [topK, setTopK] = useState(5);
  const [persist, setPersist] = useState(false);

  const [files, setFiles] = useState<File[]>([]);
  const [previews, setPreviews] = useState<string[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<{ message: string; requestId?: string | null } | null>(null);
  const [singleResult, setSingleResult] = useState<{ persisted: boolean; result: PredictionRecord } | null>(null);
  const [batchResults, setBatchResults] = useState<PredictionRecord[] | null>(null);
  const [cancelledNote, setCancelledNote] = useState(false);
  const abortRef = useRef<AbortController | null>(null);

  const expsQ = useQuery({
    queryKey: ['experiments', modelName],
    queryFn: () => titanApi.listExperiments({ model_name: modelName }),
  });

  useEffect(() => {
    const urls = files.map((f) => URL.createObjectURL(f));
    setPreviews(urls);
    return () => {
      urls.forEach((u) => URL.revokeObjectURL(u));
    };
  }, [files]);

  const handleModelChange = (next: string) => {
    setModelName(next);
    if (DEFAULT_EXPS[next]) setExperimentId(DEFAULT_EXPS[next]);
  };

  const handleFiles = (list: FileList | null) => {
    if (!list) return;
    const arr = Array.from(list);
    setFiles(mode === 'single' ? arr.slice(0, 1) : arr.slice(0, 16));
    setError(null);
    setSingleResult(null);
    setBatchResults(null);
  };

  const runInference = async () => {
    if (!files.length) return;
    setLoading(true);
    setError(null);
    setCancelledNote(false);
    const controller = new AbortController();
    abortRef.current = controller;

    try {
      const form = new FormData();
      form.append('model_name', modelName);
      form.append('experiment_id', experimentId);
      form.append('device', device);
      form.append('top_k', String(topK));
      form.append('persist', String(canPersist && persist));

      if (mode === 'single') {
        form.append('image', files[0]);
        const resp = await titanApi.predict(form, controller.signal);
        setSingleResult({ persisted: resp.persisted, result: resp.result });
      } else {
        files.forEach((f) => form.append('images', f));
        form.append('batch_size', String(Math.min(8, files.length)));
        const resp = await titanApi.predictBatch(form, controller.signal);
        setBatchResults(resp.result.predictions);
      }
    } catch (err) {
      if (err instanceof TitanAPIError && err.errorCode === 'aborted') {
        setCancelledNote(true);
      } else if (err instanceof TitanAPIError) {
        setError({ message: err.message, requestId: err.requestId });
      } else {
        setError({ message: 'Inference request failed.' });
      }
    } finally {
      setLoading(false);
      abortRef.current = null;
    }
  };

  const chartOption = useMemo<EChartsOption | null>(() => {
    const items = singleResult?.result.top_k;
    if (!items?.length) return null;
    return {
      grid: { left: 110, right: 24, top: 16, bottom: 24 },
      xAxis: { type: 'value', max: 100, axisLabel: { color: '#8EA0B8', formatter: '{value}%' }, splitLine: { lineStyle: { color: '#263344' } } },
      yAxis: {
        type: 'category',
        data: items.map((i) => i.class_name).reverse(),
        axisLabel: { color: '#EDF2F8', fontSize: 11 },
      },
      tooltip: { trigger: 'axis', valueFormatter: (v) => `${Number(v).toFixed(2)}%` },
      series: [
        {
          type: 'bar',
          data: items.map((i) => Number((i.probability * 100).toFixed(2))).reverse(),
          itemStyle: { color: '#5DE4C7', borderRadius: [0, 3, 3, 0] },
        },
      ],
    };
  }, [singleResult]);

  return (
    <div className="space-y-5">
      <PageHeader
        title="Inference Studio"
        description="Single-image and batch CIFAR-100 inference backed by the atomic GPU coordinator and PostgreSQL history."
        actions={
          <div className="flex rounded-md border border-[#263344] bg-[#0F1621] p-0.5 text-xs">
            <button
              type="button"
              onClick={() => { setMode('single'); setFiles([]); }}
              className={`rounded px-3 py-1 ${mode === 'single' ? 'bg-[#5DE4C7]/15 text-[#5DE4C7]' : 'text-[#8EA0B8]'}`}
            >
              Single
            </button>
            <button
              type="button"
              disabled={!canPersist}
              onClick={() => { setMode('batch'); setFiles([]); }}
              className={`rounded px-3 py-1 ${mode === 'batch' ? 'bg-[#5DE4C7]/15 text-[#5DE4C7]' : 'text-[#8EA0B8]'} disabled:opacity-40`}
            >
              Batch
            </button>
          </div>
        }
      />

      {error ? <ErrorBanner message={error.message} requestId={error.requestId} /> : null}
      {cancelledNote ? (
        <div className="rounded-md border border-[#E2B96B]/40 bg-[#E2B96B]/10 px-3 py-2 text-xs text-[#E2B96B]">
          Client request cancelled. Note: an in-flight server-side GPU operation may continue safely until its lease releases.
        </div>
      ) : null}

      <div className="grid grid-cols-1 gap-5 lg:grid-cols-3">
        <Panel className="space-y-4 p-4">
          <div>
            <label className="mb-1 block text-xs text-[#8EA0B8]" htmlFor="inf-model">Architecture</label>
            <select
              id="inf-model"
              value={modelName}
              onChange={(e) => handleModelChange(e.target.value)}
              className="w-full rounded border border-[#263344] bg-[#0B1017] px-2.5 py-2 text-xs"
            >
              <option value="convnext_tiny">ConvNeXt Tiny</option>
              <option value="swin_tiny">Swin Transformer Tiny</option>
              <option value="convnext_small">ConvNeXt Small (pilot)</option>
              <option value="swin_small">Swin Transformer Small (pilot)</option>
            </select>
          </div>

          <div>
            <label className="mb-1 block text-xs text-[#8EA0B8]" htmlFor="inf-exp">Experiment ID</label>
            <select
              id="inf-exp"
              value={experimentId}
              onChange={(e) => setExperimentId(e.target.value)}
              className="w-full rounded border border-[#263344] bg-[#0B1017] px-2.5 py-2 font-mono text-[11px]"
            >
              {(expsQ.data?.experiments ?? []).map((e) => (
                <option key={String(e.experiment_id)} value={String(e.experiment_id)}>
                  {String(e.experiment_id)} {e.inference_ready ? '(ready)' : '(pilot)'}
                </option>
              ))}
            </select>
          </div>

          <div className="grid grid-cols-2 gap-3">
            <div>
              <label className="mb-1 block text-xs text-[#8EA0B8]" htmlFor="inf-device">Device</label>
              <select
                id="inf-device"
                value={device}
                onChange={(e) => setDevice(e.target.value as 'cuda:0' | 'cpu')}
                className="w-full rounded border border-[#263344] bg-[#0B1017] px-2.5 py-2 text-xs"
              >
                <option value="cuda:0">cuda:0 (GPU)</option>
                <option value="cpu">cpu</option>
              </select>
            </div>
            <div>
              <label className="mb-1 block text-xs text-[#8EA0B8]" htmlFor="inf-topk">Top-K</label>
              <input
                id="inf-topk"
                type="number"
                min={1}
                max={20}
                value={topK}
                onChange={(e) => setTopK(Number(e.target.value))}
                className="w-full rounded border border-[#263344] bg-[#0B1017] px-2.5 py-2 text-xs"
              />
            </div>
          </div>

          {canPersist ? (
            <label className="flex items-center gap-2 text-xs text-[#8EA0B8]">
              <input type="checkbox" checked={persist} onChange={(e) => setPersist(e.target.checked)} />
              Persist prediction(s) to PostgreSQL
            </label>
          ) : null}

          <label className="flex cursor-pointer flex-col items-center justify-center rounded-md border border-dashed border-[#263344] bg-[#0B1017] p-5 text-center hover:border-[#5DE4C7]/60">
            <Upload className="mb-2 h-5 w-5 text-[#5DE4C7]" />
            <span className="text-xs font-medium">
              {mode === 'single' ? 'Select PNG / JPEG / WebP image' : 'Select up to 16 images'}
            </span>
            <span className="mt-1 text-[11px] text-[#8EA0B8]">Validated server-side · max 10 MiB/file</span>
            <input
              type="file"
              accept="image/png,image/jpeg,image/webp"
              multiple={mode === 'batch'}
              className="hidden"
              onChange={(e) => handleFiles(e.target.files)}
            />
          </label>

          {previews.length > 0 ? (
            <div className="flex flex-wrap gap-2">
              {previews.map((src, i) => (
                <img key={src} src={src} alt={`Upload preview ${i + 1}`} className="h-14 w-14 rounded border border-[#263344] object-cover" />
              ))}
            </div>
          ) : null}

          <div className="flex gap-2">
            <Button onClick={runInference} disabled={loading || !files.length} className="flex-1">
              {loading ? 'Running…' : `Run ${mode === 'single' ? 'Inference' : `Batch (${files.length})`}`}
            </Button>
            {loading ? (
              <Button variant="danger" onClick={() => abortRef.current?.abort()}>
                <XCircle className="h-3.5 w-3.5" />
                Cancel
              </Button>
            ) : null}
          </div>
        </Panel>

        <Panel className="p-4 lg:col-span-2">
          <h2 className="mb-3 text-sm font-medium">Prediction Output</h2>
          {singleResult ? (
            <div className="space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-2 rounded border border-[#263344] bg-[#0B1017] p-3">
                <div>
                  <div className="text-xs text-[#8EA0B8]">Predicted Class</div>
                  <div className="text-lg font-semibold text-[#5DE4C7]">
                    {singleResult.result.predicted_class_name ?? `Class #${singleResult.result.predicted_class_index}`}
                  </div>
                </div>
                <div className="text-right">
                  <div className="font-mono-num text-xl font-semibold">{formatPct(singleResult.result.confidence)}</div>
                  <div className="mt-1 flex items-center justify-end gap-2">
                    <StatusBadge label={singleResult.persisted ? 'persisted' : 'ephemeral'} tone={singleResult.persisted ? 'ok' : 'muted'} />
                    {singleResult.result.confidence_category ? <StatusBadge label={singleResult.result.confidence_category} /> : null}
                  </div>
                </div>
              </div>

              <div className="grid grid-cols-2 gap-3 sm:grid-cols-4 text-xs">
                <div className="rounded border border-[#263344] p-2.5">
                  <div className="text-[#8EA0B8]">Latency</div>
                  <div className="font-mono-num mt-1">{formatMs(singleResult.result.forward_latency_ms)}</div>
                </div>
                <div className="rounded border border-[#263344] p-2.5">
                  <div className="text-[#8EA0B8]">Margin</div>
                  <div className="font-mono-num mt-1">{singleResult.result.prediction_margin?.toFixed(4) ?? '—'}</div>
                </div>
                <div className="rounded border border-[#263344] p-2.5">
                  <div className="text-[#8EA0B8]">Entropy</div>
                  <div className="font-mono-num mt-1">{singleResult.result.entropy?.toFixed(4) ?? '—'}</div>
                </div>
                <div className="rounded border border-[#263344] p-2.5">
                  <div className="text-[#8EA0B8]">Superclass</div>
                  <div className="mt-1 truncate">{singleResult.result.superclass ?? '—'}</div>
                </div>
              </div>

              {chartOption ? <EChartBox option={chartOption} ariaLabel="Top-K class probabilities" /> : null}
            </div>
          ) : batchResults ? (
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-[#263344] text-[11px] uppercase text-[#8EA0B8]">
                  <tr>
                    <th className="py-2 pr-3">#</th>
                    <th className="py-2 pr-3">Class</th>
                    <th className="py-2 pr-3">Confidence</th>
                    <th className="py-2">Model</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#263344]/60">
                  {batchResults.map((r, i) => (
                    <tr key={r.prediction_id ?? i}>
                      <td className="font-mono-num py-2 pr-3 text-[#8EA0B8]">{i + 1}</td>
                      <td className="py-2 pr-3">{r.predicted_class_name ?? `#${r.predicted_class_index}`}</td>
                      <td className="font-mono-num py-2 pr-3 text-[#5DE4C7]">{formatPct(r.confidence)}</td>
                      <td className="py-2 font-mono">{r.model_name}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <p className="py-16 text-center text-xs text-[#8EA0B8]">Upload an image and run inference to inspect calibrated outputs.</p>
          )}
        </Panel>
      </div>
    </div>
  );
}
