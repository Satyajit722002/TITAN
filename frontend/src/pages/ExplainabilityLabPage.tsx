import { useState } from 'react';
import { useSearchParams } from 'react-router-dom';
import { Upload } from 'lucide-react';
import { titanApi } from '@/lib/titanApi';
import { TitanAPIError } from '@/lib/apiClient';
import { formatMs, XAI_METHOD_LABELS } from '@/lib/utils';
import type { ExplanationRecord, XAIMethod } from '@/lib/types';
import { useAuthStore } from '@/stores/appStore';
import { ArtifactImage } from '@/components/ArtifactImage';
import { Button, ErrorBanner, PageHeader, Panel, StatusBadge } from '@/components/ui/Primitives';

const DEFAULT_EXPS: Record<string, string> = {
  convnext_tiny: 'convnext_tiny_20261218T200724_6d91e57b',
  swin_tiny: 'swin_tiny_20261218T211614_a8df7492',
};

export default function ExplainabilityLabPage() {
  const [params] = useSearchParams();
  const user = useAuthStore((s) => s.user);
  const canPersist = user?.role === 'admin' || user?.role === 'operator';

  const [mode, setMode] = useState<'single' | 'compare'>('single');
  const [modelName, setModelName] = useState(params.get('model') ?? 'convnext_tiny');
  const [experimentId, setExperimentId] = useState(params.get('exp') ?? DEFAULT_EXPS.convnext_tiny);
  const [method, setMethod] = useState<XAIMethod>('gradcam');
  const [igSteps, setIgSteps] = useState(32);
  const [targetClass, setTargetClass] = useState('');
  const [computeQuality, setComputeQuality] = useState(true);
  const [persistDb, setPersistDb] = useState(false);
  const [file, setFile] = useState<File | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<{ message: string; requestId?: string | null } | null>(null);
  const [record, setRecord] = useState<ExplanationRecord | null>(null);
  const [compareResult, setCompareResult] = useState<Record<string, unknown> | null>(null);

  const runExplain = async () => {
    if (!file) return;
    setLoading(true);
    setError(null);
    try {
      const form = new FormData();
      form.append('image', file);
      form.append('method', method);
      form.append('device', 'cuda:0');
      if (targetClass.trim() !== '') form.append('target_class', targetClass.trim());

      if (mode === 'compare') {
        form.append('model_a', 'convnext_tiny');
        form.append('experiment_a', DEFAULT_EXPS.convnext_tiny);
        form.append('model_b', 'swin_tiny');
        form.append('experiment_b', DEFAULT_EXPS.swin_tiny);
        const cmp = await titanApi.compareExplanations(form);
        setCompareResult(cmp);
        setRecord(null);
      } else {
        form.append('model_name', modelName);
        form.append('experiment_id', experimentId);
        form.append('ig_steps', String(igSteps));
        form.append('compute_quality', String(computeQuality));
        form.append('export_artifacts', 'true');
        form.append('persist_to_db', String(canPersist && persistDb));
        const res = await titanApi.explain(form);
        setRecord(res);
        setCompareResult(null);
      }
    } catch (err) {
      if (err instanceof TitanAPIError) setError({ message: err.message, requestId: err.requestId });
      else setError({ message: 'Explanation request failed.' });
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-5">
      <PageHeader
        title="Explainability Lab"
        description="Server-side Grad-CAM, Grad-CAM++, Saliency, Integrated Gradients, Occlusion, and cross-model comparison."
        actions={
          <div className="flex rounded-md border border-[#263344] bg-[#0F1621] p-0.5 text-xs">
            <button
              type="button"
              onClick={() => setMode('single')}
              className={`rounded px-3 py-1 ${mode === 'single' ? 'bg-[#5DE4C7]/15 text-[#5DE4C7]' : 'text-[#8EA0B8]'}`}
            >
              Single
            </button>
            <button
              type="button"
              disabled={!canPersist}
              onClick={() => setMode('compare')}
              className={`rounded px-3 py-1 ${mode === 'compare' ? 'bg-[#5DE4C7]/15 text-[#5DE4C7]' : 'text-[#8EA0B8]'} disabled:opacity-40`}
            >
              Compare Tiny Models
            </button>
          </div>
        }
      />

      {error ? <ErrorBanner message={error.message} requestId={error.requestId} /> : null}

      <div className="grid grid-cols-1 gap-5 lg:grid-cols-3">
        <Panel className="space-y-4 p-4">
          <div>
            <label className="mb-1 block text-xs text-[#8EA0B8]" htmlFor="xai-model">Architecture</label>
            <select
              id="xai-model"
              value={modelName}
              onChange={(e) => {
                setModelName(e.target.value);
                if (DEFAULT_EXPS[e.target.value]) setExperimentId(DEFAULT_EXPS[e.target.value]);
              }}
              className="w-full rounded border border-[#263344] bg-[#0B1017] px-2.5 py-2 text-xs"
            >
              <option value="convnext_tiny">ConvNeXt Tiny</option>
              <option value="swin_tiny">Swin Transformer Tiny</option>
            </select>
          </div>

          <div>
            <label className="mb-1 block text-xs text-[#8EA0B8]" htmlFor="xai-method">Attribution Method</label>
            <select
              id="xai-method"
              value={method}
              onChange={(e) => setMethod(e.target.value as XAIMethod)}
              className="w-full rounded border border-[#263344] bg-[#0B1017] px-2.5 py-2 text-xs"
            >
              {Object.entries(XAI_METHOD_LABELS).map(([k, v]) => (
                <option key={k} value={k}>{v}</option>
              ))}
            </select>
          </div>

          {method === 'integrated_gradients' ? (
            <div>
              <label className="mb-1 block text-xs text-[#8EA0B8]" htmlFor="xai-ig">IG Integration Steps</label>
              <input
                id="xai-ig"
                type="number"
                min={1}
                max={256}
                value={igSteps}
                onChange={(e) => setIgSteps(Number(e.target.value))}
                className="w-full rounded border border-[#263344] bg-[#0B1017] px-2.5 py-2 text-xs"
              />
            </div>
          ) : null}

          <div>
            <label className="mb-1 block text-xs text-[#8EA0B8]" htmlFor="xai-target">Target Class Index (optional, 0–99)</label>
            <input
              id="xai-target"
              type="number"
              min={0}
              max={99}
              placeholder="Auto (predicted class)"
              value={targetClass}
              onChange={(e) => setTargetClass(e.target.value)}
              className="w-full rounded border border-[#263344] bg-[#0B1017] px-2.5 py-2 text-xs"
            />
          </div>

          <label className="flex items-center gap-2 text-xs text-[#8EA0B8]">
            <input type="checkbox" checked={computeQuality} onChange={(e) => setComputeQuality(e.target.checked)} />
            Compute Deletion/Insertion AUC
          </label>
          {canPersist ? (
            <label className="flex items-center gap-2 text-xs text-[#8EA0B8]">
              <input type="checkbox" checked={persistDb} onChange={(e) => setPersistDb(e.target.checked)} />
              Persist explanation metadata
            </label>
          ) : null}

          <label className="flex cursor-pointer flex-col items-center justify-center rounded-md border border-dashed border-[#263344] bg-[#0B1017] p-4 text-center hover:border-[#5DE4C7]/60">
            <Upload className="mb-1.5 h-5 w-5 text-[#8496FF]" />
            <span className="text-xs">{file ? file.name : 'Select input image'}</span>
            <input type="file" accept="image/png,image/jpeg,image/webp" className="hidden" onChange={(e) => setFile(e.target.files?.[0] ?? null)} />
          </label>

          <Button onClick={runExplain} disabled={loading || !file} className="w-full">
            {loading ? 'Computing attribution…' : 'Generate Explanation'}
          </Button>
        </Panel>

        <Panel className="space-y-4 p-4 lg:col-span-2">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h2 className="text-sm font-medium">Attribution Artifacts</h2>
            {compareResult ? (
              <StatusBadge label="cross-model compare" tone="info" />
            ) : record ? (
              <div className="flex items-center gap-2">
                <StatusBadge label={record.method} tone="info" />
                <StatusBadge label={formatMs(record.latency_ms)} tone="muted" />
              </div>
            ) : null}
          </div>

          {compareResult ? (
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
              {(['model_a', 'model_b'] as const).map((key) => {
                const m = compareResult[key] as Record<string, unknown> | undefined;
                if (!m) return null;
                const q = m.quality_metrics as { deletion_auc?: number; insertion_auc?: number } | null | undefined;
                return (
                  <div key={key} className="space-y-2 rounded border border-[#263344] bg-[#0B1017] p-3 text-xs">
                    <div className="flex items-center justify-between">
                      <span className="font-mono font-semibold text-[#5DE4C7]">{String(m.model_name)}</span>
                      <StatusBadge label={String(m.predicted_class_name ?? m.predicted_class_index)} tone="info" />
                    </div>
                    <div className="flex justify-between"><span className="text-[#8EA0B8]">Confidence</span><span className="font-mono-num">{(Number(m.confidence ?? 0) * 100).toFixed(2)}%</span></div>
                    <div className="flex justify-between"><span className="text-[#8EA0B8]">Latency</span><span className="font-mono-num">{formatMs(Number(m.latency_ms ?? 0))}</span></div>
                    <div className="flex justify-between"><span className="text-[#8EA0B8]">Deletion AUC</span><span className="font-mono-num">{q?.deletion_auc?.toFixed(4) ?? '—'}</span></div>
                    <div className="flex justify-between"><span className="text-[#8EA0B8]">Insertion AUC</span><span className="font-mono-num">{q?.insertion_auc?.toFixed(4) ?? '—'}</span></div>
                  </div>
                );
              })}
            </div>
          ) : record ? (
            <>
              <p className="text-[11px] text-[#8EA0B8]">
                Attribution intensity highlights relative feature sensitivity for target class{' '}
                <span className="font-mono text-[#EDF2F8]">{record.target_class_name} (#{record.target_class})</span>; it is not calibrated class probability.
              </p>
              <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
                <div>
                  <div className="mb-1 text-[11px] text-[#8EA0B8]">Original</div>
                  <ArtifactImage artifactId={record.artifacts.original_png} alt="Original input" className="h-44 w-full" />
                </div>
                <div>
                  <div className="mb-1 text-[11px] text-[#8EA0B8]">Heatmap</div>
                  <ArtifactImage artifactId={record.artifacts.heatmap_png} alt="Attribution heatmap" className="h-44 w-full" />
                </div>
                <div>
                  <div className="mb-1 text-[11px] text-[#8EA0B8]">Overlay</div>
                  <ArtifactImage artifactId={record.artifacts.overlay_png} alt="Heatmap overlay" className="h-44 w-full" />
                </div>
              </div>
              <div className="grid grid-cols-2 gap-3 text-xs sm:grid-cols-4">
                <div className="rounded border border-[#263344] p-2.5">
                  <div className="text-[#8EA0B8]">Target Layer</div>
                  <div className="mt-1 truncate font-mono text-[11px]">{record.target_layer ?? 'input'}</div>
                </div>
                <div className="rounded border border-[#263344] p-2.5">
                  <div className="text-[#8EA0B8]">Deletion AUC</div>
                  <div className="font-mono-num mt-1">{record.quality_metrics?.deletion_auc?.toFixed(4) ?? '—'}</div>
                </div>
                <div className="rounded border border-[#263344] p-2.5">
                  <div className="text-[#8EA0B8]">Insertion AUC</div>
                  <div className="font-mono-num mt-1">{record.quality_metrics?.insertion_auc?.toFixed(4) ?? '—'}</div>
                </div>
                <div className="rounded border border-[#263344] p-2.5">
                  <div className="text-[#8EA0B8]">IG Conv. Delta</div>
                  <div className="font-mono-num mt-1">{record.quality_metrics?.convergence_delta?.toFixed(5) ?? '—'}</div>
                </div>
              </div>
            </>
          ) : (
            <p className="py-16 text-center text-xs text-[#8EA0B8]">Select an image and attribution method to generate protected XAI artifacts.</p>
          )}
        </Panel>
      </div>
    </div>
  );
}
