"""CPU-only analysis of stored test predictions."""
import csv
import json
from pathlib import Path
import numpy as np


def analyze_failures(probabilities, labels, indices, fine_names, fine_to_coarse, *, high_confidence_threshold=0.9, low_confidence_threshold=0.5, expected_samples=None):
    p = np.asarray(probabilities, dtype=np.float64)
    y, ids, mapping = map(np.asarray, (labels, indices, fine_to_coarse))
    if p.ndim != 2 or not len(p) or p.shape[1] < 2:
        raise ValueError('Expected nonempty N x C probabilities')
    n, c = p.shape
    if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any() or not np.allclose(p.sum(1), 1, atol=1e-6, rtol=0):
        raise ValueError('Invalid probabilities')
    if y.shape != (n,) or y.dtype.kind not in 'iu' or (y < 0).any() or (y >= c).any():
        raise ValueError('Invalid labels')
    if ids.shape != (n,) or ids.dtype.kind not in 'iu' or (ids < 0).any() or len(np.unique(ids)) != n:
        raise ValueError('Invalid or duplicate sample indices')
    if expected_samples is not None and (n != expected_samples or not np.array_equal(np.sort(ids), np.arange(n))):
        raise ValueError('Incomplete test coverage')
    if len(fine_names) != c or any(not isinstance(s,str) or not s for s in fine_names) or len(set(fine_names)) != c:
        raise ValueError('Invalid class names')
    if mapping.shape != (c,) or mapping.dtype.kind not in 'iu' or (mapping < 0).any() or not np.array_equal(np.unique(mapping), np.arange(len(np.unique(mapping)))):
        raise ValueError('Invalid fine-to-coarse mapping')
    if not 0 <= low_confidence_threshold <= high_confidence_threshold <= 1:
        raise ValueError('Invalid confidence thresholds')
    order = np.argsort(-p, axis=1, kind='stable')
    pred = order[:,0]; conf = p[np.arange(n),pred]
    wrong = pred != y; top5 = ~(order[:,:5] == y[:,None]).any(1)
    high = conf >= high_confidence_threshold; low = conf < low_confidence_threshold
    within = wrong & (mapping[pred] == mapping[y]); cross = wrong & ~within
    rows = []
    for i in range(n):
        rows.append(dict(index=int(ids[i]), actual=int(y[i]), predicted=int(pred[i]), actual_name=fine_names[y[i]], predicted_name=fine_names[pred[i]], confidence=float(conf[i]), true_probability=float(p[i,y[i]]), margin=float(conf[i]-p[i,order[i,1]]), correct=bool(not wrong[i]), top5_failure=bool(top5[i]), high_confidence_error=bool(high[i] and wrong[i]), low_confidence=bool(low[i]), error_type='within_superclass' if within[i] else 'cross_superclass' if cross[i] else 'correct'))
    failures = sorted((r for r in rows if not r['correct']), key=lambda r:(-r['confidence'],r['index']))
    pairs = {}
    for r in failures:
        key = (r['actual'],r['predicted']); pairs[key] = pairs.get(key,0)+1
    return dict(samples=n, errors=int(wrong.sum()), accuracy=float((~wrong).mean()), top5_failures=int(top5.sum()), high_confidence_errors=int((high & wrong).sum()), low_confidence_samples=int(low.sum()), within_superclass_errors=int(within.sum()), cross_superclass_errors=int(cross.sum()), high_confidence_threshold=high_confidence_threshold, low_confidence_threshold=low_confidence_threshold, confusion_pairs=[dict(actual=a,predicted=b,count=k) for (a,b),k in sorted(pairs.items(),key=lambda x:(-x[1],x[0]))], predictions=sorted(rows,key=lambda r:r['index']), failures=failures, difficult_samples=sorted(rows,key=lambda r:(r['true_probability'],r['index'])))


def export_failures(result, output_dir):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    out = Path(output_dir); out.mkdir(parents=True,exist_ok=True)
    names = ['failure_summary.json','sample_predictions.csv','misclassified_samples.csv','difficult_samples.csv','failure_categories.png']
    if any((out/name).exists() for name in names):
        raise FileExistsError('Failure artifacts already exist')
    with (out/names[0]).open('x',encoding='utf-8') as f:
        json.dump({k:v for k,v in result.items() if k not in ('predictions','failures','difficult_samples')},f,indent=2,allow_nan=False)
    for name,key in zip(names[1:4],('predictions','failures','difficult_samples')):
        with (out/name).open('x',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(result['predictions'][0])); w.writeheader(); w.writerows(result[key])
    fig=Figure(figsize=(7,4),tight_layout=True); FigureCanvasAgg(fig)
    ax=fig.subplots(); ax.bar(['Within superclass','Cross superclass'],[result['within_superclass_errors'],result['cross_superclass_errors']]); ax.set_ylabel('Incorrect predictions')
    with (out/names[4]).open('xb') as f: fig.savefig(f,format='png',dpi=150)
    return {name:str(out/name) for name in names}
