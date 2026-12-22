"""CPU-only multiclass calibration analysis; no model or dataset access."""
import json
from pathlib import Path
import numpy as np


def analyze_calibration(probabilities, labels, *, n_bins=15, high_confidence_threshold=0.9, expected_samples=None):
    p = np.asarray(probabilities, dtype=np.float64)
    y = np.asarray(labels)
    if p.ndim != 2 or p.shape[0] == 0 or p.shape[1] < 2:
        raise ValueError('Expected nonempty N x C probabilities')
    n, c = p.shape
    if y.shape != (n,) or y.dtype.kind not in 'iu' or np.any(y < 0) or np.any(y >= c):
        raise ValueError('Invalid labels')
    if not np.isfinite(p).all() or np.any(p < 0) or np.any(p > 1) or not np.allclose(p.sum(1), 1, atol=1e-6, rtol=0):
        raise ValueError('Invalid probability distribution')
    if type(n_bins) is not int or n_bins < 1 or not 0 <= high_confidence_threshold <= 1:
        raise ValueError('Invalid calibration settings')
    if expected_samples is not None and n != expected_samples:
        raise ValueError('Unexpected sample count')
    pred = p.argmax(1)
    conf = p.max(1)
    correct = pred == y
    ids = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    bins = []
    for i in range(n_bins):
        mask = ids == i
        count = int(mask.sum())
        acc = float(correct[mask].mean()) if count else None
        avg = float(conf[mask].mean()) if count else None
        bins.append(dict(lower=i/n_bins, upper=(i+1)/n_bins, count=count, accuracy=acc, confidence=avg, gap=abs(acc-avg) if count else None))
    high = conf >= high_confidence_threshold
    errors = int((high & ~correct).sum())
    true_p = p[np.arange(n), y]
    def mean(mask):
        return float(conf[mask].mean()) if mask.any() else None
    return dict(samples=n, classes=c, accuracy=float(correct.mean()), mean_confidence=float(conf.mean()), ece=sum(b['count']*b['gap']/n for b in bins if b['count']), mce=max(b['gap'] for b in bins if b['count']), brier_score=float(np.mean(np.sum(p*p, axis=1)-2*true_p+1)), nll=float(-np.log(np.maximum(true_p, 1e-15)).mean()), nll_probability_floor=1e-15, correct_mean_confidence=mean(correct), incorrect_mean_confidence=mean(~correct), high_confidence_threshold=high_confidence_threshold, high_confidence_count=int(high.sum()), high_confidence_errors=errors, high_confidence_error_rate=errors/int(high.sum()) if high.any() else None, high_confidence_error_fraction_all=errors/n, bins=bins)


def export_calibration(result, output_dir):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    import csv
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    names = ['calibration_summary.json','calibration_bins.csv','reliability_diagram.png','confidence_histogram.png']
    if any((out/name).exists() for name in names):
        raise FileExistsError('Calibration artifacts already exist')
    with (out/names[0]).open('x', encoding='utf-8') as f:
        json.dump(result, f, indent=2, allow_nan=False)
    bins = result['bins']
    with (out/names[1]).open('x', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(bins[0]))
        writer.writeheader(); writer.writerows(bins)
    for histogram, name in [(False,names[2]),(True,names[3])]:
        fig = Figure(figsize=(7,5), tight_layout=True); FigureCanvasAgg(fig)
        ax = fig.subplots()
        if histogram:
            ax.bar([b['lower'] for b in bins], [b['count'] for b in bins], width=1/len(bins), align='edge', edgecolor='white')
            ax.set_ylabel('Samples')
        else:
            ax.plot([0,1],[0,1],'--',label='Perfect calibration')
            valid = [b for b in bins if b['count']]
            ax.plot([b['confidence'] for b in valid],[b['accuracy'] for b in valid],'o-',label='Observed')
            ax.set_ylim(0,1); ax.set_ylabel('Accuracy'); ax.legend()
        ax.set_xlim(0,1); ax.set_xlabel('Confidence'); fig.savefig(out/name,dpi=150)
    return [out/name for name in names]
