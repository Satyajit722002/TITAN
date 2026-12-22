"""Independent, CPU-only analysis of actual-row/predicted-column counts."""
import csv
import json
from pathlib import Path
import numpy as np


def analyze_confusion(matrix, class_names, expected_samples=None, top_n=20):
    a = np.asarray(matrix)
    names = list(class_names)
    if a.ndim != 2 or a.shape != (len(names), len(names)) or not names:
        raise ValueError('Matrix and class names must have matching square dimensions')
    if any(not isinstance(n, str) or not n.strip() for n in names) or len(set(names)) != len(names):
        raise ValueError('Class names must be unique nonempty strings')
    if a.dtype.kind not in 'iu' or np.any(a < 0):
        raise ValueError('Matrix must contain nonnegative integer counts')
    total = sum(map(int, a.flat))
    if not 0 < total <= np.iinfo(np.int64).max:
        raise ValueError('Invalid total sample count')
    if expected_samples is not None and total != expected_samples:
        raise ValueError('Unexpected sample count')
    if type(top_n) is not int or top_n < 0:
        raise ValueError('Invalid top_n')
    a = a.astype(np.int64)
    rows, cols = a.sum(1), a.sum(0)
    row = np.divide(a, rows[:, None], out=np.zeros(a.shape), where=rows[:, None]!=0)
    col = np.divide(a, cols[None, :], out=np.zeros(a.shape), where=cols[None, :]!=0)
    classes = [dict(class_id=i, name=n, support=int(rows[i]), predicted=int(cols[i]), correct=int(a[i,i]), accuracy=float(row[i,i]) if rows[i] else None) for i,n in enumerate(names)]
    pairs = [dict(actual_id=i, predicted_id=j, actual=names[i], predicted=names[j], count=int(a[i,j]), actual_fraction=float(row[i,j])) for i in range(len(names)) for j in range(len(names)) if i!=j and a[i,j]>0]
    pairs.sort(key=lambda p:(-p['count'],p['actual_id'],p['predicted_id']))
    ranking = sorted((c for c in classes if c['support']), key=lambda c:(-c['accuracy'],c['class_id']))
    return dict(class_names=names, samples=total, correct=int(a.trace()), accuracy_percent=100*int(a.trace())/total, raw=a.tolist(), row_normalized=row.tolist(), column_normalized=col.tolist(), global_normalized=(a/total).tolist(), per_class=classes, accuracy_ranking=ranking, top_confusions=pairs[:top_n], normalized_unit='fraction', orientation='actual_rows_predicted_columns')


def export_confusion(matrix, class_names, output_dir, expected_samples=None, top_n=20):
    result = analyze_confusion(matrix, class_names, expected_samples, top_n)
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    # Never overwrite an existing evaluation report.
    keys = ('raw','row_normalized','column_normalized','global_normalized')
    files = ['confusion_summary.json','confusion_heatmap.png'] + [f'confusion_{k}.csv' for k in keys]
    if any((path/f).exists() for f in files):
        raise FileExistsError('Use a fresh report directory')
    names = result['class_names']
    for key in keys:
        with (path/f'confusion_{key}.csv').open('x', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['actual / predicted', *names])
            writer.writerows([name,*values] for name,values in zip(names,result[key]))
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    size = max(7, min(24, len(names)*0.19))
    fig = Figure(figsize=(size,size), layout='constrained')
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    im = ax.imshow(result['row_normalized'], vmin=0, vmax=1, cmap='Blues', interpolation='nearest')
    ax.set_xticks(range(len(names)), names, rotation=90, fontsize=6)
    ax.set_yticks(range(len(names)), names, fontsize=6)
    ax.set(xlabel='Predicted class', ylabel='Actual class', title='Row-normalized confusion matrix')
    fig.colorbar(im, ax=ax, shrink=.7, label='Fraction of actual class')
    fig.savefig(path/'confusion_heatmap.png', dpi=150)
    with (path/'confusion_summary.json').open('x', encoding='utf-8') as f:
        json.dump(result,f,indent=2,allow_nan=False)
    return result
