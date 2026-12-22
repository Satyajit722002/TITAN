"""Fine and mapped coarse performance from a single confusion matrix."""
import csv
import json
from pathlib import Path
import numpy as np
from .confusion_analysis import analyze_confusion


def _metrics(a, names):
    rows = []
    for i, name in enumerate(names):
        tp, support, predicted = map(int, (a[i,i], a[i].sum(), a[:,i].sum()))
        rows.append(dict(class_id=i, name=name, support=support, predicted=predicted,
                         correct=tp, precision=tp/predicted if predicted else 0.,
                         recall=tp/support if support else 0.,
                         f1=2*tp/(support+predicted) if support+predicted else 0.))
    total = int(a.sum())
    return dict(per_class=rows, accuracy_percent=100*int(a.trace())/total,
                macro_f1=sum(r['f1'] for r in rows)/len(rows),
                weighted_f1=sum(r['f1']*r['support'] for r in rows)/total,
                recall_ranking=sorted((r for r in rows if r['support']), key=lambda r:(-r['recall'],r['class_id'])))


def analyze_class_performance(matrix, fine_names, coarse_names, fine_to_coarse, expected_samples=None):
    fine_names, coarse_names = list(fine_names), list(coarse_names)
    validated = analyze_confusion(matrix, fine_names, expected_samples, top_n=0)
    a = np.asarray(validated['raw'], dtype=np.int64)
    mapping = np.asarray(fine_to_coarse)
    k = len(coarse_names)
    if not k or mapping.shape != (len(fine_names),) or mapping.dtype.kind not in 'iu' or np.any(mapping<0) or np.any(mapping>=k):
        raise ValueError('Invalid fine-to-coarse mapping')
    if set(mapping.tolist()) != set(range(k)):
        raise ValueError('Every superclass must have a fine class')
    if len(fine_names)==100 and k==20 and not np.all(np.bincount(mapping.astype(int), minlength=k)==5):
        raise ValueError('CIFAR-100 requires five fine classes per superclass')
    coarse = np.zeros((k,k), dtype=np.int64)
    np.add.at(coarse, (mapping[:,None], mapping[None,:]), a)
    analyze_confusion(coarse, coarse_names, validated['samples'], top_n=0)
    total, fine_correct, coarse_correct = validated['samples'], int(a.trace()), int(coarse.trace())
    return dict(samples=total, fine=_metrics(a,fine_names), coarse=_metrics(coarse,coarse_names),
                fine_to_coarse=mapping.tolist(), coarse_confusion=coarse.tolist(), coarse_names=coarse_names,
                fine_correct=fine_correct, within_superclass_errors=coarse_correct-fine_correct,
                cross_superclass_errors=total-coarse_correct, metric_unit='fraction',
                coarse_prediction_method='map_fine_argmax', zero_division=0)


def export_class_performance(matrix, fine_names, coarse_names, fine_to_coarse, output_dir, expected_samples=None):
    result = analyze_class_performance(matrix,fine_names,coarse_names,fine_to_coarse,expected_samples)
    path = Path(output_dir)
    path.mkdir(parents=True,exist_ok=True)
    files = ['class_performance.json','fine_class_metrics.csv','coarse_class_metrics.csv','coarse_confusion.csv','coarse_performance.png']
    if any((path/f).exists() for f in files):
        raise FileExistsError('Use a fresh report directory')
    for key in ('fine','coarse'):
        rows = result[key]['per_class']
        with (path/f'{key}_class_metrics.csv').open('x',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    with (path/'coarse_confusion.csv').open('x',newline='',encoding='utf-8') as f:
        writer=csv.writer(f); writer.writerow(['actual / predicted',*result['coarse_names']]); writer.writerows([n,*r] for n,r in zip(result['coarse_names'],result['coarse_confusion']))
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    fig=Figure(figsize=(9,max(4,len(result['coarse_names'])*.32)),layout='constrained'); FigureCanvasAgg(fig)
    ax=fig.subplots(); rows=result['coarse']['recall_ranking']; ax.barh([r['name'] for r in rows],[r['recall'] for r in rows]); ax.invert_yaxis(); ax.set(xlim=(0,1),xlabel='Recall (fraction)',title='Mapped superclass recall')
    with (path/'coarse_performance.png').open('xb') as f: fig.savefig(f,format='png',dpi=150)
    with (path/'class_performance.json').open('x',encoding='utf-8') as f: json.dump(result,f,indent=2,allow_nan=False)
    return result
