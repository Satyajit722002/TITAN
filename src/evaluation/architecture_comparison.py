"""Compare explicitly selected held-out evaluation records; never select checkpoints."""
import csv
import json
import math
from pathlib import Path

MODELS = ('convnext_tiny','convnext_small','swin_tiny','swin_small')

def compare_architectures(records):
    rows=[]; seen=set(); protocol=None
    for record in records:
        r=dict(record); name=r['model_name']; eid=r['experiment_id']
        if name not in MODELS or name in seen or not isinstance(eid,str) or not eid.startswith(name+'_'):
            raise ValueError('Select exactly one experiment per included architecture')
        seen.add(name)
        if r['split']!='test' or r['samples']!=10000 or r['checkpoint']!='best':
            raise ValueError('Requires complete held-out test and best validation checkpoint')
        p=r['protocol_id']
        if not isinstance(p,str) or not p or (protocol is not None and p!=protocol):
            raise ValueError('Incompatible evaluation protocols')
        protocol=p
        for key in ('completed_epochs','scheduled_epochs','best_epoch','parameters'):
            if type(r[key]) is not int or r[key]<=0: raise ValueError(key)
        if not r['best_epoch']<=r['completed_epochs']<=r['scheduled_epochs']: raise ValueError('Invalid epoch metadata')
        status=r['status']
        if status=='completed' and r['completed_epochs']!=r['scheduled_epochs']: raise ValueError('Inconsistent completed status')
        finished=status in ('completed','early_stopped')
        if not finished and r.get('allow_partial') is not True: raise ValueError('Partial evaluation requires opt-in')
        for key,limit in [('top1_accuracy',100),('top5_accuracy',100),('macro_f1',1),('weighted_f1',1),('coarse_accuracy',100),('ece',1),('mce',1),('brier_score',2),('nll',None),('images_per_second',None),('mean_batch_time_ms',None),('peak_allocated_mib',None)]:
            v=r.get(key)
            if v is None and key in ('images_per_second','mean_batch_time_ms','peak_allocated_mib'): continue
            if isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or v<0 or (limit is not None and v>limit): raise ValueError(key)
            if key in ('images_per_second','mean_batch_time_ms') and v==0: raise ValueError(key)
        if r['top5_accuracy']<r['top1_accuracy'] or r['coarse_accuracy']<r['top1_accuracy']: raise ValueError('Inconsistent accuracy')
        for key in ('high_confidence_errors','within_superclass_errors','cross_superclass_errors'):
            if type(r[key]) is not int or not 0<=r[key]<=10000: raise ValueError(key)
        errors=r['within_superclass_errors']+r['cross_superclass_errors']
        if not math.isclose(errors,10000*(1-r['top1_accuracy']/100),abs_tol=1e-5) or r['high_confidence_errors']>errors: raise ValueError('Inconsistent error counts')
        r['training_maturity']='finished' if finished else 'partial'
        r['accuracy_per_million_parameters']=r['top1_accuracy']/(r['parameters']/1e6)
        rows.append(r)
    if not rows: raise ValueError('No evaluations supplied')
    finished=[r for r in rows if r['training_maturity']=='finished']
    # Parameter/accuracy Pareto frontier is independent of hardware timing.
    frontier=[r['model_name'] for r in finished if not any(s['parameters']<=r['parameters'] and s['top1_accuracy']>=r['top1_accuracy'] and (s['parameters']<r['parameters'] or s['top1_accuracy']>r['top1_accuracy']) for s in finished)]
    return dict(protocol_id=protocol, rows=rows, finished_accuracy_order=[r['model_name'] for r in sorted(finished,key=lambda r:(-r['top1_accuracy'],r['model_name']))], parameter_accuracy_frontier=frontier, missing_models=[m for m in MODELS if m not in seen], production_approved=False)

def export_comparison(result, output_dir):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    out=Path(output_dir); out.mkdir(parents=True,exist_ok=True)
    names=['architecture_comparison.json','architecture_comparison.csv','accuracy_parameter_tradeoff.png']
    if any((out/n).exists() for n in names): raise FileExistsError('Use a fresh directory')
    with (out/names[0]).open('x',encoding='utf-8') as f: json.dump(result,f,indent=2,allow_nan=False)
    rows=result['rows']; keys=sorted(set().union(*(r.keys() for r in rows)))
    with (out/names[1]).open('x',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=keys); w.writeheader(); w.writerows(rows)
    fig=Figure(figsize=(8,5),tight_layout=True); FigureCanvasAgg(fig); ax=fig.subplots()
    for r in rows:
        x=r['parameters']/1e6; y=r['top1_accuracy']; ax.scatter(x,y,marker='o' if r['training_maturity']=='finished' else 'x'); ax.annotate(r['model_name']+' ('+r['training_maturity']+')',(x,y),xytext=(4,5),textcoords='offset points',fontsize=8)
    ax.set(xlabel='Parameters (millions)',ylabel='Test top-1 accuracy (%)',ylim=(0,105))
    with (out/names[2]).open('xb') as f: fig.savefig(f,format='png',dpi=150)
    return {n:str(out/n) for n in names}
