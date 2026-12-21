"""TITAN 10.9.3: compare one coherent final-selection run, never mix runs."""
import argparse
import csv
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

BASE = Path(__file__).resolve().parents[2] / 'outputs/profiling/centralized_reporting'
PARAMETERS = {'convnext_tiny': 27895012, 'convnext_small': 49529572,
              'swin_tiny': 27574318, 'swin_small': 48874942}
PROFILES = ('baseline', 'performance', 'memory_efficient', 'balanced')

def require(condition, message):
    if not condition:
        raise ValueError(message)

def analyze(rows):
    groups = {}
    for r in rows:
        if r['measurement_context'] == 'derived_recommendation' and r['source_complete']:
            groups.setdefault((r['source_path'], r['source_sha256']), []).append(r)
    require(bool(groups), 'No completed final-selection evidence in normalization output')
    rejected = []
    for (source, fingerprint), group in sorted(groups.items(), reverse=True):
        try:
            expected = {(m,p) for m in PARAMETERS for p in PROFILES}
            require(len(group)==len(expected) and {(r['model'],r['selection_profile']) for r in group}==expected, 'Incomplete or duplicate profiles')
            result = []
            for r in group:
                m,p,v = r['model'],r['selection_profile'],r['metrics']
                require(r['metric_screen_passed'] and v.get('eligible') is True, 'Metric screen or eligibility failed')
                for k in ('throughput_img_s','peak_allocated_mib','baseline_speedup','same_batch_speedup'):
                    require(type(v.get(k)) in (int,float) and math.isfinite(v[k]) and v[k]>0, 'Invalid '+k)
                t,mem = v['throughput_img_s'],v['peak_allocated_mib']
                batch = int(r['configuration']['batch_size'])
                require(batch>0, 'Invalid batch size')
                result.append(dict(model=m,profile=p,candidate_id=r['candidate_id'],batch_size=batch,parameter_count=PARAMETERS[m],throughput_img_s=t,peak_allocated_mib=mem,peak_reserved_mib=v.get('peak_reserved_mib'),throughput_per_gib=t*1024/mem,throughput_per_million_parameters=t*1e6/PARAMETERS[m],baseline_speedup=v['baseline_speedup'],same_batch_speedup=v['same_batch_speedup'],estimated_epoch_seconds=45000/t,within_model_pareto_optimal=r['original_row'].get('pareto_optimal'),source_path=source,source_sha256=fingerprint,configuration=r['configuration']))
            for r in result:
                b=next(x for x in result if x['model']==r['model'] and x['profile']=='baseline')
                require(math.isclose(r['baseline_speedup'],r['throughput_img_s']/b['throughput_img_s'],rel_tol=1e-8), 'Baseline speedup mismatch')
            balanced=sorted((r for r in result if r['profile']=='balanced'),key=lambda r:-r['throughput_img_s'])
            for i,r in enumerate(balanced,1):
                r['balanced_throughput_rank']=i
                r['cross_model_pareto_optimal']=not any(x['throughput_img_s']>=r['throughput_img_s'] and x['peak_allocated_mib']<=r['peak_allocated_mib'] and (x['throughput_img_s']>r['throughput_img_s'] or x['peak_allocated_mib']<r['peak_allocated_mib']) for x in balanced)
            return result, balanced, rejected
        except (ValueError,KeyError,TypeError,StopIteration) as exc:
            rejected.append({'source':source,'reason':str(exc)})
    raise ValueError('No coherent eligible selection run: '+json.dumps(rejected))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--normalization',type=Path)
    args=parser.parse_args()
    source=args.normalization
    if source is None:
        paths=sorted((BASE/'normalization').glob('*/normalized_metrics.json'),reverse=True)
        require(bool(paths),'No normalization outputs found'); source=paths[0]
    if source.is_dir(): source=source/'normalized_metrics.json'
    payload=source.read_bytes()
    rows,balanced,rejected=analyze(json.loads(payload))
    out=BASE/'architecture_analysis'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    out.mkdir(parents=True,exist_ok=False)
    for name,records in [('architecture_profiles',rows),('architecture_comparison',balanced)]:
        fields=sorted({k for r in records for k in r if k!='configuration'})
        with (out/(name+'.csv')).open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(records)
    summary=dict(status='completed',normalization_source=str(source),normalization_sha256=hashlib.sha256(payload).hexdigest(),architectures=len(balanced),profiles=len(rows),production_approved=False,rejected_sources=rejected,balanced_comparison=balanced,all_profiles=rows,notes=['One coherent final-selection source; derived evidence, not new measurements.','Parameter counts are fixed project reference values, not independently measured here.','Different batch sizes and configurations; not a controlled architecture-only comparison.','Pareto ranking excludes accuracy and convergence.','Epoch estimates exclude validation and checkpoint overhead.','Same-batch speedup inherited from final selector.'])
    (out/'architecture_analysis_summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False),encoding='utf-8')
    for r in balanced:
        print(f"{r['model']}: {r['throughput_img_s']:.2f} img/s | {r['throughput_per_gib']:.2f} img/s/GiB | same-batch {r['same_batch_speedup']:.2f}x")
    print('Architectures:',len(balanced),'| Profiles:',len(rows),'| Rejected sources:',len(rejected))
    print('Production approved: FALSE\nOutput:',out)

if __name__=='__main__': main()
