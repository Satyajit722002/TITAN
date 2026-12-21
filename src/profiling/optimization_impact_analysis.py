"""TITAN 10.9.5: decompose combined gains and audit individual evidence."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from datetime import datetime, timezone

BASE = Path(__file__).resolve().parents[2] / 'outputs/profiling/centralized_reporting'
MODELS = {'convnext_tiny','convnext_small','swin_tiny','swin_small'}
CONTEXTS = {'synthetic_training_optimizer','synthetic_training_precision','synthetic_training_layout','synthetic_training_batch','synthetic_training_checkpoint','real_data_pipeline','loader_diagnostic'}

def positive(v):
    return type(v) in (int,float) and math.isfinite(v) and v > 0

def analyze(arch, normalized):
    rows = arch['balanced_comparison']
    if arch['status'] != 'completed' or len(rows)!=4 or {r['model'] for r in rows} != MODELS:
        raise ValueError('Incomplete architecture evidence')
    impact=[]
    for r in rows:
        t, total, same = (r[k] for k in ('throughput_img_s','baseline_speedup','same_batch_speedup'))
        if not all(map(positive,(t,total,same))): raise ValueError('Invalid speedup evidence')
        impact.append(dict(model=r['model'],candidate_id=r['candidate_id'],batch_size=r['batch_size'],throughput_img_s=t,reference_throughput_img_s=t/total,same_batch_reference_img_s=t/same,baseline_speedup=total,same_batch_speedup=same,batch_scaling_factor=total/same,overall_gain_pct=(total-1)*100,same_batch_gain_pct=(same-1)*100,source_path=r['source_path'],source_sha256=r['source_sha256']))
    evidence=[]
    for r in normalized:
        if r['measurement_context'] not in CONTEXTS: continue
        m=r['metrics']; raw=r['original_row']
        disposition='screened' if r['source_complete'] and r['metric_screen_passed'] and m.get('eligible') is True else 'historical_or_unverified'
        evidence.append(dict(model=r['model'],context=r['measurement_context'],source_path=r['source_path'],source_sha256=r['source_sha256'],section=r['section'],row_key=r['row_key'],disposition=disposition,configuration=r['configuration'],metrics=m,original_row=raw))
    return impact,evidence

def write_csv(path,rows):
    fields=sorted({k for r in rows for k in r})
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows([{k:json.dumps(v,allow_nan=False) if isinstance(v,(dict,list)) else v for k,v in r.items()} for r in rows])

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--architecture',type=Path);a=p.parse_args()
    paths=sorted((BASE/'architecture_analysis').glob('*/architecture_analysis_summary.json'),reverse=True)
    source=a.architecture or (paths[0] if paths else None)
    if source is None: raise SystemExit('No architecture analysis found')
    payload=source.read_bytes();arch=json.loads(payload)
    norm=Path(arch['normalization_source']); raw=norm.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=arch['normalization_sha256']: raise ValueError('Normalization fingerprint mismatch')
    impact,evidence=analyze(arch,json.loads(raw))
    coverage={c:sum(r['context']==c for r in evidence) for c in sorted(CONTEXTS)}
    out=BASE/'optimization_impact'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ');out.mkdir(parents=True,exist_ok=False)
    write_csv(out/'combined_optimization_impact.csv',impact);write_csv(out/'individual_optimization_evidence.csv',evidence)
    summary=dict(status='completed' if all(coverage.values()) else 'partial',production_approved=False,architecture_source=str(source),architecture_sha256=hashlib.sha256(payload).hexdigest(),normalization_source=str(norm),normalization_sha256=arch['normalization_sha256'],combined_impact=impact,individual_evidence=evidence,context_coverage=coverage,notes=['Batch scaling factor is derived as total speedup / same-batch speedup; not an independent causal estimate.','Individual reports retain original contexts and historical runs; no cross-context ranking or additive attribution.','Screened evidence requires explicit eligibility, completed source and metric screening. Coverage counts include unverified evidence.','No new GPU experiments or production approval.'])
    (out/'optimization_impact_summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False),encoding='utf-8')
    for r in impact: print(f"{r['model']}: total {r['baseline_speedup']:.2f}x | batch scaling {r['batch_scaling_factor']:.2f}x | same-batch {r['same_batch_speedup']:.2f}x")
    print('Status:',summary['status'],'| Individual evidence rows:',len(evidence));print('Coverage:',json.dumps(coverage));print('Production approved: FALSE\nOutput:',out)

if __name__=='__main__': main()
