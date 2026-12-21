"""TITAN 10.9.2: normalize summary metrics without mixing measurement contexts."""
import argparse
import csv
import json
import math
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'outputs/profiling/centralized_reporting'
SECTIONS = ('metrics','implementation_metrics','pipeline_metrics','configuration_metrics','optimizer_metrics','precision_metrics','layout_metrics','batch_size_metrics','checkpoint_metrics','activation_checkpoint_metrics','benchmark_metrics','aggregate_metrics','aggregated_metrics','results')
ALIASES = {
    'throughput_img_s': ('training_images_per_second','median_training_images_per_second','median_images_per_second','images_per_second','throughput_images_per_second'),
    'peak_allocated_mib': ('training_peak_allocated_mib','peak_allocated_mib','peak_training_allocated_mib','maximum_peak_allocated_mib','max_peak_allocated_mib'),
    'peak_reserved_mib': ('training_peak_reserved_mib','peak_reserved_mib','maximum_peak_reserved_mib','max_peak_reserved_mib'),
    'training_speedup': ('training_speedup',),
    'baseline_speedup': ('baseline_speedup',),
    'same_batch_speedup': ('same_batch_speedup',),
    'reported_speedup': ('speedup',),
    'training_wall_ms': ('training_wall_ms','median_training_wall_ms'),
    'max_temperature_c': ('maximum_sampled_temperature_c','maximum_temperature_c','max_temperature_c'),
    'min_free_vram_mib': ('minimum_sampled_free_vram_mib','minimum_free_vram_mib','min_free_vram_mib'),
    'successful_repeats': ('successful_repeats',),
    'eligible': ('eligible','eligible_for_selection'),
}
CONTEXT = {'optimizer_benchmark':'synthetic_training_optimizer', 'precision_benchmark':'synthetic_training_precision', 'memory_layout_benchmark':'synthetic_training_layout', 'batch_size_benchmark':'synthetic_training_batch', 'activation_checkpoint_benchmark':'synthetic_training_checkpoint', 'end_to_end_benchmark':'real_data_pipeline', 'dataloader_analysis':'loader_diagnostic', 'training_stage_analysis':'isolated_training_stages'}

def metric_rows(value):
    if isinstance(value,list):
        for i,row in enumerate(value):
            if isinstance(row,dict): yield str(i),row
    elif isinstance(value,dict):
        if any(k in value for keys in ALIASES.values() for k in keys): yield '0',value
        else:
            for key,row in value.items():
                if isinstance(row,dict): yield str(key),row

def normalize(reports):
    rows, audit = [], []
    for report in reports:
        path, data = report['path'],report['data']
        category = path.split('/')[0]
        status = data.get('status','unspecified')
        context = CONTEXT.get(category,'unclassified')
        if path.endswith('/combined_validation_summary.json'): context='combined_controlled_training'
        if path.endswith('/final_optimization_summary.json'): context='derived_recommendation'
        sections = [(s,k,r) for s in SECTIONS for k,r in metric_rows(data.get(s))]
        if context=='derived_recommendation':
            sections = [('recommendations',f'{m}/{p}',dict(r,model_name=m,selection_profile=p)) for m,profiles in data.get('recommendations',{}).items() for p,r in profiles.items() if isinstance(r,dict)]
        count=0
        for section,key,raw in sections:
            values, provenance, issues = {},{},[]
            for name,aliases in ALIASES.items():
                found = [(a,raw[a]) for a in aliases if a in raw and raw[a] is not None]
                if not found: continue
                valid = [(a,v) for a,v in found if (type(v) is bool if name=='eligible' else type(v) in (int,float) and math.isfinite(v) and (v>=0 if name in ('max_temperature_c','min_free_vram_mib','successful_repeats') else v>0))]
                if len(valid)!=len(found) or any(v!=valid[0][1] for a,v in valid):
                    issues.append(f'{name}: invalid or conflicting aliases'); continue
                values[name]=valid[0][1]; provenance[name]=[a for a,v in valid]
            if not values and not issues: continue
            config=data.get('configuration',{})
            if not isinstance(config,dict): config={}
            local=raw.get('configuration',{})
            if isinstance(local,dict): config={**config,**local}
            for field in ('batch_size','optimizer','precision','memory_layout','workers','pin_memory','activation_checkpointing'):
                if field in raw: config={**config,field:raw[field]}
            rows.append(dict(source_path=path,source_sha256=report['sha256'],source_status=status,category=category,measurement_context=context,section=section,row_key=key,model=raw.get('model_name',raw.get('model',data.get('model_name',data.get('model','')))),candidate_id=raw.get('candidate_id',''),comparison=raw.get('comparison',''),selection_profile=raw.get('selection_profile',''),configuration=config,source_complete=status=='completed',metric_screen_passed=not issues,metrics=values,metric_provenance=provenance,issues=issues,original_row=raw))
            count+=1
        audit.append(dict(source_path=path,source_status=status,measurement_context=context,normalized_rows=count,disposition='normalized' if count else 'retained_unmapped'))
    return rows,audit

def write_csv(path, rows, fields):
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--collection',type=Path);args=p.parse_args()
    source=args.collection
    if source is None:
        candidates=sorted(BASE.glob('*/collected_summaries.json'),reverse=True)
        if not candidates: raise SystemExit('No collector reports found')
        source=candidates[0]
    if source.is_dir(): source=source/'collected_summaries.json'
    reports=json.loads(source.read_text(encoding='utf-8-sig'))
    rows,audit=normalize(reports)
    out=BASE/'normalization'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ');out.mkdir(parents=True,exist_ok=False)
    (out/'normalized_metrics.json').write_text(json.dumps(rows,indent=2,allow_nan=False),encoding='utf-8')
    fields=['source_path','source_sha256','source_status','category','measurement_context','section','row_key','model','candidate_id','comparison','selection_profile','source_complete','metric_screen_passed']
    write_csv(out/'normalized_metrics.csv',[{**r,**r['metrics']} for r in rows],fields+list(ALIASES))
    write_csv(out/'normalization_audit.csv',audit,['source_path','source_status','measurement_context','normalized_rows','disposition'])
    summary=dict(status='completed' if rows else 'partial',source=str(source),source_reports=len(reports),normalized_rows=len(rows),reports_mapped=sum(a['normalized_rows']>0 for a in audit),reports_unmapped=sum(a['normalized_rows']==0 for a in audit),rows_with_issues=sum(bool(r['issues']) for r in rows),rows_from_noncompleted_sources=sum(not r['source_complete'] for r in rows),notes=['Historical runs retained; no latest-run selection.','Unmapped reports require later schema adapters.','Source completion and metric screening do not establish eligibility.','Derived recommendations are not independent measurements.','No GPU execution or source modification.'])
    (out/'normalization_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8');print(json.dumps(summary,indent=2));print('Output:',out)
    return 0 if rows else 1

if __name__=='__main__': raise SystemExit(main())
