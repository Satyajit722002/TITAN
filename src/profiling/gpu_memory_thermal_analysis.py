"""TITAN 10.9.4: audit indexed GPU safety samples and selected memory metrics."""
import argparse
import csv
import hashlib
import io
import json
import math
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / 'outputs/profiling'
MODELS = {'convnext_tiny','convnext_small','swin_tiny','swin_small'}

def latest(root, pattern):
    paths = sorted(root.glob(pattern), reverse=True)
    if not paths: raise FileNotFoundError(f'{root}: {pattern}')
    return paths[0]

def number(row, keys):
    values = []
    for key in keys:
        value = row.get(key)
        if value is None or value == '': continue
        if isinstance(value, bool): raise ValueError(key)
        value = float(value)
        if not math.isfinite(value) or value < 0: raise ValueError(key)
        values.append(value)
    if values and any(not math.isclose(v, values[0], rel_tol=1e-8) for v in values):
        raise ValueError('Conflicting aliases: '+str(keys))
    return values[0] if values else None

def audit_samples(rows):
    temps, free = [], []
    violations = missing = invalid = 0
    for row in rows:
        try:
            t = number(row, ('temperature_c','gpu_temperature_c','temperature_gpu_c','temperature'))
            f = number(row, ('free_vram_mib','free_memory_mib','free_mib','memory_free_mib','gpu_free_memory_mib'))
            if t is not None and t > 150: raise ValueError('Temperature out of range')
        except (ValueError, TypeError):
            invalid += 1; continue
        if t is not None: temps.append(t)
        if f is not None: free.append(f)
        if t is None or f is None: missing += 1
        if (t is not None and t >= 80) or (f is not None and f < 512): violations += 1
    return dict(samples=len(rows),temperature_samples=len(temps),free_vram_samples=len(free),maximum_temperature_c=max(temps,default=None),minimum_free_vram_mib=min(free,default=None),policy_violations=violations,missing_samples=missing,invalid_samples=invalid,status='violation' if violations else 'incomplete' if missing or invalid or not rows else 'sampled_pass')

def write_csv(path, rows):
    fields = sorted({k for r in rows for k in r})
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--inventory',type=Path)
    p.add_argument('--architecture',type=Path)
    a=p.parse_args(); root=a.root.resolve(); base=root/'centralized_reporting'
    inventory=a.inventory or latest(base,'*/report_inventory.csv')
    architecture=a.architecture or latest(base/'architecture_analysis','*/architecture_analysis_summary.json')
    arch=json.loads(architecture.read_text(encoding='utf-8-sig'))
    if arch['status']!='completed' or len(arch['balanced_comparison'])!=4 or {r['model'] for r in arch['balanced_comparison']}!=MODELS: raise ValueError('Incomplete architecture evidence')
    records=list(csv.DictReader(io.StringIO(inventory.read_text(encoding='utf-8-sig'))))
    indexed={r['path']:r for r in records}
    def verified(path):
        path=path.resolve(); rel=path.relative_to(root).as_posix(); raw=path.read_bytes()
        if rel not in indexed or hashlib.sha256(raw).hexdigest()!=indexed[rel]['sha256']: raise ValueError('Unindexed or changed source: '+rel)
        return raw
    selections={r['source_path'] for r in arch['balanced_comparison']}
    if len(selections)!=1: raise ValueError('Mixed selection sources')
    selection=root/next(iter(selections)); raw=verified(selection)
    if any(r['source_sha256']!=hashlib.sha256(raw).hexdigest() for r in arch['balanced_comparison']): raise ValueError('Selection fingerprint mismatch')
    selected=json.loads(raw); combined=Path(selected['source'])
    if not combined.is_absolute(): combined=Path(__file__).resolve().parents[2]/combined
    combined=combined.resolve(); combined_data=json.loads(verified(combined))
    if combined_data['status']!='completed': raise ValueError('Combined report incomplete')
    memory=[]
    for r in arch['balanced_comparison']:
        v=selected['recommendations'][r['model']]['balanced']
        if v['candidate_id']!=r['candidate_id'] or v['batch_size']!=r['batch_size']: raise ValueError('Candidate mismatch')
        alloc=number(v,('peak_allocated_mib',)); reserved=number(v,('peak_reserved_mib',)); free=number(v,('minimum_sampled_free_vram_mib',))
        if alloc is None or reserved is None or free is None or not 0<alloc<=reserved or not math.isclose(alloc,r['peak_allocated_mib'],rel_tol=1e-8): raise ValueError('Invalid memory metrics')
        memory.append(dict(model=r['model'],candidate_id=r['candidate_id'],batch_size=r['batch_size'],peak_allocated_mib=alloc,peak_reserved_mib=reserved,peak_difference_mib=reserved-alloc,minimum_sampled_free_vram_mib=free,free_margin_above_policy_mib=free-512,memory_policy_pass=free>=512))
    audits=[]; errors=[]
    for rec in records:
        path=root/rec['path']
        if 'telemetry' not in path.stem.lower() or path.suffix.lower() not in ('.csv','.jsonl'): continue
        try:
            raw=verified(path).decode('utf-8-sig')
            rows=list(csv.DictReader(io.StringIO(raw))) if path.suffix.lower()=='.csv' else [json.loads(line) for line in raw.splitlines() if line.strip()]
            if not all(isinstance(r,dict) for r in rows): raise ValueError('Expected sample objects')
            audits.append(dict(source=rec['path'],sha256=rec['sha256'],selected_combined_run=path.parent.resolve()==combined.parent,**audit_samples(rows)))
        except (ValueError,OSError,TypeError) as e: errors.append(dict(source=rec['path'],error=str(e)))
    relevant=[r for r in audits if r['selected_combined_run']]
    thermal_status='violation' if any(r['policy_violations'] for r in relevant) else 'sampled_pass' if relevant and all(r['status']=='sampled_pass' for r in relevant) else 'unverified'
    summary=dict(status='completed' if thermal_status=='sampled_pass' and not errors and all(r['memory_policy_pass'] for r in memory) else 'partial',production_approved=False,architecture_source=str(architecture),inventory_source=str(inventory),combined_source=str(combined),selected_memory=memory,selected_run_safety_status=thermal_status,telemetry_files=len(audits),telemetry_samples=sum(r['samples'] for r in audits),historical_policy_violations=sum(r['policy_violations'] for r in audits),telemetry_errors=errors,telemetry_audit=audits,notes=['Retrospective policy: temperature below 80 C and sampled free VRAM at least 512 MiB. Historical policies may differ.','Peak reserved minus peak allocated is a difference of maxima, not fragmentation or simultaneous unused memory.','Combined telemetry lacks batch/comparison identifiers; audit is run-level, not per-candidate thermal attribution.','Sampled pass does not prove continuous safety or complete telemetry coverage. Historical samples may overlap.'])
    out=base/'memory_thermal_analysis'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ');out.mkdir(parents=True)
    write_csv(out/'architecture_memory_metrics.csv',memory);write_csv(out/'thermal_telemetry_audit.csv',audits)
    (out/'memory_thermal_summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False),encoding='utf-8')
    for r in memory: print(f"{r['model']}: allocated {r['peak_allocated_mib']:.2f} MiB | reserved {r['peak_reserved_mib']:.2f} MiB | min free {r['minimum_sampled_free_vram_mib']:.2f} MiB")
    print(json.dumps({k:v for k,v in summary.items() if k not in ('selected_memory','telemetry_audit','notes')},indent=2));print('Output:',out)

if __name__=='__main__': main()
