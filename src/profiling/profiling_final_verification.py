"""TITAN 10.9.8: read-only artifact acceptance gate (standard library)."""
import argparse
import base64
import csv
import hashlib
import json
import math
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / 'outputs/profiling'
MODELS = {'convnext_tiny', 'convnext_small', 'swin_tiny', 'swin_small'}
PROFILES = {'baseline', 'performance', 'memory_efficient', 'balanced'}

def require(condition, message):
    if not condition:
        raise ValueError(message)

def digest(raw):
    return hashlib.sha256(raw).hexdigest()

def read(path):
    obj = json.loads(Path(path).read_bytes())
    json.dumps(obj, allow_nan=False)
    return obj

def close(a, b):
    return math.isclose(a, b, rel_tol=1e-8, abs_tol=1e-9)

class Images(HTMLParser):
    def __init__(self):
        super().__init__(); self.hashes = {}
    def handle_starttag(self, tag, attrs):
        if tag == 'img':
            a = dict(attrs); src = a['src']; name = a['alt']
            require(src.startswith('data:image/png;base64,'), 'External or invalid image')
            require(name not in self.hashes, 'Duplicate embedded image')
            self.hashes[name] = digest(base64.b64decode(src.split(',',1)[1], validate=True))

def verify(path, root):
    data = read(path); reports = data['reports']; sources = data['sources']; checks = []
    def check(name, fn):
        try:
            fn(); checks.append(dict(check=name,status='passed'))
        except Exception as exc:
            checks.append(dict(check=name,status='failed',detail=str(exc)))
    def lineage():
        for key, ref in sources.items():
            raw = Path(ref['path']).read_bytes()
            require(digest(raw)==ref['sha256'], f'Changed source: {key}')
            if key in reports:
                require(read(ref['path'])==reports[key], f'Embedded report mismatch: {key}')
        require(set(reports)=={'dashboard','architecture','memory','impact','normalization','collector'}, 'Missing report')
    def inventory():
        c=reports['collector']; p=Path(sources['collector']['path']).with_name('report_inventory.csv')
        with p.open(encoding='utf-8-sig',newline='') as f: rows=list(csv.DictReader(f))
        require(len(rows)==c['indexed_files']==len({r['path'] for r in rows}), 'Inventory count mismatch')
        require(c['inspection_errors']==0, 'Collector inspection errors')
        for r in rows:
            target=(root/r['path']).resolve(); target.relative_to(root.resolve())
            raw=target.read_bytes()
            require(digest(raw)==r['sha256'] and len(raw)==int(r['bytes']), f'Artifact changed: {r["path"]}')
        summaries=read(p.with_name('collected_summaries.json'))
        require(len(summaries)==c['parsed_summaries'], 'Summary count mismatch')
        indexed={r['path']:r for r in rows}
        for s in summaries:
            require(s['sha256']==indexed[s['path']]['sha256'] and s['data']==read(root/s['path']), 'Collected summary mismatch')
    def architecture():
        a=reports['architecture']; rows=a['all_profiles']; balanced=a['balanced_comparison']
        require(len(rows)==16 and {(r['model'],r['profile']) for r in rows}=={(m,p) for m in MODELS for p in PROFILES}, 'Profile coverage mismatch')
        require(len(balanced)==4 and {r['model'] for r in balanced}==MODELS, 'Balanced coverage mismatch')
        for r in rows:
            t=r['throughput_img_s']; mem=r['peak_allocated_mib']; require(t>0 and mem>0,'Invalid metrics')
            b=next(x for x in rows if x['model']==r['model'] and x['profile']=='baseline')
            require(close(r['baseline_speedup'],t/b['throughput_img_s']), 'Baseline speedup mismatch')
            require(close(r['throughput_per_gib'],t*1024/mem) and close(r['estimated_epoch_seconds'],45000/t),'Derived metric mismatch')
        require(all(r in rows and r['profile']=='balanced' for r in balanced),'Balanced profile mismatch')
        normalized=read(sources['normalized_metrics']['path'])
        for r in rows:
            matches=[n for n in normalized if n.get('source_path')==r['source_path'] and n.get('source_sha256')==r['source_sha256'] and n.get('model')==r['model'] and n.get('selection_profile')==r['profile'] and n.get('candidate_id')==r['candidate_id']]
            require(len(matches)==1,'Normalized evidence mismatch')
            n=matches[0]; require(n['source_complete'] and n['metric_screen_passed'] and n['metrics']['eligible'] is True,'Ineligible profile')
            for k in ('throughput_img_s','peak_allocated_mib','baseline_speedup','same_batch_speedup'):
                require(close(n['metrics'][k],r[k]),'Normalized metric mismatch: '+k)
    def memory():
        m=reports['memory']; rows=m['selected_memory']; a=reports['architecture']['balanced_comparison']
        require(len(rows)==4 and {r['model'] for r in rows}==MODELS,'Memory coverage mismatch')
        for r in rows:
            b=next(x for x in a if x['model']==r['model'])
            require((r['candidate_id'],r['batch_size'])==(b['candidate_id'],b['batch_size']),'Memory candidate mismatch')
            require(0<r['peak_allocated_mib']<=r['peak_reserved_mib'] and close(r['peak_allocated_mib'],b['peak_allocated_mib']),'Memory inconsistency')
            require(r['minimum_sampled_free_vram_mib']>=512 and r['memory_policy_pass'] is True,'Free VRAM policy failed')
        relevant=[r for r in m['telemetry_audit'] if r['selected_combined_run']]
        require(m['selected_run_safety_status']=='sampled_pass' and relevant and not m['telemetry_errors'],'Selected thermal evidence incomplete')
        for r in relevant:
            require(r['samples']>0 and r['status']=='sampled_pass' and r['policy_violations']==0 and r['maximum_temperature_c']<80 and r['minimum_free_vram_mib']>=512,'Sampled safety failed')
    def impact():
        rows=reports['impact']['combined_impact']; a=reports['architecture']['balanced_comparison']
        require(len(rows)==4 and {r['model'] for r in rows}==MODELS,'Impact coverage mismatch')
        for r in rows:
            b=next(x for x in a if x['model']==r['model'])
            require((r['candidate_id'],r['batch_size'])==(b['candidate_id'],b['batch_size']),'Impact candidate mismatch')
            for k in ('throughput_img_s','baseline_speedup','same_batch_speedup'): require(close(r[k],b[k]),'Impact metric mismatch')
            require(r['same_batch_speedup']>0 and close(r['batch_scaling_factor']*r['same_batch_speedup'],r['baseline_speedup']),'Speedup decomposition mismatch')
    def charts():
        expected={r['name']:r['sha256'] for r in data['charts']}
        require(len(expected)==len(data['charts'])==10,'Chart count mismatch')
        require(set(expected)==set(reports['dashboard']['files']),'Dashboard chart list mismatch')
        for name, sha in expected.items():
            require(Path(name).name==name,'Invalid chart name')
            raw=(Path(sources['dashboard']['path']).parent/name).read_bytes()
            require(raw.startswith(b'\x89PNG\r\n\x1a\n') and digest(raw)==sha,'Chart changed: '+name)
        parser=Images(); parser.feed(path.with_suffix('.html').read_text(encoding='utf-8')); parser.close()
        require(parser.hashes==expected,'Embedded chart mismatch')
    def status():
        require(data['production_approved'] is False,'Unexpected production approval')
        require(all(r.get('production_approved',False) is False for r in reports.values()),'Unexpected source approval')
        require(data['source_statuses']=={k:r['status'] for k,r in reports.items()},'Source status mismatch')
        require(data['status']=='completed' and all(r['status']=='completed' for r in reports.values()),'Partial report: inspect source statuses')
    for name,fn in [('source_lineage',lineage),('inventory_integrity',inventory),('normalized_architecture_metrics',architecture),('memory_and_sampled_thermal_safety',memory),('optimization_impact',impact),('dashboard_and_html_images',charts),('completion_and_approval',status)]: check(name,fn)
    return checks

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--report',type=Path); p.add_argument('--root',type=Path,default=ROOT); a=p.parse_args()
    base=a.root/'centralized_reporting'; paths=sorted((base/'consolidated_reports').glob('*/consolidated_profiling_report.json'),reverse=True)
    path=a.report or (paths[0] if paths else None)
    if path is None: raise SystemExit('No consolidated report found')
    try: checks=verify(path.resolve(),a.root)
    except Exception as exc: checks=[dict(check='report_read',status='failed',detail=str(exc))]
    passed=sum(r['status']=='passed' for r in checks); failed=len(checks)-passed
    out=base/'final_verification'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'); out.mkdir(parents=True)
    summary=dict(status='completed' if not failed else 'failed',source=str(path),passed=passed,failed=failed,production_approved=False,checks=checks,notes=['Artifact acceptance checks only; not full unit tests or new GPU measurements.','Sampled safety is not continuous safety. Training convergence remains unverified.'])
    (out/'verification_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    for r in checks: print(r['status'].upper(),r['check'],r.get('detail',''))
    print(f'Passed: {passed} | Failed: {failed}\nProduction approved: FALSE\nOutput: {out}')
    return int(bool(failed))

if __name__=='__main__': raise SystemExit(main())
