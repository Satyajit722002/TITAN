"""TITAN 10.9.7: offline HTML and JSON report from a pinned dashboard lineage."""
import argparse
import base64
import hashlib
import html
import json
from datetime import datetime, timezone
from pathlib import Path

BASE = Path(__file__).resolve().parents[2] / 'outputs/profiling/centralized_reporting'
MODELS = {'convnext_tiny','convnext_small','swin_tiny','swin_small'}

def read(path, expected=None):
    path = Path(path).resolve()
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if expected is not None and digest != expected:
        raise ValueError(f'Fingerprint mismatch: {path}')
    data = json.loads(raw)
    json.dumps(data, allow_nan=False)
    return data, {'path': str(path), 'sha256': digest}

def esc(value):
    if isinstance(value, float): value = f'{value:.3f}'
    if isinstance(value, (dict,list)): value = json.dumps(value, ensure_ascii=False)
    return html.escape(str(value) if value is not None else 'Not recorded')

def table(rows, fields):
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+esc(k.replace('_',' '))+'</th>' for k in fields)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+esc(r.get(k))+'</td>' for k in fields)+'</tr>' for r in rows)+'</tbody></table></div>'

def build(dashboard_path, output):
    dashboard_path = Path(dashboard_path).resolve()
    d, ds = read(dashboard_path)
    reports, sources = {'dashboard':d}, {'dashboard':ds}
    for key in ('architecture','memory','impact'):
        ref=d['sources'][key]
        reports[key],sources[key]=read(ref['path'],ref['sha256'])
    a,m,i=(reports[k] for k in ('architecture','memory','impact'))
    for r in (m,i):
        if Path(r['architecture_source']).resolve()!=Path(sources['architecture']['path']): raise ValueError('Mixed architecture lineage')
    if i['architecture_sha256']!=sources['architecture']['sha256']: raise ValueError('Impact lineage mismatch')
    norm, ns=read(a['normalization_source'],a['normalization_sha256'])
    sources['normalized_metrics']=ns
    n, nsrc=read(Path(ns['path']).with_name('normalization_summary.json'))
    c, csrc=read(Path(n['source']).with_name('collector_summary.json'))
    sources.update(normalization=nsrc,collector=csrc)
    reports.update(normalization=n,collector=c)
    if Path(m['inventory_source']).resolve().parent!=Path(csrc['path']).parent: raise ValueError('Mixed collector lineage')
    rows=a['balanced_comparison']; mem=m['selected_memory']; impact=i['combined_impact']
    for group in (rows,mem,impact):
        if len(group)!=4 or {r['model'] for r in group}!=MODELS: raise ValueError('Incomplete architecture coverage')
    for group in (mem,impact):
        if {r['model']:(r['candidate_id'],r['batch_size']) for r in group}!={r['model']:(r['candidate_id'],r['batch_size']) for r in rows}: raise ValueError('Candidate mismatch')
    charts=[]; images=[]
    if len(d['files'])!=10 or len(set(d['files']))!=10: raise ValueError('Expected ten distinct dashboard charts')
    for name in d['files']:
        if Path(name).name!=name or not name.endswith('.png'): raise ValueError('Invalid chart filename')
        raw=(dashboard_path.parent/name).read_bytes()
        if not raw.startswith(b'\x89PNG\r\n\x1a\n'): raise ValueError('Invalid PNG: '+name)
        charts.append({'name':name,'sha256':hashlib.sha256(raw).hexdigest()})
        images.append('<figure><img alt="'+esc(name)+'" src="data:image/png;base64,'+base64.b64encode(raw).decode('ascii')+'"><figcaption>'+esc(name)+'</figcaption></figure>')
    statuses={k:r['status'] for k,r in reports.items()}
    status='completed' if all(v=='completed' for v in statuses.values()) and m['selected_run_safety_status']=='sampled_pass' else 'partial'
    notes=['Production approval remains false; accuracy, convergence and sustained training are unverified.','Different optimized batch sizes prevent architecture-only causal comparisons.','Thermal evidence is sampled and run-level.','Chart hashes are recorded at consolidation, not verified against historical hashes.','Collector and normalization summary hashes are recorded now; their original linkage was path-based.','Hardware reference: NVIDIA Quadro T1000, 4096 MiB; not a new hardware measurement.']
    summary=dict(status=status,production_approved=False,generated_utc=datetime.now(timezone.utc).isoformat(),source_statuses=statuses,sources=sources,charts=charts,notes=notes,reports=reports)
    best=max(rows,key=lambda r:r['throughput_img_s'])
    sections=[('Executive summary',f'<p>Highest balanced throughput: {esc(best["model"])} — {esc(best["throughput_img_s"])} images/s. Report status: {esc(status)}. Production approved: FALSE.</p>'),('Hardware and evidence inventory', '<p>NVIDIA Quadro T1000 · 4096 MiB (project reference)</p>'+table([c],['indexed_files','parsed_summaries','inspection_errors','source_status_counts','categories'])+table([n],['normalized_rows','reports_mapped','reports_unmapped','rows_with_issues'])),('Architecture comparison',table(rows,['model','batch_size','parameter_count','throughput_img_s','throughput_per_gib','estimated_epoch_seconds'])),('Memory and thermal analysis','<p>Selected run safety: '+esc(m['selected_run_safety_status'])+'</p>'+table(mem,['model','peak_allocated_mib','peak_reserved_mib','minimum_sampled_free_vram_mib','memory_policy_pass'])+table(m['telemetry_audit'],['source','selected_combined_run','maximum_temperature_c','policy_violations','status'])),('Optimization impact',table(impact,['model','baseline_speedup','same_batch_speedup','batch_scaling_factor'])+table([i['context_coverage']],list(i['context_coverage']))),('Visual dashboard',''.join(images)),('Training recommendations',table(rows,['model','candidate_id','configuration'])),('Engineering limitations','<ul>'+''.join('<li>'+esc(x)+'</li>' for x in notes+[f'{k}: {note}' for k,r in reports.items() for note in r.get('notes',[])])+'</ul>'),('Source traceability',table([{'report':k,'status':statuses.get(k),**v} for k,v in sources.items()],['report','status','path','sha256']))]
    body=''.join('<section id="s'+str(j)+'"><h2>'+esc(title)+'</h2>'+content+'</section>' for j,(title,content) in enumerate(sections))
    nav=' · '.join('<a href="#s'+str(j)+'">'+esc(title)+'</a>' for j,(title,_) in enumerate(sections))
    page='<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>TITAN | Profiling report</title><style>body{font:16px system-ui;color:#172638;background:#f2f5f8;max-width:1200px;margin:auto;padding:24px}header,section{background:white;padding:24px;margin:16px 0;border-radius:12px}h1,h2{color:#123b55}nav{line-height:2}a{color:#12617b}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:14px}th,td{text-align:left;padding:10px;border-bottom:1px solid #dce4eb;overflow-wrap:anywhere}th{background:#eaf0f5}img{max-width:100%;height:auto}figure{margin:20px 0}figcaption{color:#536576}li{margin:8px 0}</style><header><h1>TITAN — GPU Performance Engineering</h1><p>Consolidated benchmark report · '+esc(summary['generated_utc'])+'</p><nav>'+nav+'</nav></header>'+body+'</html>'
    output.mkdir(parents=True,exist_ok=False)
    (output/'consolidated_profiling_report.html').write_text(page,encoding='utf-8')
    (output/'consolidated_profiling_report.json').write_text(json.dumps(summary,indent=2,allow_nan=False),encoding='utf-8')
    return summary

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--dashboard',type=Path);args=p.parse_args()
    candidates=sorted((BASE/'visual_dashboard').glob('*/dashboard_summary.json'),reverse=True)
    source=args.dashboard or (candidates[0] if candidates else None)
    if source is None: raise SystemExit('No dashboard report found')
    out=BASE/'consolidated_reports'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    result=build(source,out)
    print('Status:',result['status'],'| Sources:',len(result['sources']),'| Charts:',len(result['charts']))
    print('Production approved: FALSE\nOutput:',out)

if __name__=='__main__': main()
