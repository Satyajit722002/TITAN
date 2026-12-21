"""TITAN 10.9.6: render a coherent, CPU-only profiling dashboard."""
import argparse
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parents[2] / 'outputs/profiling/centralized_reporting'
MODELS = {'convnext_tiny','convnext_small','swin_tiny','swin_small'}

def latest(base, pattern):
    paths = sorted(base.glob(pattern), reverse=True)
    if not paths: raise FileNotFoundError(f'{base}: {pattern}')
    return paths[0]

def load(path):
    raw = path.read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()

def index(rows):
    result = {r['model']: r for r in rows}
    if len(rows) != 4 or set(result) != MODELS: raise ValueError('Incomplete or duplicate architecture coverage')
    return result

def validate(arch, memory, impact, arch_path, digest):
    if arch['status'] != 'completed': raise ValueError('Architecture report incomplete')
    for report in (memory, impact):
        if Path(report['architecture_source']).resolve() != arch_path.resolve(): raise ValueError('Mixed architecture report sources')
    if impact['architecture_sha256'] != digest: raise ValueError('Architecture fingerprint mismatch')
    a,m,i = map(index,(arch['balanced_comparison'],memory['selected_memory'],impact['combined_impact']))
    for model in a:
        for r in (m[model],i[model]):
            if any(r[k]!=a[model][k] for k in ('candidate_id','batch_size')): raise ValueError('Candidate mismatch: '+model)
        for r,k in [(m[model],'peak_allocated_mib'),(i[model],'throughput_img_s'),(i[model],'baseline_speedup'),(i[model],'same_batch_speedup')]:
            if not math.isclose(r[k],a[model][k],rel_tol=1e-8): raise ValueError('Metric mismatch: '+k)
    return a,m,i

def render(arch,memory,impact,arch_path,digest,out):
    a,m,i=validate(arch,memory,impact,arch_path,digest)
    models=sorted(a,key=lambda k:-a[k]['throughput_img_s']); labels=[k.replace('_',' ').title() for k in models]
    def values(rows,key):
        v=[rows[k][key] for k in models]
        if not all(type(x) in (int,float) and math.isfinite(x) and x>=0 for x in v): raise ValueError('Invalid metric: '+key)
        return v
    charts=[('01_throughput','Training throughput','Images/s',[(a,'throughput_img_s','Throughput')]),('02_memory','Peak GPU memory','MiB',[(m,'peak_allocated_mib','Allocated'),(m,'peak_reserved_mib','Reserved')]),('03_efficiency','Memory efficiency','Images/s/GiB',[(a,'throughput_per_gib','Efficiency')]),('04_speedup','Overall and same-batch speedup','Speedup (x)',[(a,'baseline_speedup','Overall'),(a,'same_batch_speedup','Same batch')]),('05_batch_scaling','Derived batch scaling','Factor (x)',[(i,'batch_scaling_factor','Derived scaling')]),('06_epoch','Estimated training epoch','Seconds',[(a,'estimated_epoch_seconds','Estimate')]),('07_free_vram','Minimum sampled free VRAM','MiB',[(m,'minimum_sampled_free_vram_mib','Free VRAM')])]
    # Validate every plotted series before creating artifacts.
    for _,_,_,series in charts:
        for rows,key,_ in series: values(rows,key)
    temps=[r['maximum_temperature_c'] for r in memory['telemetry_audit'] if r['selected_combined_run'] and r['maximum_temperature_c'] is not None]
    if not all(type(t) in (int,float) and math.isfinite(t) and 0<=t<=150 for t in temps): raise ValueError('Invalid temperature')
    out.mkdir(parents=True,exist_ok=False)
    def bars(ax,spec):
        name,title,unit,series=spec; width=.75/len(series)
        for j,(rows,key,label) in enumerate(series):
            bars=ax.bar([x+(j-(len(series)-1)/2)*width for x in range(4)],values(rows,key),width,label=label)
            ax.bar_label(bars,fmt='%.1f',fontsize=8,padding=2)
        ax.set_xticks(range(4),labels,rotation=18,ha='right'); ax.set_title(title);ax.set_ylabel(unit);ax.margins(y=.18);ax.grid(axis='y',alpha=.2)
        if len(series)>1: ax.legend(fontsize=8)
        if name=='07_free_vram': ax.axhline(512,linestyle='--',label='512 MiB policy');ax.legend(fontsize=8)
    def tradeoff(ax):
        for k,label in zip(models,labels):
            x,y=a[k]['peak_allocated_mib'],a[k]['throughput_img_s'];ax.scatter(x,y,s=55,label=label)
        ax.set(xlabel='Peak allocated MiB',ylabel='Images/s',title='Performance vs memory');ax.legend(fontsize=8);ax.grid(alpha=.2)
    def thermal(ax):
        ax.set_title('Selected combined-run temperature')
        if temps:
            ax.bar(['Sampled maximum'],[max(temps)]);ax.axhline(80,linestyle='--',label='80 C policy');ax.set_ylabel('Degrees C');ax.legend(fontsize=8)
        else: ax.text(.5,.5,'No verified temperature samples',ha='center',va='center',transform=ax.transAxes);ax.set_xticks([]);ax.set_yticks([])
        ax.text(.5,.95,memory['selected_run_safety_status'],ha='center',va='top',transform=ax.transAxes)
    plots=[(s[0],lambda ax,s=s:bars(ax,s)) for s in charts]+[('08_tradeoff',tradeoff),('09_thermal',thermal)]
    files=[]
    for name,draw in plots:
        fig,ax=plt.subplots(figsize=(8,4.8));draw(ax);fig.tight_layout();filename=name+'.png';fig.savefig(out/filename,dpi=150);plt.close(fig);files.append(filename)
    fig,axes=plt.subplots(3,3,figsize=(19,13));
    for ax,(_,draw) in zip(axes.flat,plots): draw(ax)
    fig.suptitle('TITAN | GPU performance engineering\nBenchmark recommendations only — production approval: FALSE',fontsize=17)
    fig.tight_layout(rect=(0,0,1,.95));fig.savefig(out/'unified_dashboard.png',dpi=150);plt.close(fig);files.append('unified_dashboard.png')
    return files

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('architecture','memory','impact'): p.add_argument('--'+key,type=Path)
    args=p.parse_args()
    paths={'architecture':args.architecture or latest(BASE/'architecture_analysis','*/architecture_analysis_summary.json'),'memory':args.memory or latest(BASE/'memory_thermal_analysis','*/memory_thermal_summary.json'),'impact':args.impact or latest(BASE/'optimization_impact','*/optimization_impact_summary.json')}
    loaded={k:load(v) for k,v in paths.items()};a,m,i=[loaded[k][0] for k in paths]
    out=BASE/'visual_dashboard'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    files=render(a,m,i,paths['architecture'],loaded['architecture'][1],out)
    summary=dict(status='completed' if all(r['status']=='completed' for r in (a,m,i)) and m['selected_run_safety_status']=='sampled_pass' else 'partial',production_approved=False,charts=len(files),architectures=4,source_statuses={k:v[0]['status'] for k,v in loaded.items()},selected_run_safety_status=m['selected_run_safety_status'],sources={k:dict(path=str(paths[k]),sha256=v[1]) for k,v in loaded.items()},files=files,notes=['Balanced profiles; different batch sizes.','Thermal evidence is run-level and sampled, not continuous.','Epoch estimates exclude validation and checkpointing.','Memory source has no upstream architecture hash; path and candidate metrics checked.','No new GPU measurements.'])
    (out/'dashboard_summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False),encoding='utf-8');print(json.dumps(summary,indent=2));print('Output:',out)

if __name__=='__main__': main()
