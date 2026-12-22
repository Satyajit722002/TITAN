"""Portable HTML report and machine-readable completion record."""
import json
from html import escape
from pathlib import Path

def write_report(output_dir, record, protocol, checkpoint, metrics):
    out=Path(output_dir)
    if any((out/n).exists() for n in ('evaluation_summary.json','evaluation_report.html')): raise FileExistsError('Report exists')
    rows=''.join(f'<tr><th>{escape(str(k))}</th><td>{escape(str(v))}</td></tr>' for k,v in record.items())
    images=''.join(f'<figure><img src="{escape(p.relative_to(out).as_posix(),quote=True)}" alt="{escape(p.stem)}"><figcaption>{escape(p.stem)}</figcaption></figure>' for p in sorted(out.rglob('*.png')))
    links=''.join(f'<li><a href="{escape(p.relative_to(out).as_posix(),quote=True)}">{escape(p.relative_to(out).as_posix())}</a></li>' for p in sorted(out.rglob('*')) if p.is_file())
    html=f'<!doctype html><html lang="en"><meta charset="utf-8"><title>TITAN evaluation</title><style>body{{font:16px system-ui;max-width:1000px;margin:40px auto;padding:20px;color:#172033}}th,td{{padding:8px;text-align:left;border-bottom:1px solid #ddd;overflow-wrap:anywhere}}img{{max-width:100%}}table{{width:100%}}</style><h1>TITAN held-out evaluation</h1><p>Training status: {escape(record["status"])}. Production approval: false. Timing measures forward pass only.</p><table>{rows}</table>{images}<h2>Artifacts</h2><ul>{links}</ul></html>'
    with (out/'evaluation_report.html').open('x',encoding='utf-8') as f: f.write(html)
    with (out/'evaluation_summary.json').open('x',encoding='utf-8') as f: json.dump(dict(status='completed',production_approved=False,record=record,protocol=protocol,checkpoint_metadata=checkpoint,classification=metrics),f,indent=2,allow_nan=False)
