"""TITAN 10.9.1: read-only evidence inventory, without GPU execution."""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import csv
import hashlib
import json
import math

ROOT = Path(__file__).resolve().parents[2]

def reject_constant(value):
    raise ValueError(f'Nonfinite JSON constant: {value}')

def validate(value):
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError('Nonfinite numeric value')
    if isinstance(value, dict):
        for child in value.values(): validate(child)
    elif isinstance(value, list):
        for child in value: validate(child)

def collect(root, output):
    root = root.resolve()
    if not root.is_dir(): raise FileNotFoundError(root)
    output = output.resolve()
    rows, reports = [], []
    for path in sorted(root.rglob('*')):
        if not path.is_file() or output in path.resolve().parents:
            continue
        relative = path.relative_to(root)
        if 'centralized_reporting' in relative.parts:
            continue
        if path.suffix.lower() not in {'.json', '.csv', '.jsonl', '.png', '.html'}:
            continue
        row = dict(path=relative.as_posix(), category=relative.parts[0],
                   format=path.suffix.lower(), bytes=0, sha256='',
                   model='', source_status='', inspection='indexed', error='')
        try:
            raw = path.read_bytes()
            row['bytes'] = len(raw)
            row['sha256'] = hashlib.sha256(raw).hexdigest()
            if path.suffix.lower() == '.json' and 'summary' in path.stem.lower():
                data = json.loads(raw.decode('utf-8-sig'), parse_constant=reject_constant)
                if not isinstance(data, dict): raise ValueError('Expected summary object')
                validate(data)
                row['model'] = str(data.get('model_name', data.get('model', '')))
                row['source_status'] = str(data.get('status', 'unspecified'))
                row['inspection'] = 'parsed_summary'
                reports.append({'path': row['path'], 'sha256': row['sha256'], 'data': data})
        except (OSError, ValueError, UnicodeError, RecursionError) as exc:
            row['inspection'] = 'error'
            row['error'] = str(exc)
        rows.append(row)
    output.mkdir(parents=True, exist_ok=False)
    fields = ['path','category','format','bytes','sha256','model','source_status','inspection','error']
    with (output/'report_inventory.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)
    (output/'collected_summaries.json').write_text(json.dumps(reports, indent=2, allow_nan=False), encoding='utf-8')
    errors = [r for r in rows if r['inspection']=='error']
    statuses = {}
    for r in reports:
        status = str(r['data'].get('status','unspecified'))
        statuses[status] = statuses.get(status,0)+1
    summary = {'status': 'partial' if errors or not reports else 'completed',
               'source_root': str(root), 'indexed_files': len(rows),
               'parsed_summaries': len(reports), 'inspection_errors': len(errors),
               'source_status_counts': statuses,
               'categories': sorted({r['category'] for r in rows}),
               'notes': ['All historical runs retained; no latest-run selection yet.',
                         'Only summary JSON is parsed; other artifacts are indexed and hashed.',
                         'Collector completion does not establish benchmark completeness or eligibility.',
                         'No source reports or training configurations modified.']}
    (output/'collector_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    return summary

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=ROOT/'outputs'/'profiling')
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    output=args.output or args.root/'centralized_reporting'/stamp
    summary=collect(args.root,output)
    print(json.dumps(summary,indent=2)); print('Output:',output)
    return 0 if summary['status']=='completed' else 1

if __name__=='__main__':
    raise SystemExit(main())
