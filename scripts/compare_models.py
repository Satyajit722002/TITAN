import argparse,json,sys
from pathlib import Path
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from src.evaluation.architecture_comparison import compare_architectures,export_comparison
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('summaries',nargs='+',type=Path); a=p.parse_args(); rows=[]
    for path in a.summaries:
        data=json.loads(path.read_text(encoding='utf-8'))
        if data['status']!='completed': raise ValueError('Incomplete evaluation')
        rows.append(data['record'])
    out=ROOT/'outputs/evaluation/comparisons'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'); export_comparison(compare_architectures(rows),out); print(out)
