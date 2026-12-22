import argparse
from pathlib import Path
import sys
from datetime import datetime, timezone
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from configs.evaluation_config import EvaluationConfig
from src.evaluation.evaluation_engine import evaluate

def run_evaluation(config, out):
    if config.device == 'cpu':
        return evaluate(config,out)
    from src.profiling.gpu_monitor import build_gpu_monitor
    # Separate telemetry directory: evaluate requires a fresh output directory.
    telemetry=out.parent/(out.name+'_gpu_telemetry')
    try:
        with build_gpu_monitor(config, output_dir=telemetry) as monitor:
            result=evaluate(config,out,guard=lambda _:monitor.check_safety())
    except Exception:
        # Never leave a completed summary after a late safety violation.
        summary=out/"evaluation_summary.json"
        if summary.is_file():
            summary.rename(out/"evaluation_summary.invalid.json")
        raise
    return result

def main():
    p=argparse.ArgumentParser(); p.add_argument('--model',required=True); p.add_argument('--experiment-id',required=True); p.add_argument('--allow-partial',action='store_true'); p.add_argument('--batch-size',type=int,default=16); p.add_argument('--device',choices=['cpu','cuda:0'],default='cpu'); a=p.parse_args()
    c=EvaluationConfig(a.model,a.experiment_id,batch_size=a.batch_size,allow_partial=a.allow_partial,device=a.device)
    out=ROOT/'outputs/evaluation'/a.experiment_id/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    print(run_evaluation(c,out)); print('Output:',out)
if __name__=='__main__': main()
