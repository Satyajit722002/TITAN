import argparse, json, sys
from pathlib import Path
from datetime import datetime, timezone
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from configs.inference_config import InferenceConfig
from src.inference.inference_benchmark import benchmark

def main():
    p=argparse.ArgumentParser(); p.add_argument('--model',required=True); p.add_argument('--experiment-id',required=True); p.add_argument('--image',required=True); p.add_argument('--device',choices=['cpu','cuda:0'],default='cpu'); p.add_argument('--iterations',type=int,default=20); p.add_argument('--warmup',type=int,default=5); p.add_argument('--batch-sizes',type=int,nargs='+',default=[1,4,8,16,32]); a=p.parse_args()
    c=InferenceConfig(a.model,a.experiment_id,device=a.device)
    from src.inference.model_cache import ModelCache,CachedInferenceService
    cache=ModelCache(); service=CachedInferenceService(cache)
    out=ROOT/'outputs/inference/benchmarks'/a.experiment_id/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'); out.mkdir(parents=True,exist_ok=False)
    def run(guard=None): return benchmark(c,Path(a.image),service,guard=guard,warmup=a.warmup,iterations=a.iterations,sizes=a.batch_sizes)
    try:
        if c.device=='cpu': result=run()
        else:
            import torch
            from src.profiling.gpu_monitor import build_gpu_monitor
            with build_gpu_monitor(c,output_dir=out/'telemetry') as monitor:
                device = torch.device(c.device)
                torch.cuda.init()
                torch.cuda.set_device(device)
                # Ensure caching allocator state is initialized on Windows CUDA builds
                # before resetting peak memory stats.
                _ = torch.empty(0, device=device)
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
                result=run(lambda _:monitor.check_safety())
                result['peak_allocated_mib']=torch.cuda.max_memory_allocated(device)/2**20
                result['peak_reserved_mib']=torch.cuda.max_memory_reserved(device)/2**20
                monitor.check_safety()
        (out/'benchmark_summary.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
        print(json.dumps(result,indent=2)); print(out)
        if result['status']!='completed': raise SystemExit(1)
    finally: cache.clear()
if __name__=='__main__': main()

