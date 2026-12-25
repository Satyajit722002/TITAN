"""Sequential cold/warm inference benchmark; no training or checkpoint writes."""
from dataclasses import replace
from statistics import mean, median
from math import ceil
from time import perf_counter


def summarize(values):
    if not values or any(v <= 0 for v in values):
        raise ValueError('Expected positive timings')
    return dict(mean_ms=mean(values), median_ms=median(values), p95_ms=sorted(values)[ceil(.95*len(values))-1])


def benchmark(config, source, service, *, guard=None, warmup=5, iterations=20, sizes=(1,4,8,16,32)):
    if iterations < 1 or warmup < 0 or not sizes or any(type(n) is not int or not 1 <= n <= 32 for n in sizes):
        raise ValueError('Invalid benchmark settings')
    if config.device != 'cpu' and guard is None:
        raise RuntimeError('CUDA requires safety guard')
    cache = service.cache
    if cache.stats()['active_leases']:
        raise RuntimeError('Benchmark requires exclusive cache')
    cache.clear()
    def timed(fn):
        start = perf_counter(); result = fn(); return result, (perf_counter()-start)*1000
    def single():
        return service.predict(config, source, gpu_guard=guard)
    cold, cold_ms = timed(single)
    for _ in range(warmup): single()
    wall, forward = [], []
    for _ in range(iterations):
        result, ms = timed(single); wall.append(ms); forward.append(result['forward_latency_ms'])
    rows = []
    for n in sizes:
        cfg = replace(config, batch_size=n)
        def batch(): return service.predict_batch(cfg, [source]*n, gpu_guard=guard)
        for _ in range(warmup): batch()
        times, fw = [], []
        max_delta = 0.0
        for _ in range(iterations):
            result, ms = timed(batch); times.append(ms); fw.append(result['forward_latency_ms'])
            if result['samples'] != n or len(result['predictions']) != n: raise RuntimeError('Batch count mismatch')
            for p in result['predictions']:
                max_delta = max(max_delta, max(abs(a-b) for a,b in zip(cold['probabilities'],p['probabilities'])))
        rows.append(dict(batch_size=n, end_to_end=summarize(times), forward=summarize(fw), throughput_img_s=n*iterations*1000/sum(times), forward_throughput_img_s=n*iterations*1000/sum(fw), max_probability_delta=max_delta, parity_pass=max_delta<=1e-4))
    return dict(config=config.to_dict(), warmup=warmup, iterations=iterations, cold_start_ms=cold_ms, warm_end_to_end=summarize(wall), warm_forward=summarize(forward), cold_to_warm_ratio=cold_ms/median(wall), batches=rows, cache=cache.stats(), status='completed' if all(r['parity_pass'] for r in rows) else 'parity_failed')
