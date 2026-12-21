"""TITAN combined configuration screening; not convergence validation."""
import argparse
import csv
import gc
import json
import math
import multiprocessing
import random
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for folder in (ROOT, ROOT / 'src/models', ROOT / 'src/datasets'):
    sys.path.insert(0, str(folder))

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from src.profiling.optimizer_benchmark import OptimizerBenchmark
from src.datasets.cifar100_dataset import SPLIT_PATH

BASE = ROOT / 'outputs/profiling/optimization_comparison'
MODELS = ('convnext_tiny', 'convnext_small', 'swin_tiny', 'swin_small')
MIB = 1024 ** 2


def boolean(value):
    if value.lower() not in ('true', 'false'):
        raise ValueError(f'Invalid boolean: {value}')
    return value.lower() == 'true'


def seed_worker(worker_id):
    seed = torch.initial_seed() % (2 ** 32)
    random.seed(seed)
    np.random.seed(seed)


def write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read_queue(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    if not rows or len({r['candidate_id'] for r in rows}) != len(rows):
        raise ValueError('Empty queue or duplicate candidate IDs')
    for r in rows:
        for k in ('batch_size', 'workers'):
            r[k] = int(r[k])
        for k in ('activation_checkpointing', 'pin_memory'):
            r[k] = boolean(r[k])
        if r['model_name'] not in MODELS or r['optimizer'] not in ('standard','foreach','fused'):
            raise ValueError(f'Unsupported candidate: {r}')
        if r['precision'] != 'fp32' or r['activation_checkpointing']:
            raise ValueError('This screening version supports the current FP32, non-checkpointed queue only')
        if r['memory_layout'] not in ('contiguous','channels_last') or not 1 <= r['batch_size'] <= 32 or not 0 <= r['workers'] <= 4:
            raise ValueError(f'Unsupported settings: {r}')
    return rows


class CombinedBenchmark(OptimizerBenchmark):
    def __init__(self, row, args, out):
        # Parent validates synthetic batch sizes only up to 8. Initialize at 4,
        # then use the separately validated candidate batch for real data.
        super().__init__(model_name=row['model_name'], batch_size=4,
                         warmup=args.warmup, iterations=args.iterations,
                         repeats=args.repeats, device='cuda:0',
                         thermal_limit=80, min_free_vram=512)
        self.output_dir = out
        self.row = row
        self.batch_size = row['batch_size']
        self.args = args

    def run_one(self, repeat, batch_override=None):
        r = self.row
        batch = batch_override or self.batch_size
        self.cleanup()
        self.check_safety('before_model')
        seed = 42 + repeat
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        # Parent model factory seeds internally; synthetic inputs are discarded.
        model, synthetic, labels, criterion = self.prepare_model()
        del synthetic, labels
        fmt = torch.channels_last if r['memory_layout'] == 'channels_last' else torch.contiguous_format
        model = model.to(memory_format=fmt).train()
        optimizer = self.build_optimizer(model.parameters(), r['optimizer'])
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((.5070420877587145,.4866209038841231,.4412916291360295),
                                 (.26725825995588215,.25643577862547895,.2761462458375908))])
        dataset = datasets.CIFAR100(str(ROOT / 'data/raw/cifar100'), train=True, download=False, transform=transform)
        with np.load(SPLIT_PATH, allow_pickle=False) as split:
            indices = split['train_indices']
        if len(indices) != 45000 or len(np.unique(indices)) != 45000 or indices.min() < 0 or indices.max() >= len(dataset):
            raise ValueError('Invalid training split')
        count = (self.args.warmup + self.args.iterations) * batch
        subset = Subset(dataset, np.random.default_rng(seed).permutation(indices)[:count].tolist())
        kwargs = dict(batch_size=batch, shuffle=False, drop_last=True, num_workers=r['workers'], pin_memory=r['pin_memory'], worker_init_fn=seed_worker, generator=torch.Generator().manual_seed(seed))
        if r['workers']:
            kwargs.update(persistent_workers=True, prefetch_factor=2, timeout=60)
        loader = DataLoader(subset, **kwargs)
        iterator = iter(loader)
        losses = []
        peaks = []
        reserved = []
        times = []
        pinned = []
        temperatures = []
        free_values = []
        # Synchronization and gradient checks are outside measured timing.
        for step in range(self.args.warmup + self.args.iterations):
            self.check_safety(f'pre_step_{step}')
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            x, y = next(iterator)
            actual_pin = x.is_pinned() and y.is_pinned()
            x = x.to(self.device, non_blocking=actual_pin, memory_format=fmt)
            y = y.to(self.device, non_blocking=actual_pin)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            # Screen before updating; excluded from measured training latency.
            checks = [torch.isfinite(loss), torch.isfinite(logits).all()]
            checks.extend(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
            if not bool(torch.stack(checks).all().item()):
                raise RuntimeError('Nonfinite loss, logits or gradients')
            torch.cuda.synchronize()
            start = time.perf_counter()
            optimizer.step()
            torch.cuda.synchronize()
            elapsed += time.perf_counter() - start
            param_checks = [torch.isfinite(p).all() for p in model.parameters()]
            if not bool(torch.stack(param_checks).all().item()):
                raise RuntimeError('Nonfinite updated parameters')
            peaks.append(torch.cuda.max_memory_allocated() / MIB)
            reserved.append(torch.cuda.max_memory_reserved() / MIB)
            self.check_safety(f'post_step_{step}')
            free_values.append(torch.cuda.mem_get_info()[0] / MIB)
            if step >= self.args.warmup:
                times.append(elapsed)
                losses.append(float(loss.detach().item()))
                pinned.append(actual_pin)
        if r['pin_memory'] and not all(pinned):
            raise RuntimeError('Requested pinned memory was not delivered')
        result = dict(candidate_id=r['candidate_id'], model_name=r['model_name'], repeat=repeat,
                      batch_size=batch, comparison='same_batch' if batch_override else 'candidate',
                      images_per_second=batch * len(times) / sum(times), median_step_ms=statistics.median(times)*1000,
                      peak_allocated_mib=max(peaks), peak_reserved_mib=max(reserved),
                      minimum_sampled_free_vram_mib=min(free_values), mean_loss=statistics.mean(losses),
                      successful_updates=len(times), actually_pinned=all(pinned), status='passed')
        del iterator, loader, optimizer, model, x, y, logits, loss, checks, param_checks
        self.cleanup()
        return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--queue', type=Path)
    p.add_argument('--model', choices=MODELS)
    p.add_argument('--warmup', type=int, default=3)
    p.add_argument('--iterations', type=int, default=10)
    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--dry-run', action='store_true')
    args = p.parse_args()
    if not 1 <= args.warmup <= 10 or not 3 <= args.iterations <= 50 or not 2 <= args.repeats <= 5:
        p.error('Invalid warmup, iterations or repeats')
    queue = args.queue or max((BASE / 'candidate_selection').glob('*/combined_validation_queue.csv'), key=lambda x:x.stat().st_mtime)
    rows = read_queue(queue)
    if args.model:
        rows = [r for r in rows if r['model_name'] == args.model]
    if not rows:
        raise ValueError('No matching candidates')
    baselines = {r['model_name']:r for r in rows if r['candidate_id'].endswith('_baseline')}
    if set(baselines) != {r['model_name'] for r in rows}:
        raise ValueError('Missing baseline')
    print(f'Queue: {queue}\nCandidates: {len(rows)}')
    for r in rows:
        print(r['candidate_id'], r['batch_size'], r['optimizer'], r['memory_layout'])
    if args.dry_run:
        return
    out = BASE / 'combined_validation' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    out.mkdir(parents=True)
    trials, failures = [], []
    tasks = [(r, None) for r in rows]
    # Matched-batch standard baselines separate batch scaling from other changes.
    for model, baseline in baselines.items():
        for batch in sorted({r['batch_size'] for r in rows if r['model_name']==model} - {baseline['batch_size']}):
            tasks.append((baseline, batch))
    aborted = False
    for repeat in range(args.repeats):
        order = tasks.copy()
        random.Random(42+repeat).shuffle(order)
        for row, override in order:
            print(f"Trial {repeat+1}/{args.repeats}: {row['candidate_id']} batch={override or row['batch_size']}", flush=True)
            engine = None
            try:
                engine = CombinedBenchmark(row, args, out)
                trials.append(engine.run_one(repeat, override))
            except Exception as exc:
                failures.append(dict(candidate_id=row['candidate_id'], batch_size=override or row['batch_size'], repeat=repeat, error=str(exc)))
                print(f'STOPPED: {exc}', flush=True)
                aborted = True
            finally:
                if engine is not None:
                    # Preserve the inherited safety samples if exposed as a list.
                    for name in ('telemetry', 'safety_telemetry', 'telemetry_records'):
                        samples = getattr(engine, name, None)
                        if isinstance(samples, list) and samples and isinstance(samples[0], dict):
                            with (out/'gpu_safety_telemetry.jsonl').open('a', encoding='utf-8') as f:
                                for sample in samples:
                                    f.write(json.dumps(dict(sample, candidate_id=row['candidate_id'], repeat=repeat), default=str)+'\n')
                            break
                del engine
                gc.collect()
                torch.cuda.empty_cache()
                write_csv(out/'combined_trials.csv', trials)
                write_csv(out/'failed_trials.csv', failures)
            if aborted:
                break
        if aborted:
            break
    metrics = []
    for row, override in tasks:
        batch = override or row['batch_size']
        comparison = 'same_batch' if override else 'candidate'
        group = [t for t in trials if t['candidate_id']==row['candidate_id'] and t['batch_size']==batch and t['comparison']==comparison]
        if not group:
            continue
        metrics.append(dict(candidate_id=row['candidate_id'], model_name=row['model_name'], batch_size=batch, comparison=comparison,
                            successful_repeats=len(group), eligible=len(group)==args.repeats,
                            images_per_second=statistics.median(t['images_per_second'] for t in group),
                            peak_allocated_mib=max(t['peak_allocated_mib'] for t in group),
                            peak_reserved_mib=max(t['peak_reserved_mib'] for t in group),
                            minimum_sampled_free_vram_mib=min(t['minimum_sampled_free_vram_mib'] for t in group)))
    for m in metrics:
        baseline = baselines[m['model_name']]
        for key, batch in [('baseline_speedup',baseline['batch_size']),('same_batch_speedup',m['batch_size'])]:
            ref = next((x for x in metrics if x['candidate_id']==baseline['candidate_id'] and x['batch_size']==batch and x['eligible']), None)
            m[key] = m['images_per_second']/ref['images_per_second'] if ref and m['eligible'] else None
    write_csv(out/'combined_metrics.csv', metrics)
    summary = dict(status='partial' if aborted else 'completed', queue=str(queue), candidate_count=len(rows), planned_trials=len(tasks)*args.repeats, successful_trials=len(trials), failures=failures, metrics=metrics, production_approved=False,
                   notes=['Short FP32 stability screening, not convergence validation.', 'Deterministic normalization only; no random augmentation.', 'Timing includes loading, transfer, forward, backward and update, but excludes diagnostic checks; not continuous pipeline throughput.', 'Memory peaks include diagnostic allocations.', 'Safety is sampled, not continuous.'])
    (out/'combined_validation_summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps({k:v for k,v in summary.items() if k!='metrics'}, indent=2))
    print(f'Output: {out}')
    return int(aborted)


if __name__ == '__main__':
    multiprocessing.freeze_support()
    sys.exit(main() or 0)
