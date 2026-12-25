"""Live Phase 18 reliability verification: DB disconnect under OS lock, load test, CUDA stability."""
from __future__ import annotations

import concurrent.futures
import json
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np
import psutil
import torch
from sqlalchemy import text

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.database_config import load_database_config
from configs.inference_config import InferenceConfig
from src.database.engine import create_db_engine
from src.explainability.gradcam import compute_gradcam
from src.inference.image_preprocessing import ImagePreprocessor
from src.inference.model_cache import CachedInferenceService, ModelCache
from src.orchestration.gpu_lease import CrossProcessGPULock
from src.orchestration.os_gpu_lock import OSGPULock

OUT_JSON = PROJECT_ROOT / "outputs" / "reliability" / "phase18_verification" / "phase18_report.json"
OUT_JSON.parent.mkdir(parents=True, exist_ok=True)


def test_db_disconnect_under_os_lock() -> dict[str, object]:
    """Terminate a dedicated QA PG advisory-lock backend while OSGPULock stays held."""
    admin_cfg = load_database_config(role="admin")
    app_cfg = load_database_config(role="app")
    admin_engine = create_db_engine(admin_cfg, role="admin")
    with tempfile.TemporaryDirectory() as td:
        lp = Path(td) / "gpu_fault.lock"
        os_lock = OSGPULock(lp)
        pg_lock = CrossProcessGPULock(config=app_cfg, lock_key=7_174_999)
        assert os_lock.try_acquire(owner_kind="training", owner_id="fault_qa")
        assert pg_lock.try_acquire(owner_kind="training", owner_id="fault_qa", worker_id="qa")
        try:
            backend_pid = int(pg_lock._conn.execute(text("SELECT pg_backend_pid()")).scalar_one())
            with admin_engine.connect() as conn:
                conn.execute(text("SELECT pg_terminate_backend(:pid)"), {"pid": backend_pid})
                conn.commit()
            # Competing OS lock MUST STILL BE BLOCKED despite terminated PG connection
            competitor = OSGPULock(lp)
            comp_acquired = competitor.try_acquire(owner_kind="inference", owner_id="intruder")
            return {
                "terminated_pg_backend_pid": backend_pid,
                "os_lock_survived_db_disconnect": not comp_acquired,
                "pass": not comp_acquired,
            }
        finally:
            pg_lock.release()
            os_lock.release()
            admin_engine.dispose()


def run_bounded_load_test() -> dict[str, object]:
    """Graduated concurrency load test (1, 2, 4, 8) against live GET /api/v1/health."""
    url = "http://127.0.0.1:8000/api/v1/health"
    results = {}
    for conc in (1, 2, 4, 8):
        total_reqs = conc * 6
        latencies: list[float] = []
        errors = 0

        def _hit(_: int) -> tuple[float, int]:
            t0 = time.perf_counter()
            try:
                with urllib.request.urlopen(url, timeout=10) as r:
                    _ = r.read()
                    return (time.perf_counter() - t0) * 1000.0, r.status
            except Exception:
                return (time.perf_counter() - t0) * 1000.0, 0

        t_start = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as ex:
            for dt, st in ex.map(_hit, range(total_reqs)):
                latencies.append(dt)
                if st != 200:
                    errors += 1
        elapsed = time.perf_counter() - t_start
        arr = np.asarray(latencies, dtype=np.float64)
        results[f"c{conc}"] = {
            "concurrency": conc,
            "requests": total_reqs,
            "errors": errors,
            "rps": round(total_reqs / elapsed, 2),
            "median_ms": round(float(np.median(arr)), 2),
            "p95_ms": round(float(np.percentile(arr, 95)), 2),
        }
    return results


def run_cuda_stability() -> dict[str, object]:
    """Bounded repeated CUDA inference + Grad-CAM tracking RSS, VRAM, threads, cache."""
    proc = psutil.Process()
    sample = PROJECT_ROOT / "outputs" / "inference" / "verification" / "sample_inputs" / "cifar100_test_0000.png"
    sample_bytes = sample.read_bytes()
    cfg = InferenceConfig(
        model_name="convnext_tiny",
        experiment_id="convnext_tiny_20261218T200724_6d91e57b",
        device="cuda:0",
    )
    cache = ModelCache()
    svc = CachedInferenceService(cache)
    prep = ImagePreprocessor(cfg)
    tensor, _ = prep.preprocess(sample_bytes)

    # Warmup
    svc.predict(cfg, sample_bytes, gpu_guard=lambda _c: None)
    torch.cuda.synchronize()
    rss_start = proc.memory_info().rss / (2**20)
    alloc_start = torch.cuda.memory_allocated(0) / (2**20)
    threads_start = threading.active_count()

    for _ in range(10):
        svc.predict(cfg, sample_bytes, gpu_guard=lambda _c: None)
        with cache.acquire(cfg, gpu_guard=lambda _c: None, exclusive=True) as loaded:
            _ = compute_gradcam(loaded.model, "convnext_tiny", tensor, memory_layout="contiguous")

    torch.cuda.synchronize()
    rss_end = proc.memory_info().rss / (2**20)
    alloc_end = torch.cuda.memory_allocated(0) / (2**20)
    reserved_end = torch.cuda.memory_reserved(0) / (2**20)
    threads_end = threading.active_count()
    stats = cache.stats()
    cache.clear()
    return {
        "iterations": 10,
        "rss_start_mib": round(rss_start, 2),
        "rss_end_mib": round(rss_end, 2),
        "rss_delta_mib": round(rss_end - rss_start, 2),
        "cuda_alloc_start_mib": round(alloc_start, 2),
        "cuda_alloc_end_mib": round(alloc_end, 2),
        "cuda_alloc_delta_mib": round(alloc_end - alloc_start, 2),
        "cuda_reserved_end_mib": round(reserved_end, 2),
        "threads_start": threads_start,
        "threads_end": threads_end,
        "cache_stats": stats,
        "stable": (alloc_end - alloc_start) < 20.0 and (threads_end - threads_start) <= 2,
    }


def main() -> int:
    print("[1/3] Controlled PostgreSQL disconnect while OSGPULock stays held...")
    db_fault = test_db_disconnect_under_os_lock()
    print("[2/3] Bounded API load test (c=1,2,4,8 on /api/v1/health)...")
    load = run_bounded_load_test()
    print("[3/3] Bounded CUDA inference + Grad-CAM stability check (10 iters)...")
    stab = run_cuda_stability()

    report = {
        "phase": "18_live_reliability",
        "db_disconnect_under_os_lock": db_fault,
        "api_load_test_health": load,
        "cuda_stability": stab,
        "overall_pass": bool(db_fault["pass"] and stab["stable"]),
    }
    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["overall_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
