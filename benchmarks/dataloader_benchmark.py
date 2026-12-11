
# ============================================================
# PROJECT TITAN
# DataLoader Performance Benchmarking Engine
# Phase 6.2 - CPU Pipeline and CUDA Transfer Benchmarking
# ============================================================

import csv
import gc
import json
import sys
import time
import argparse

from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import psutil
import torch

from torch.utils.data import DataLoader


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_MODULE_PATH = (
    PROJECT_ROOT / "src" / "datasets"
)

sys.path.insert(0, str(DATASET_MODULE_PATH))

from cifar100_dataset import build_datasets


OUTPUT_PATH = (
    PROJECT_ROOT / "outputs" / "benchmarks"
)

RANDOM_SEED = 42

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

WORKER_CONFIGURATIONS = [0, 2, 4]

BATCH_SIZE_CONFIGURATIONS = [16, 32, 64, 128]

WARMUP_BATCHES = 10
BENCHMARK_BATCHES = 100

TRANSFER_ITERATIONS = 100


# ============================================================
# 2. SYSTEM MEMORY MONITORING
# ============================================================

def get_process_memory():

    process = psutil.Process()

    parent_memory = process.memory_info().rss

    children_memory = 0
    active_children = 0

    for child in process.children(recursive=True):

        try:

            children_memory += child.memory_info().rss

            active_children += 1

        except (
            psutil.NoSuchProcess,
            psutil.AccessDenied
        ):

            continue

    return {
        "parent_mib": parent_memory / 1024**2,
        "children_mib": children_memory / 1024**2,
        "total_mib": (
            parent_memory + children_memory
        ) / 1024**2,
        "child_processes": active_children
    }


# ============================================================
# 3. SYSTEM INFORMATION
# ============================================================

def print_system_information():

    print("=" * 70)
    print("TITAN - DATALOADER BENCHMARKING ENGINE")
    print("=" * 70)

    print("PyTorch Version:", torch.__version__)

    print("Physical CPU Cores:", psutil.cpu_count(
        logical=False
    ))

    print("Logical CPU Cores:", psutil.cpu_count(
        logical=True
    ))

    print(
        "System RAM:",
        f"{psutil.virtual_memory().total / 1024**3:.2f} GiB"
    )

    print("CUDA Available:", torch.cuda.is_available())

    if DEVICE.type == "cuda":

        print("GPU:", torch.cuda.get_device_name(0))

    print("Selected Device:", DEVICE)


# ============================================================
# 4. BENCHMARK DATALOADER CONSTRUCTION
# ============================================================

def create_benchmark_loader(
    dataset,
    batch_size,
    num_workers,
    pin_memory
):

    generator = torch.Generator()

    generator.manual_seed(RANDOM_SEED)

    options = {
        "dataset": dataset,
        "batch_size": batch_size,
        "shuffle": True,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
        "persistent_workers": False,
        "drop_last": True,
        "generator": generator
    }

    if num_workers > 0:

        options["prefetch_factor"] = 2

    return DataLoader(**options)


# ============================================================
# 5. SINGLE DATALOADER BENCHMARK
# ============================================================

def benchmark_dataloader(
    dataset,
    batch_size,
    num_workers,
    pin_memory,
    warmup_batches=WARMUP_BATCHES,
    benchmark_batches=BENCHMARK_BATCHES
):

    print("\n" + "-" * 70)

    print(
        f"Batch Size: {batch_size} | "
        f"Workers: {num_workers} | "
        f"Pinned: {pin_memory}"
    )

    memory_before = get_process_memory()

    loader = create_benchmark_loader(
        dataset,
        batch_size,
        num_workers,
        pin_memory
    )

    iterator = None

    try:

        # Measure initialization and first-batch latency.

        startup_start = time.perf_counter()

        iterator = iter(loader)

        first_batch = next(iterator)

        startup_seconds = (
            time.perf_counter() - startup_start
        )

        pinned_actual = first_batch[
            "image"
        ].is_pinned()

        del first_batch

        # Warm up workers and prefetch queues.

        for _ in range(warmup_batches):

            batch = next(iterator)

            del batch

        memory_warm = get_process_memory()

        latencies = []

        total_images = 0

        benchmark_start = time.perf_counter()

        for _ in range(benchmark_batches):

            batch_start = time.perf_counter()

            batch = next(iterator)

            batch_elapsed = (
                time.perf_counter() - batch_start
            )

            latencies.append(
                batch_elapsed * 1000
            )

            total_images += len(batch["image"])

            del batch

        total_seconds = (
            time.perf_counter() - benchmark_start
        )

        memory_after = get_process_memory()

        latencies = np.asarray(
            latencies,
            dtype=np.float64
        )

        throughput = total_images / total_seconds

        result = {
            "batch_size": batch_size,
            "num_workers": num_workers,
            "pin_memory": pin_memory,
            "actual_pinned_memory": pinned_actual,
            "benchmark_batches": benchmark_batches,
            "total_images": total_images,
            "startup_seconds": startup_seconds,
            "total_seconds": total_seconds,
            "images_per_second": throughput,
            "mean_batch_latency_ms": float(
                latencies.mean()
            ),
            "median_batch_latency_ms": float(
                np.median(latencies)
            ),
            "p95_batch_latency_ms": float(
                np.percentile(latencies, 95)
            ),
            "min_batch_latency_ms": float(
                latencies.min()
            ),
            "max_batch_latency_ms": float(
                latencies.max()
            ),
            "ram_before_mib": memory_before[
                "total_mib"
            ],
            "ram_warm_mib": memory_warm[
                "total_mib"
            ],
            "ram_after_mib": memory_after[
                "total_mib"
            ],
            "worker_ram_mib": memory_after[
                "children_mib"
            ]
        }

        print(
            f"Startup Time: "
            f"{startup_seconds:.4f} seconds"
        )

        print(
            f"Images Per Second: "
            f"{throughput:.2f}"
        )

        print(
            f"Mean Batch Latency: "
            f"{latencies.mean():.4f} ms"
        )

        print(
            f"P95 Batch Latency: "
            f"{np.percentile(latencies, 95):.4f} ms"
        )

        print(
            f"Process Tree RAM: "
            f"{memory_after['total_mib']:.2f} MiB"
        )

        print(
            f"Child Process RAM: "
            f"{memory_after['children_mib']:.2f} MiB"
        )

        print("Actual Pinned Memory:", pinned_actual)

        return result

    finally:

        # Release the iterator and its worker processes.

        del iterator
        del loader

        gc.collect()


# ============================================================
# 6. WORKER CONFIGURATION BENCHMARK
# ============================================================

def benchmark_worker_configurations(dataset):

    print("\n" + "=" * 70)
    print("TITAN - WORKER CONFIGURATION BENCHMARK")
    print("=" * 70)

    results = []

    for workers in WORKER_CONFIGURATIONS:

        result = benchmark_dataloader(
            dataset=dataset,
            batch_size=16,
            num_workers=workers,
            pin_memory=DEVICE.type == "cuda"
        )

        results.append(result)

    return results


# ============================================================
# 7. BATCH SIZE BENCHMARK
# ============================================================

def benchmark_batch_sizes(
    dataset,
    best_workers
):

    print("\n" + "=" * 70)
    print("TITAN - BATCH SIZE BENCHMARK")
    print("=" * 70)

    results = []

    for batch_size in BATCH_SIZE_CONFIGURATIONS:

        result = benchmark_dataloader(
            dataset=dataset,
            batch_size=batch_size,
            num_workers=best_workers,
            pin_memory=DEVICE.type == "cuda"
        )

        results.append(result)

    return results


# ============================================================
# 8. PINNED MEMORY DATALOADER COMPARISON
# ============================================================

def benchmark_pinned_memory(
    dataset,
    batch_size,
    num_workers
):

    print("\n" + "=" * 70)
    print("TITAN - PINNED MEMORY COMPARISON")
    print("=" * 70)

    if DEVICE.type != "cuda":

        print("CUDA unavailable. Skipping.")

        return []

    results = []

    for pinned in [False, True]:

        result = benchmark_dataloader(
            dataset=dataset,
            batch_size=batch_size,
            num_workers=num_workers,
            pin_memory=pinned
        )

        results.append(result)

    return results


# ============================================================
# 9. CUDA HOST-TO-DEVICE TRANSFER BENCHMARK
# ============================================================

def benchmark_cuda_transfer(
    batch_size,
    image_size=32
):

    print("\n" + "=" * 70)
    print("TITAN - CUDA TRANSFER BENCHMARK")
    print("=" * 70)

    if DEVICE.type != "cuda":

        print("CUDA unavailable. Skipping.")

        return []

    shape = (
        batch_size,
        3,
        image_size,
        image_size
    )

    pageable_tensor = torch.rand(
        shape,
        dtype=torch.float32
    )

    pinned_tensor = pageable_tensor.pin_memory()

    gpu_tensor = torch.empty(
        shape,
        dtype=torch.float32,
        device=DEVICE
    )

    transfer_bytes = (
        pageable_tensor.numel()
        * pageable_tensor.element_size()
    )

    configurations = [
        ("pageable_blocking", pageable_tensor, False),
        ("pinned_blocking", pinned_tensor, False),
        ("pinned_nonblocking", pinned_tensor, True)
    ]

    results = []

    for name, source, non_blocking in configurations:

        for _ in range(10):

            gpu_tensor.copy_(
                source,
                non_blocking=non_blocking
            )

        torch.cuda.synchronize()

        latencies = []

        for _ in range(TRANSFER_ITERATIONS):

            start = time.perf_counter()

            gpu_tensor.copy_(
                source,
                non_blocking=non_blocking
            )

            torch.cuda.synchronize()

            elapsed = time.perf_counter() - start

            latencies.append(elapsed)

        mean_seconds = float(np.mean(latencies))

        bandwidth_gbps = (
            transfer_bytes / mean_seconds / 1e9
        )

        if not torch.equal(
            gpu_tensor.cpu(),
            source
        ):

            raise RuntimeError(
                "CUDA transfer integrity check failed."
            )

        result = {
            "configuration": name,
            "batch_size": batch_size,
            "image_size": image_size,
            "transfer_bytes": transfer_bytes,
            "iterations": TRANSFER_ITERATIONS,
            "mean_latency_ms": mean_seconds * 1000,
            "p95_latency_ms": float(
                np.percentile(latencies, 95) * 1000
            ),
            "effective_bandwidth_gbps": bandwidth_gbps,
            "integrity_verified": True
        }

        results.append(result)

        print("\nConfiguration:", name)

        print(
            f"Mean Transfer Latency: "
            f"{mean_seconds * 1000:.6f} ms"
        )

        print(
            f"Effective Bandwidth: "
            f"{bandwidth_gbps:.4f} GB/s"
        )

        print("Transfer Integrity: PASSED")

    del gpu_tensor
    del pageable_tensor
    del pinned_tensor

    return results


# ============================================================
# 10. PERFORMANCE SUMMARY
# ============================================================

def print_benchmark_summary(
    title,
    results
):

    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)

    print(
        f"{'Batch':>7}"
        f"{'Workers':>9}"
        f"{'Pinned':>9}"
        f"{'Images/s':>12}"
        f"{'Mean ms':>12}"
        f"{'P95 ms':>12}"
    )

    print("-" * 70)

    for result in results:

        print(
            f"{result['batch_size']:>7}"
            f"{result['num_workers']:>9}"
            f"{str(result['pin_memory']):>9}"
            f"{result['images_per_second']:>12.2f}"
            f"{result['mean_batch_latency_ms']:>12.4f}"
            f"{result['p95_batch_latency_ms']:>12.4f}"
        )


# ============================================================
# 11. EXPORT BENCHMARK REPORTS
# ============================================================

def export_benchmark_reports(
    worker_results,
    batch_results,
    pinned_results,
    transfer_results,
    best_workers,
    best_batch_size
):

    OUTPUT_PATH.mkdir(
        parents=True,
        exist_ok=True
    )

    timestamp = datetime.now(
        timezone.utc
    ).strftime("%Y%m%dT%H%M%S_%fZ")

    report = {
        "project": "TITAN",
        "benchmark": "DataLoader Performance",
        "timestamp_utc": timestamp,
        "device": str(DEVICE),
        "pytorch_version": str(torch.__version__),
        "logical_cpu_cores": psutil.cpu_count(),
        "best_measured_workers": best_workers,
        "best_measured_batch_size": best_batch_size,
        "worker_benchmarks": worker_results,
        "batch_size_benchmarks": batch_results,
        "pinned_memory_benchmarks": pinned_results,
        "cuda_transfer_benchmarks": transfer_results
    }

    json_path = (
        OUTPUT_PATH
        / f"dataloader_{timestamp}.json"
    )

    with json_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(report, file, indent=4)

    csv_path = (
        OUTPUT_PATH
        / f"dataloader_{timestamp}.csv"
    )

    rows = []

    for category, results in [
        ("workers", worker_results),
        ("batch_size", batch_results),
        ("pinned_memory", pinned_results)
    ]:

        for result in results:

            rows.append({
                "benchmark_category": category,
                **result
            })

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()

        writer.writerows(rows)

    print("\nJSON Report:", json_path)
    print("CSV Report:", csv_path)


# ============================================================
# 12. MAIN EXECUTION PIPELINE
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--quick",
        action="store_true",
        help="Test only 0 and 2 workers at batch size 16."
    )

    args = parser.parse_args()

    torch.manual_seed(RANDOM_SEED)

    print_system_information()

    train_dataset, validation_dataset, test_dataset = (
        build_datasets(image_size=32)
    )

    del validation_dataset
    del test_dataset

    gc.collect()

    if args.quick:

        worker_results = []

        for workers in [0, 2]:

            result = benchmark_dataloader(
                dataset=train_dataset,
                batch_size=16,
                num_workers=workers,
                pin_memory=DEVICE.type == "cuda",
                warmup_batches=5,
                benchmark_batches=30
            )

            worker_results.append(result)

        batch_results = []

    else:

        worker_results = (
            benchmark_worker_configurations(
                train_dataset
            )
        )

    best_worker_result = max(
        worker_results,
        key=lambda result: result[
            "images_per_second"
        ]
    )

    best_workers = best_worker_result[
        "num_workers"
    ]

    if not args.quick:

        batch_results = benchmark_batch_sizes(
            train_dataset,
            best_workers
        )

    if batch_results:

        best_batch_result = max(
            batch_results,
            key=lambda result: result[
                "images_per_second"
            ]
        )

        best_batch_size = best_batch_result[
            "batch_size"
        ]

    else:

        best_batch_size = 16

    pinned_results = benchmark_pinned_memory(
        train_dataset,
        best_batch_size,
        best_workers
    )

    transfer_results = benchmark_cuda_transfer(
        best_batch_size
    )

    print_benchmark_summary(
        "TITAN - WORKER BENCHMARK SUMMARY",
        worker_results
    )

    if batch_results:

        print_benchmark_summary(
            "TITAN - BATCH SIZE BENCHMARK SUMMARY",
            batch_results
        )

    if pinned_results:

        print_benchmark_summary(
            "TITAN - PINNED MEMORY SUMMARY",
            pinned_results
        )

    print("\n" + "=" * 70)
    print("TITAN - BEST MEASURED CONFIGURATION")
    print("=" * 70)

    print("Best Worker Count:", best_workers)
    print("Best DataLoader Batch Size:", best_batch_size)

    print(
        "Note: These results measure the data pipeline, "
        "not complete model training performance."
    )

    export_benchmark_reports(
        worker_results,
        batch_results,
        pinned_results,
        transfer_results,
        best_workers,
        best_batch_size
    )

    print("\n" + "=" * 70)
    print("TITAN - DATALOADER BENCHMARK COMPLETED")
    print("=" * 70)


if __name__ == "__main__":

    torch.multiprocessing.freeze_support()

    main()
