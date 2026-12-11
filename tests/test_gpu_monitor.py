
import argparse
import csv
import json
import sys
import tempfile
import time

from pathlib import Path
from datetime import datetime, timezone

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0, str(PROJECT_ROOT / "src" / "profiling")
)

from gpu_monitor import (
    GPUMonitor,
    GPUSample,
    GPUSafetyError,
    read_gpu_sample,
    get_pytorch_memory,
    print_gpu_summary,
)


def header(title):
    print("\n" + "=" * 70)
    print(f"TITAN - {title}")
    print("=" * 70)


def synthetic_sample(
    gpu_index,
    elapsed_seconds,
    temperature=50.0,
    free_memory=2000.0,
):
    return GPUSample(
        timestamp=datetime.now(timezone.utc).isoformat(),
        elapsed_seconds=elapsed_seconds,
        temperature_c=temperature,
        gpu_utilization_pct=70.0,
        memory_utilization_pct=40.0,
        total_vram_mib=4096.0,
        used_vram_mib=4096.0 - free_memory,
        free_vram_mib=free_memory,
        power_w=20.0,
        power_limit_w=30.0,
        graphics_clock_mhz=1400.0,
        memory_clock_mhz=1500.0,
    )


def test_normal_monitoring(directory):
    header("NORMAL TELEMETRY MONITORING")

    monitor = GPUMonitor(
        output_dir=directory,
        sample_interval=0.05,
        sample_reader=synthetic_sample,
    )

    with monitor:
        time.sleep(0.25)
        monitor.check_safety()

    report = monitor.summary()

    assert report["sample_count"] >= 2
    assert not report["safety_violation"]
    assert report["temperature_c"]["maximum"] == 50.0
    assert report["power_w"]["average"] == 20.0
    assert not monitor.thread.is_alive()

    with monitor.csv_path.open(
        encoding="utf-8", newline=""
    ) as file:
        rows = list(csv.DictReader(file))

    assert len(rows) == report["sample_count"]

    saved = json.loads(
        monitor.json_path.read_text(encoding="utf-8")
    )

    assert saved["sample_count"] == len(rows)

    print("Background Sampling: PASSED")
    print("Thread Cleanup: PASSED")
    print("CSV Telemetry: PASSED")
    print("JSON Summary: PASSED")


def test_safety_violation(directory, kind):
    header(f"{kind.upper()} SAFETY PROTECTION")

    calls = 0

    def reader(gpu_index, elapsed_seconds):
        nonlocal calls
        calls += 1

        if calls == 1:
            return synthetic_sample(
                gpu_index, elapsed_seconds
            )

        if kind == "thermal":
            return synthetic_sample(
                gpu_index,
                elapsed_seconds,
                temperature=81.0,
            )

        if kind == "vram":
            return synthetic_sample(
                gpu_index,
                elapsed_seconds,
                free_memory=400.0,
            )

        raise RuntimeError(
            "Simulated NVIDIA-SMI failure."
        )

    monitor = GPUMonitor(
        output_dir=directory,
        sample_interval=0.05,
        sample_reader=reader,
    )

    try:
        with monitor:
            detected = monitor.violation_event.wait(
                timeout=2.0
            )

            assert detected
            monitor.batch_callback()

    except GPUSafetyError as error:
        print("Expected Safety Exception:", error)

    else:
        raise AssertionError(
            "Safety violation was not detected."
        )

    report = monitor.summary()

    assert report["safety_violation"]
    assert report["violation_reason"] is not None
    assert not monitor.thread.is_alive()
    assert monitor.json_path.is_file()

    expected = {
        "thermal": "Thermal threshold",
        "vram": "Insufficient free VRAM",
        "telemetry": "GPU monitoring failure",
    }

    assert expected[kind] in report["violation_reason"]

    print(f"{kind.upper()} Protection: PASSED")


def test_startup_protection(directory):
    header("STARTUP SAFETY PROTECTION")

    def reader(gpu_index, elapsed_seconds):
        return synthetic_sample(
            gpu_index,
            elapsed_seconds,
            temperature=80.0,
        )

    monitor = GPUMonitor(
        output_dir=directory,
        sample_reader=reader,
    )

    try:
        monitor.start()

    except GPUSafetyError:
        pass

    else:
        raise AssertionError(
            "Unsafe startup was permitted."
        )

    assert monitor.violation_event.is_set()
    assert monitor.thread is None
    assert monitor.json_path.is_file()

    print("Unsafe Startup Rejection: PASSED")


def test_live_gpu(seconds=10):
    header("LIVE GPU MONITORING")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable.")

    device = torch.device("cuda:0")

    torch.cuda.init()
    torch.cuda.set_device(device)

    initial = read_gpu_sample()

    print("GPU:", torch.cuda.get_device_name(0))
    print("Initial Temperature:", initial.temperature_c)
    print("Initial Free VRAM:", initial.free_vram_mib)

    output = (
        PROJECT_ROOT
        / "outputs"
        / "training"
        / "telemetry_tests"
    )

    monitor = GPUMonitor(
        output_dir=output,
        sample_interval=1.0,
        thermal_limit_c=80.0,
        min_free_vram_mib=512.0,
    )

    iterations = 0

    with monitor:
        a = torch.randn(
            2048, 2048, device=device
        )

        b = torch.randn(
            2048, 2048, device=device
        )

        result = torch.empty_like(a)

        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

        start = time.perf_counter()

        while time.perf_counter() - start < seconds:
            monitor.check_safety()

            torch.mm(a, b, out=result)
            torch.cuda.synchronize(device)

            iterations += 1

        monitor.check_safety()

        memory = get_pytorch_memory(device)

        assert torch.isfinite(result).all().item()

        del a, b, result

        torch.cuda.empty_cache()

    report = monitor.summary()

    assert iterations > 0
    assert report["sample_count"] >= 2
    assert not report["safety_violation"]

    print_gpu_summary(report)

    print("\nMatrix Multiplications:", iterations)
    print(
        "Peak PyTorch Allocated VRAM:",
        memory["peak_allocated_mib"],
        "MiB",
    )

    print("Telemetry CSV:", monitor.csv_path)
    print("Telemetry JSON:", monitor.json_path)

    print("Live GPU Monitoring: PASSED")
    print("Real CUDA Workload: PASSED")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--seconds",
        type=int,
        default=10,
    )

    parser.add_argument(
        "--synthetic-only",
        action="store_true",
    )

    args = parser.parse_args()

    if not 5 <= args.seconds <= 60:
        parser.error(
            "Test duration must be between 5 and 60 seconds."
        )

    header("GPU MONITORING VALIDATION")

    with tempfile.TemporaryDirectory(
        prefix="titan_gpu_monitor_"
    ) as directory:

        test_normal_monitoring(directory)
        test_safety_violation(directory, "thermal")
        test_safety_violation(directory, "vram")
        test_safety_violation(directory, "telemetry")
        test_startup_protection(directory)

    if not args.synthetic_only:
        test_live_gpu(args.seconds)

    header("FINAL SUMMARY")

    print("Background Telemetry: PASSED")
    print("Thermal Protection: PASSED")
    print("VRAM Protection: PASSED")
    print("Telemetry Failure Protection: PASSED")
    print("Startup Safety: PASSED")
    print("Report Generation: PASSED")

    if not args.synthetic_only:
        print("Live GPU Monitoring: PASSED")
    else:
        print("Live GPU Monitoring: NOT TESTED")

    print("\nTITAN - GPU MONITORING COMPLETED")


if __name__ == "__main__":
    main()
