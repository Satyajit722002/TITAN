
# ============================================================
# PROJECT TITAN
# Phase 8.11 - Swin GPU Benchmarking and VRAM Optimization
# ============================================================

import argparse
import csv
import gc
import json
import math
import statistics
import subprocess
import sys
import time
import threading

from pathlib import Path
from dataclasses import dataclass, asdict
from datetime import datetime, timezone

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src" / "models"))

from swin import swin_tiny

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "benchmarks"

SEED = 42
MIB = 1024 ** 2
DEVICE = torch.device("cuda:0")

THERMAL_LIMIT = 80.0
MIN_FREE_VRAM = 512.0

BATCH_SIZES = [1, 2, 4, 8, 16, 24, 32]


# ============================================================
# 1. BENCHMARK CONFIGURATION
# ============================================================

@dataclass(frozen=True)
class BenchmarkConfig:
    mode: str = "training"
    batch_size: int = 2
    precision: str = "fp32"
    checkpointing: bool = False
    accumulation_steps: int = 1

    @property
    def effective_batch_size(self):
        return self.batch_size * self.accumulation_steps

    @property
    def name(self):
        return (
            f"{self.mode}_{self.precision}"
            f"_batch_{self.batch_size}"
            f"_checkpoint_{int(self.checkpointing)}"
            f"_accum_{self.accumulation_steps}"
        )


class ThermalLimitError(RuntimeError):
    pass


class TelemetryError(RuntimeError):
    pass


def print_header(title):
    print("\n" + "=" * 80)
    print(f"TITAN - {title}")
    print("=" * 80)


def cleanup():
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(0)


# ============================================================
# 2. NVIDIA GPU TELEMETRY
# ============================================================

def read_gpu_telemetry():
    fields = [
        "temperature.gpu",
        "utilization.gpu",
        "memory.used",
        "memory.free",
        "power.draw",
        "clocks.sm",
        "clocks.mem"
    ]

    command = [
        "nvidia-smi",
        "-i", "0",
        "--query-gpu=" + ",".join(fields),
        "--format=csv,noheader,nounits"
    ]

    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            check=True,
            timeout=5
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise TelemetryError(str(error)) from error

    values = result.stdout.strip().splitlines()[0].split(",")

    if len(values) != len(fields):
        raise TelemetryError("Unexpected NVIDIA telemetry output.")

    def parse(value):
        try:
            return float(value.strip())
        except ValueError:
            return None

    data = dict(zip(fields, map(parse, values)))

    if data["temperature.gpu"] is None:
        raise TelemetryError("GPU temperature unavailable.")

    if data["memory.free"] is None:
        raise TelemetryError("GPU memory telemetry unavailable.")

    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "temperature_c": data["temperature.gpu"],
        "utilization_percent": data["utilization.gpu"],
        "used_vram_mib": data["memory.used"],
        "free_vram_mib": data["memory.free"],
        "power_w": data["power.draw"],
        "sm_clock_mhz": data["clocks.sm"],
        "memory_clock_mhz": data["clocks.mem"]
    }


class GPUMonitor:
    def __init__(self, interval=0.5):
        self.interval = interval
        self.samples = []
        self.stop_event = threading.Event()
        self.thread = None
        self.error = None

    def sample(self):
        data = read_gpu_telemetry()
        self.samples.append(data)

        if data["temperature_c"] >= THERMAL_LIMIT:
            raise ThermalLimitError(
                f"GPU temperature reached "
                f"{data['temperature_c']} C."
            )

    def worker(self):
        while not self.stop_event.wait(self.interval):
            try:
                self.sample()
            except Exception as error:
                self.error = error
                self.stop_event.set()
                break

    def start(self):
        self.sample()

        self.thread = threading.Thread(
            target=self.worker,
            daemon=True
        )
        self.thread.start()

    def check(self):
        if self.error is not None:
            raise self.error

    def stop(self):
        self.stop_event.set()

        if self.thread is not None:
            self.thread.join()

    def summary(self):
        def values(key):
            return [
                row[key] for row in self.samples
                if row[key] is not None
            ]

        def mean(key):
            data = values(key)
            return statistics.mean(data) if data else None

        def maximum(key):
            data = values(key)
            return max(data) if data else None

        def minimum(key):
            data = values(key)
            return min(data) if data else None

        return {
            "telemetry_samples": len(self.samples),
            "average_temperature_c": mean("temperature_c"),
            "peak_temperature_c": maximum("temperature_c"),
            "average_utilization_percent": mean("utilization_percent"),
            "peak_utilization_percent": maximum("utilization_percent"),
            "average_power_w": mean("power_w"),
            "peak_power_w": maximum("power_w"),
            "minimum_free_vram_mib": minimum("free_vram_mib"),
            "peak_device_used_vram_mib": maximum("used_vram_mib"),
            "average_sm_clock_mhz": mean("sm_clock_mhz")
        }


# ============================================================
# 3. ACTIVATION CHECKPOINTING
# ============================================================

class CheckpointedSwin(nn.Module):
    def __init__(self, model, enabled=False):
        super().__init__()
        self.model = model
        self.enabled = enabled

    def forward(self, images):
        backbone = self.model.backbone

        x, resolution = backbone.patch_embedding(images)
        x = backbone.position_dropout(x)

        for stage in backbone.stages:
            for block in stage.blocks:
                if self.enabled and self.training:
                    x = checkpoint(
                        block,
                        x,
                        resolution,
                        use_reentrant=False,
                        preserve_rng_state=True
                    )
                else:
                    x = block(x, resolution)

            if stage.downsample is not None:
                x, resolution = stage.downsample(
                    x, resolution
                )

        x = self.model.norm(x)
        x = x.mean(dim=1)

        return self.model.head(x)


def validate_checkpoint_wrapper():
    print_header("CHECKPOINT WRAPPER VALIDATION")

    model = swin_tiny(drop_path_rate=0.0).to(DEVICE)
    wrapped = CheckpointedSwin(model, enabled=True)

    model.eval()
    wrapped.eval()

    images = torch.randn(2, 3, 32, 32, device=DEVICE)

    with torch.inference_mode():
        expected = model(images)
        actual = wrapped(images)

    torch.testing.assert_close(
        actual, expected, rtol=1e-5, atol=1e-6
    )

    wrapped.train()

    wrapped.enabled = False
    wrapped.zero_grad(set_to_none=True)
    reference = wrapped(images)
    reference.square().mean().backward()

    reference_grads = {
        name: parameter.grad.detach().clone()
        for name, parameter in wrapped.named_parameters()
    }

    wrapped.enabled = True
    wrapped.zero_grad(set_to_none=True)
    actual = wrapped(images)
    actual.square().mean().backward()

    torch.testing.assert_close(
        actual, reference, rtol=1e-5, atol=1e-6
    )

    for name, parameter in wrapped.named_parameters():
        torch.testing.assert_close(
            parameter.grad,
            reference_grads[name],
            rtol=1e-4,
            atol=1e-6
        )

    print("Forward Equivalence: PASSED")
    print("Gradient Equivalence: PASSED")

    del reference_grads, wrapped, model
    del images, reference, actual, expected

    cleanup()


# ============================================================
# 4. BENCHMARK ENGINE
# ============================================================

def percentile(data, fraction):
    ordered = sorted(data)
    index = (len(ordered) - 1) * fraction

    lower = math.floor(index)
    upper = math.ceil(index)

    return (
        ordered[lower]
        + (ordered[upper] - ordered[lower])
        * (index - lower)
    )


def benchmark(config, warmup=5, iterations=20):
    print_header(config.name.upper())

    cleanup()
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    monitor = GPUMonitor()

    model = None
    optimizer = None
    images = None
    labels = None
    scaler = None
    run_iteration = None

    latencies = []
    losses = []
    skipped_updates = 0
    amp_enabled = config.precision == "amp"

    result = {
        **asdict(config),
        "name": config.name,
        "effective_batch_size": config.effective_batch_size,
        "status": "failed"
    }

    try:
        monitor.start()

        free, _ = torch.cuda.mem_get_info(0)

        if free / MIB < MIN_FREE_VRAM:
            raise RuntimeError("Insufficient initial VRAM headroom.")

        base_model = swin_tiny().to(DEVICE)

        model = CheckpointedSwin(
            base_model,
            enabled=config.checkpointing
        )

        del base_model

        images = torch.randn(
            config.batch_size,
            3, 32, 32,
            device=DEVICE
        )

        labels = torch.randint(
            0, 100,
            (config.batch_size,),
            device=DEVICE
        )

        if config.mode == "training":
            model.train()

            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=1e-4,
                weight_decay=0.05,
                foreach=False
            )

            scaler = torch.amp.GradScaler(
                "cuda",
                enabled=amp_enabled
            )
        else:
            model.eval()

        def run_iteration():
            if config.mode == "inference":
                with torch.inference_mode():
                    with torch.autocast(
                        device_type="cuda",
                        dtype=torch.float16,
                        enabled=amp_enabled
                    ):
                        logits = model(images)

                return logits, False

            optimizer.zero_grad(set_to_none=True)

            total_loss = torch.zeros(
                (), device=DEVICE
            )

            for _ in range(config.accumulation_steps):
                with torch.autocast(
                    device_type="cuda",
                    dtype=torch.float16,
                    enabled=amp_enabled
                ):
                    logits = model(images)

                    loss = nn.functional.cross_entropy(
                        logits, labels
                    )

                    scaled_loss = (
                        loss / config.accumulation_steps
                    )

                scaler.scale(scaled_loss).backward()
                total_loss += scaled_loss.detach()

            previous_scale = scaler.get_scale()

            scaler.step(optimizer)
            scaler.update()

            skipped = scaler.get_scale() < previous_scale

            return total_loss, skipped

        # Warmup initializes CUDA kernels and AdamW states.
        for _ in range(warmup):
            monitor.check()

            output, _ = run_iteration()

            if not torch.isfinite(output).all().item():
                raise RuntimeError("Non-finite warmup output.")

        torch.cuda.synchronize(0)
        torch.cuda.reset_peak_memory_stats(0)

        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)

        wall_start = time.perf_counter()

        for _ in range(iterations):
            monitor.check()

            start_event.record()

            output, skipped = run_iteration()

            end_event.record()
            end_event.synchronize()

            latency = start_event.elapsed_time(end_event)

            latencies.append(latency)

            if not torch.isfinite(output).all().item():
                raise RuntimeError("Non-finite benchmark output.")

            if config.mode == "training":
                losses.append(output.item())
                skipped_updates += int(skipped)

        wall_seconds = time.perf_counter() - wall_start

        monitor.stop()
        monitor.check()
        monitor.sample()

        total_images = (
            config.effective_batch_size * iterations
        )

        total_gpu_seconds = sum(latencies) / 1000

        memory_free, memory_total = torch.cuda.mem_get_info(0)

        telemetry = monitor.summary()

        peak_allocated = (
            torch.cuda.max_memory_allocated(0) / MIB
        )

        peak_reserved = (
            torch.cuda.max_memory_reserved(0) / MIB
        )

        headroom = min(
            telemetry["minimum_free_vram_mib"],
            memory_free / MIB
        )

        result.update({
            "status": "passed",
            "warmup_iterations": warmup,
            "measured_iterations": iterations,
            "total_images": total_images,
            "mean_latency_ms": statistics.mean(latencies),
            "median_latency_ms": statistics.median(latencies),
            "p95_latency_ms": percentile(latencies, 0.95),
            "min_latency_ms": min(latencies),
            "max_latency_ms": max(latencies),
            "gpu_images_per_second": total_images / total_gpu_seconds,
            "wall_images_per_second": total_images / wall_seconds,
            "wall_seconds": wall_seconds,
            "peak_allocated_mib": peak_allocated,
            "peak_reserved_mib": peak_reserved,
            "total_vram_mib": memory_total / MIB,
            "sampled_vram_headroom_mib": headroom,
            "skipped_optimizer_updates": skipped_updates,
            "mean_synthetic_loss": (
                statistics.mean(losses) if losses else None
            ),
            "eligible": (
                headroom >= MIN_FREE_VRAM
                and skipped_updates == 0
            ),
            **telemetry
        })

        print(
            f"Mean Latency: "
            f"{result['mean_latency_ms']:.4f} ms"
        )
        print(
            f"GPU Throughput: "
            f"{result['gpu_images_per_second']:.2f} images/s"
        )
        print(
            f"Wall Throughput: "
            f"{result['wall_images_per_second']:.2f} images/s"
        )
        print(f"Peak Allocated VRAM: {peak_allocated:.2f} MiB")
        print(f"Peak Reserved VRAM: {peak_reserved:.2f} MiB")
        print(f"Sampled VRAM Headroom: {headroom:.2f} MiB")
        print(
            f"Peak Temperature: "
            f"{telemetry['peak_temperature_c']} C"
        )
        print(f"Skipped Optimizer Updates: {skipped_updates}")
        print(f"Recommendation Eligible: {result['eligible']}")
        print("Benchmark: PASSED")

    except torch.cuda.OutOfMemoryError as error:
        result.update({
            "status": "oom",
            "eligible": False,
            "error": str(error)
        })

        print("Benchmark: OUT OF MEMORY")

    except (ThermalLimitError, TelemetryError) as error:
        result.update({
            "status": "safety_stop",
            "eligible": False,
            "error": str(error)
        })

        print("Benchmark: SAFETY STOP")
        print(error)

    except RuntimeError as error:
        result.update({
            "status": "failed",
            "eligible": False,
            "error": str(error)
        })

        print("Benchmark: FAILED")
        print(error)

    finally:
        monitor.stop()

        result["telemetry"] = list(monitor.samples)

        del run_iteration
        del optimizer, scaler, model, images, labels

        cleanup()

    return result


# ============================================================
# 5. BENCHMARK SEARCH
# ============================================================

def select_best(results):
    eligible = [
        row for row in results
        if row.get("status") == "passed"
        and row.get("eligible", False)
    ]

    if not eligible:
        return None

    return max(
        eligible,
        key=lambda row: row["wall_images_per_second"]
    )


def benchmark_batch_sizes(
    mode, batch_sizes, warmup, iterations, results
):
    local_results = []

    for batch_size in batch_sizes:
        config = BenchmarkConfig(
            mode=mode,
            batch_size=batch_size
        )

        row = benchmark(config, warmup, iterations)

        results.append(row)
        local_results.append(row)

        if row["status"] == "safety_stop":
            break

        if row["status"] != "passed":
            break

        if not row.get("eligible", False):
            break

    return local_results


def benchmark_strategies(
    batch_size, warmup, iterations, results
):
    configurations = [
        BenchmarkConfig(
            batch_size=batch_size,
            precision="fp32",
            checkpointing=False
        ),
        BenchmarkConfig(
            batch_size=batch_size,
            precision="amp",
            checkpointing=False
        ),
        BenchmarkConfig(
            batch_size=batch_size,
            precision="fp32",
            checkpointing=True
        ),
        BenchmarkConfig(
            batch_size=batch_size,
            precision="amp",
            checkpointing=True
        )
    ]

    local_results = []

    for config in configurations:
        row = benchmark(config, warmup, iterations)

        results.append(row)
        local_results.append(row)

        if row["status"] == "safety_stop":
            break

    return local_results


def benchmark_accumulation(
    effective_batch, warmup, iterations, results
):
    local_results = []

    for steps in (1, 2, 4):
        if effective_batch % steps != 0:
            continue

        physical_batch = effective_batch // steps

        if physical_batch < 1:
            continue

        config = BenchmarkConfig(
            batch_size=physical_batch,
            accumulation_steps=steps
        )

        row = benchmark(config, warmup, iterations)

        results.append(row)
        local_results.append(row)

        if row["status"] == "safety_stop":
            break

    return local_results


def safety_stopped(results):
    return any(
        row["status"] == "safety_stop"
        for row in results
    )


# ============================================================
# 6. SUMMARY AND REPORT EXPORT
# ============================================================

def print_summary(results):
    print_header("BENCHMARK SUMMARY")

    print(
        f"{'Mode':<11}"
        f"{'Batch':>6}"
        f"{'Prec':>7}"
        f"{'CKPT':>7}"
        f"{'Accum':>7}"
        f"{'Img/s':>10}"
        f"{'VRAM MiB':>12}"
        f"{'Status':>14}"
    )

    print("-" * 74)

    for row in results:
        throughput = row.get("wall_images_per_second", 0)
        memory = row.get("peak_allocated_mib", 0)

        print(
            f"{row['mode']:<11}"
            f"{row['batch_size']:>6}"
            f"{row['precision']:>7}"
            f"{str(row['checkpointing']):>7}"
            f"{row['accumulation_steps']:>7}"
            f"{throughput:>10.2f}"
            f"{memory:>12.2f}"
            f"{row['status']:>14}"
        )


def export_reports(results, recommendations, args):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S_%fZ"
    )

    prefix = OUTPUT_DIR / f"swin_gpu_{timestamp}"

    report = {
        "architecture": "Swin Transformer Tiny",
        "dataset_configuration": "CIFAR-100",
        "benchmark_type": "synthetic_gpu_benchmark",
        "pytorch_version": str(torch.__version__),
        "gpu": torch.cuda.get_device_name(0),
        "thermal_limit_c": THERMAL_LIMIT,
        "minimum_sampled_vram_headroom_mib": MIN_FREE_VRAM,
        "arguments": vars(args),
        "results": results,
        "recommendations": recommendations,
        "safety_stopped": safety_stopped(results)
    }

    json_path = Path(f"{prefix}.json")

    with json_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    rows = [
        {
            key: value
            for key, value in row.items()
            if key != "telemetry"
        }
        for row in results
    ]

    fields = list(dict.fromkeys(
        key for row in rows for key in row
    ))

    csv_path = Path(f"{prefix}.csv")

    with csv_path.open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    telemetry_rows = []

    for row in results:
        for sample in row.get("telemetry", []):
            telemetry_rows.append({
                "configuration": row["name"],
                **sample
            })

    telemetry_path = Path(f"{prefix}_telemetry.csv")

    if telemetry_rows:
        with telemetry_path.open(
            "w", newline="", encoding="utf-8"
        ) as file:
            writer = csv.DictWriter(
                file,
                fieldnames=list(telemetry_rows[0])
            )
            writer.writeheader()
            writer.writerows(telemetry_rows)

    print_header("REPORT EXPORT")
    print("JSON:", json_path)
    print("CSV:", csv_path)

    if telemetry_rows:
        print("Telemetry CSV:", telemetry_path)


# ============================================================
# 7. MAIN EXECUTION
# ============================================================

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--max-batch", type=int, default=32)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=20)

    args = parser.parse_args()

    if min(args.max_batch, args.warmup, args.iterations) <= 0:
        parser.error("All numeric arguments must be positive.")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this benchmark.")

    torch.cuda.init()
    torch.cuda.set_device(0)

    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    warmup_tensor = torch.zeros(1, device=DEVICE)
    torch.cuda.synchronize(0)
    del warmup_tensor

    cleanup()

    initial = read_gpu_telemetry()

    if initial["temperature_c"] >= THERMAL_LIMIT:
        raise ThermalLimitError("Initial GPU temperature too high.")

    if initial["free_vram_mib"] < MIN_FREE_VRAM:
        raise RuntimeError("Insufficient initial VRAM.")

    print_header("SWIN GPU BENCHMARKING ENGINE")
    print("GPU:", torch.cuda.get_device_name(0))
    print("PyTorch:", torch.__version__)
    print("Initial Telemetry:", initial)

    validate_checkpoint_wrapper()

    warmup = args.warmup
    iterations = args.iterations

    batch_sizes = [
        size for size in BATCH_SIZES
        if size <= args.max_batch
    ]

    if args.quick:
        batch_sizes = [
            size for size in batch_sizes
            if size <= 4
        ]

        warmup = min(warmup, 2)
        iterations = min(iterations, 5)

    results = []

    inference_results = benchmark_batch_sizes(
        "inference",
        batch_sizes,
        warmup,
        iterations,
        results
    )

    training_results = []
    strategy_results = []
    accumulation_results = []

    if not safety_stopped(results):
        training_results = benchmark_batch_sizes(
            "training",
            batch_sizes,
            warmup,
            iterations,
            results
        )

    baseline = select_best(training_results)

    if baseline and not safety_stopped(results):
        strategy_results = benchmark_strategies(
            baseline["batch_size"],
            warmup,
            iterations,
            results
        )

    if baseline and not safety_stopped(results):
        accumulation_results = benchmark_accumulation(
            baseline["batch_size"],
            warmup,
            iterations,
            results
        )

    best_inference = select_best(inference_results)

    best_training = select_best([
        row for row in results
        if row["mode"] == "training"
    ])

    recommendations = {
        "best_inference": best_inference,
        "best_fp32_baseline": baseline,
        "best_training": best_training,
        "best_precision_checkpoint_strategy": select_best(
            strategy_results
        ),
        "best_accumulation_strategy": select_best(
            accumulation_results
        )
    }

    print_summary(results)

    print_header("RECOMMENDED TRAINING CONFIGURATION")

    if best_training and not safety_stopped(results):
        for key in [
            "batch_size",
            "effective_batch_size",
            "precision",
            "checkpointing",
            "accumulation_steps",
            "wall_images_per_second",
            "peak_allocated_mib",
            "sampled_vram_headroom_mib",
            "peak_temperature_c"
        ]:
            print(f"{key}: {best_training[key]}")
    else:
        print("No final recommendation available.")

    export_reports(results, recommendations, args)

    print_header("FINAL SUMMARY")

    passed = sum(
        row["status"] == "passed" for row in results
    )

    print(f"Passed Benchmarks: {passed}/{len(results)}")

    if safety_stopped(results):
        print("TITAN - BENCHMARK STOPPED BY SAFETY MONITOR")
    elif best_training is None:
        print("TITAN - NO ELIGIBLE TRAINING CONFIGURATION")
    else:
        print("TITAN - SWIN GPU BENCHMARKING COMPLETED")


if __name__ == "__main__":
    main()
