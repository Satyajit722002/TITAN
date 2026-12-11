
# ============================================================
# PROJECT TITAN
# Phase 7.7 - Forward and Backward GPU Benchmarking
# ============================================================

import argparse
import csv
import gc
import json
import math
import shutil
import subprocess
import sys
import threading
import time

from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import torch
import torch.nn as nn


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = PROJECT_ROOT / "src" / "models"

sys.path.insert(0, str(MODEL_PATH))

from convnext import convnext_tiny


OUTPUT_PATH = PROJECT_ROOT / "outputs" / "benchmarks"

SEED = 42

IMAGE_SIZE = 32

NUM_CLASSES = 100

EXPECTED_PARAMETERS = 27_895_012

FORWARD_MACS_PER_IMAGE = 1_452_628_992

FORWARD_FLOPS_PER_IMAGE = (
    FORWARD_MACS_PER_IMAGE * 2
)

REFERENCE_TFLOPS = 2.0558

BATCH_SIZES = [1, 2, 4, 8, 16]

WARMUP_ITERATIONS = 5

BENCHMARK_ITERATIONS = 20

TEMPERATURE_LIMIT = 80

TELEMETRY_INTERVAL = 1.0

LEARNING_RATE = 1e-4

WEIGHT_DECAY = 0.05

DEVICE = torch.device("cuda:0")


# ============================================================
# 2. GENERAL UTILITIES
# ============================================================

def print_header(title):

    print("\n" + "=" * 80)
    print(f"TITAN - {title}")
    print("=" * 80)


def to_mib(value):

    return value / 1024**2


def utc_timestamp():

    return datetime.now(
        timezone.utc
    ).isoformat()


def synchronize():

    torch.cuda.synchronize(DEVICE)


def cleanup_gpu():

    gc.collect()

    torch.cuda.empty_cache()

    synchronize()


def create_event():

    return torch.cuda.Event(
        enable_timing=True
    )


class ThermalStop(RuntimeError):

    pass


# ============================================================
# 3. NVIDIA GPU TELEMETRY MONITOR
# ============================================================

class GPUTelemetryMonitor:

    FIELDS = [
        "temperature.gpu",
        "utilization.gpu",
        "utilization.memory",
        "memory.used",
        "memory.total",
        "power.draw",
        "clocks.sm",
        "clocks.mem"
    ]

    KEYS = [
        "temperature_c",
        "gpu_utilization_percent",
        "memory_utilization_percent",
        "device_memory_used_mib",
        "device_memory_total_mib",
        "power_watts",
        "sm_clock_mhz",
        "memory_clock_mhz"
    ]

    def __init__(
        self,
        interval=1.0,
        temperature_limit=80
    ):

        self.interval = interval

        self.temperature_limit = (
            temperature_limit
        )

        self.samples = []

        self.errors = []

        self.phase = "initialization"

        self.stop_event = threading.Event()

        self.thermal_event = threading.Event()

        self.lock = threading.Lock()

        self.thread = None

        self.start_time = None

        self.executable = shutil.which(
            "nvidia-smi"
        )

        self.available = (
            self.executable is not None
        )

    def set_phase(self, phase):

        with self.lock:

            self.phase = phase

    @staticmethod
    def parse_value(value):

        try:

            result = float(value.strip())

            return (
                result
                if math.isfinite(result)
                else None
            )

        except ValueError:

            return None

    def read_gpu(self):

        command = [
            self.executable,
            "--id=0",
            "--query-gpu=" + ",".join(
                self.FIELDS
            ),
            "--format=csv,noheader,nounits"
        ]

        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=5,
            check=True
        )

        line = result.stdout.strip().splitlines()[0]

        values = line.split(",")

        if len(values) != len(self.KEYS):

            raise RuntimeError(
                "Unexpected NVIDIA telemetry format."
            )

        with self.lock:

            phase = self.phase

        sample = {
            "timestamp": utc_timestamp(),
            "elapsed_seconds": (
                time.perf_counter()
                - self.start_time
            ),
            "phase": phase
        }

        sample.update({
            key: self.parse_value(value)
            for key, value in zip(
                self.KEYS,
                values
            )
        })

        temperature = sample["temperature_c"]

        if (
            temperature is not None
            and temperature >= self.temperature_limit
        ):

            self.thermal_event.set()

        return sample

    def monitor_loop(self):

        while not self.stop_event.is_set():

            try:

                sample = self.read_gpu()

                with self.lock:

                    self.samples.append(sample)

            except Exception as error:

                with self.lock:

                    self.errors.append(str(error))

            self.stop_event.wait(
                self.interval
            )

    def start(self):

        if not self.available:

            print(
                "WARNING: nvidia-smi unavailable."
            )

            print(
                "GPU telemetry and thermal monitoring "
                "will be disabled."
            )

            return

        self.start_time = time.perf_counter()

        # Verify telemetry before starting workloads.

        try:

            sample = self.read_gpu()

            self.samples.append(sample)

        except Exception as error:

            self.errors.append(str(error))

            self.available = False

            print(
                "WARNING: Initial telemetry failed:",
                error
            )

            return

        self.thread = threading.Thread(
            target=self.monitor_loop,
            daemon=True
        )

        self.thread.start()

        print("GPU Telemetry: ENABLED")

    def check_temperature(self):

        if self.thermal_event.is_set():

            raise ThermalStop(
                f"GPU reached experimental thermal "
                f"threshold of "
                f"{self.temperature_limit} C."
            )

    def stop(self):

        self.stop_event.set()

        if self.thread is not None:

            self.thread.join(timeout=7)

    def summarize(self):

        with self.lock:

            samples = list(self.samples)

            errors = list(self.errors)

        summary = {
            "available": self.available,
            "sample_count": len(samples),
            "error_count": len(errors),
            "errors": errors,
            "thermal_stop_triggered": (
                self.thermal_event.is_set()
            )
        }

        for key in self.KEYS:

            values = [
                sample[key]
                for sample in samples
                if sample.get(key) is not None
            ]

            if values:

                summary[key] = {
                    "minimum": float(min(values)),
                    "maximum": float(max(values)),
                    "average": float(
                        np.mean(values)
                    )
                }

        return summary


# ============================================================
# 4. SYSTEM AND GPU INFORMATION
# ============================================================

def get_system_information():

    if not torch.cuda.is_available():

        raise RuntimeError(
            "CUDA is required for this benchmark."
        )

    properties = (
        torch.cuda.get_device_properties(DEVICE)
    )

    free_memory, total_memory = (
        torch.cuda.mem_get_info(DEVICE)
    )

    information = {
        "pytorch_version": str(torch.__version__),
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "gpu_name": properties.name,
        "compute_capability": (
            f"{properties.major}.{properties.minor}"
        ),
        "multiprocessors": (
            properties.multi_processor_count
        ),
        "total_vram_mib": to_mib(total_memory),
        "available_vram_mib": to_mib(free_memory),
        "precision": "FP32",
        "reference_tflops": REFERENCE_TFLOPS
    }

    print_header("GPU SYSTEM INFORMATION")

    for key, value in information.items():

        print(f"{key:<28}: {value}")

    return information


# ============================================================
# 5. STATISTICAL ANALYSIS
# ============================================================

def summarize_latencies(values):

    array = np.asarray(
        values,
        dtype=np.float64
    )

    if (
        array.size == 0
        or not np.isfinite(array).all()
    ):

        raise RuntimeError(
            "Invalid benchmark timing values."
        )

    return {
        "mean_ms": float(array.mean()),
        "median_ms": float(np.median(array)),
        "minimum_ms": float(array.min()),
        "maximum_ms": float(array.max()),
        "p95_ms": float(
            np.percentile(array, 95)
        ),
        "std_ms": float(array.std())
    }


def get_peak_memory():

    return {
        "peak_allocated_mib": to_mib(
            torch.cuda.max_memory_allocated(
                DEVICE
            )
        ),
        "peak_reserved_mib": to_mib(
            torch.cuda.max_memory_reserved(
                DEVICE
            )
        )
    }


# ============================================================
# 6. MODEL AND INPUT CONSTRUCTION
# ============================================================

def build_model():

    torch.manual_seed(SEED)

    torch.cuda.manual_seed_all(SEED)

    model = convnext_tiny(
        num_classes=NUM_CLASSES,
        stem_type="cifar",
        drop_path_rate=0.1
    ).to(
        device=DEVICE,
        dtype=torch.float32
    )

    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    if total_parameters != EXPECTED_PARAMETERS:

        raise RuntimeError(
            f"Unexpected model parameter count: "
            f"{total_parameters:,}"
        )

    return model


def create_inputs(batch_size):

    images = torch.randn(
        batch_size,
        3,
        IMAGE_SIZE,
        IMAGE_SIZE,
        device=DEVICE,
        dtype=torch.float32
    )

    labels = torch.randint(
        low=0,
        high=NUM_CLASSES,
        size=(batch_size,),
        device=DEVICE,
        dtype=torch.long
    )

    return images, labels


# ============================================================
# 7. INFERENCE BENCHMARK
# ============================================================

def benchmark_inference(
    model,
    images,
    warmup_iterations,
    benchmark_iterations,
    monitor
):

    batch_size = images.shape[0]

    print_header(
        f"INFERENCE BENCHMARK | BATCH={batch_size}"
    )

    monitor.set_phase(
        f"inference_batch_{batch_size}"
    )

    model.eval()

    latencies = []

    wall_latencies = []

    start = create_event()

    end = create_event()

    with torch.inference_mode():

        # Warm-up GPU kernels and CUDA libraries.

        for _ in range(warmup_iterations):

            monitor.check_temperature()

            output = model(images)

            synchronize()

        if not torch.isfinite(output).all().item():

            raise RuntimeError(
                "Invalid inference output."
            )

        torch.cuda.reset_peak_memory_stats(
            DEVICE
        )

        # Measured inference iterations.

        for _ in range(benchmark_iterations):

            monitor.check_temperature()

            synchronize()

            wall_start = time.perf_counter()

            start.record()

            output = model(images)

            end.record()

            synchronize()

            wall_end = time.perf_counter()

            latencies.append(
                start.elapsed_time(end)
            )

            wall_latencies.append(
                (wall_end - wall_start) * 1000
            )

    if not torch.isfinite(output).all().item():

        raise RuntimeError(
            "Non-finite final inference output."
        )

    timing = summarize_latencies(latencies)

    wall_timing = summarize_latencies(
        wall_latencies
    )

    total_images = (
        batch_size * benchmark_iterations
    )

    wall_seconds = (
        sum(wall_latencies) / 1000
    )

    gpu_seconds = sum(latencies) / 1000

    total_flops = (
        FORWARD_FLOPS_PER_IMAGE
        * total_images
    )

    effective_gflops = (
        total_flops / gpu_seconds / 1e9
    )

    result = {
        "batch_size": batch_size,
        "iterations": benchmark_iterations,
        "gpu_latency": timing,
        "wall_latency": wall_timing,
        "images_per_second": (
            total_images / wall_seconds
        ),
        "effective_gflops": effective_gflops,
        "reference_throughput_ratio_percent": (
            effective_gflops
            / (REFERENCE_TFLOPS * 1000)
            * 100
        ),
        **get_peak_memory()
    }

    print(
        "Mean GPU Latency:",
        f"{timing['mean_ms']:.4f} ms"
    )

    print(
        "Median GPU Latency:",
        f"{timing['median_ms']:.4f} ms"
    )

    print(
        "P95 GPU Latency:",
        f"{timing['p95_ms']:.4f} ms"
    )

    print(
        "Mean Wall Latency:",
        f"{wall_timing['mean_ms']:.4f} ms"
    )

    print(
        "Inference Throughput:",
        f"{result['images_per_second']:.2f} images/sec"
    )

    print(
        "Effective Computational Throughput:",
        f"{effective_gflops:.4f} GFLOPS"
    )

    print(
        "Peak Allocated VRAM:",
        f"{result['peak_allocated_mib']:.4f} MiB"
    )

    print(
        "Peak Reserved VRAM:",
        f"{result['peak_reserved_mib']:.4f} MiB"
    )

    print("Inference Benchmark: PASSED")

    return result


# ============================================================
# 8. TRAINING GRADIENT VALIDATION
# ============================================================

def validate_gradients(model):

    gradient_elements = 0

    for name, parameter in model.named_parameters():

        if not parameter.requires_grad:

            continue

        if parameter.grad is None:

            raise RuntimeError(
                f"Missing gradient: {name}"
            )

        if not torch.isfinite(
            parameter.grad
        ).all().item():

            raise RuntimeError(
                f"Non-finite gradient: {name}"
            )

        gradient_elements += (
            parameter.grad.numel()
        )

    if gradient_elements != EXPECTED_PARAMETERS:

        raise RuntimeError(
            "Gradient coverage mismatch."
        )

    return gradient_elements


# ============================================================
# 9. COMPLETE TRAINING ITERATION
# ============================================================

def training_iteration(
    model,
    optimizer,
    criterion,
    images,
    labels
):

    optimizer.zero_grad(set_to_none=True)

    logits = model(images)

    loss = criterion(logits, labels)

    loss.backward()

    optimizer.step()

    return loss.detach()


# ============================================================
# 10. FORWARD AND BACKWARD GPU BENCHMARK
# ============================================================

def benchmark_training(
    model,
    images,
    labels,
    warmup_iterations,
    benchmark_iterations,
    monitor
):

    batch_size = images.shape[0]

    print_header(
        f"TRAINING BENCHMARK | BATCH={batch_size}"
    )

    monitor.set_phase(
        f"training_batch_{batch_size}"
    )

    model.train()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        foreach=False
    )

    criterion = nn.CrossEntropyLoss()

    # Warm-up includes optimizer state allocation.

    for _ in range(warmup_iterations):

        monitor.check_temperature()

        loss = training_iteration(
            model,
            optimizer,
            criterion,
            images,
            labels
        )

        synchronize()

    if not torch.isfinite(loss).item():

        raise RuntimeError(
            "Non-finite warm-up loss."
        )

    validate_gradients(model)

    optimizer.zero_grad(set_to_none=True)

    synchronize()

    torch.cuda.reset_peak_memory_stats(
        DEVICE
    )

    timings = {
        "zero_grad": [],
        "forward": [],
        "loss": [],
        "backward": [],
        "optimizer": [],
        "total_gpu": [],
        "total_wall": []
    }

    losses = []

    events = [
        create_event()
        for _ in range(6)
    ]

    # ========================================================
    # Measured training iterations
    # ========================================================

    for _ in range(benchmark_iterations):

        monitor.check_temperature()

        synchronize()

        wall_start = time.perf_counter()

        events[0].record()

        # Gradient clearing

        optimizer.zero_grad(
            set_to_none=True
        )

        events[1].record()

        # Forward propagation

        logits = model(images)

        events[2].record()

        # Classification loss

        loss = criterion(
            logits,
            labels
        )

        events[3].record()

        # Backward propagation

        loss.backward()

        events[4].record()

        # Optimizer update

        optimizer.step()

        events[5].record()

        synchronize()

        wall_end = time.perf_counter()

        # Collect timings after GPU completion.

        timings["zero_grad"].append(
            events[0].elapsed_time(events[1])
        )

        timings["forward"].append(
            events[1].elapsed_time(events[2])
        )

        timings["loss"].append(
            events[2].elapsed_time(events[3])
        )

        timings["backward"].append(
            events[3].elapsed_time(events[4])
        )

        timings["optimizer"].append(
            events[4].elapsed_time(events[5])
        )

        timings["total_gpu"].append(
            events[0].elapsed_time(events[5])
        )

        timings["total_wall"].append(
            (wall_end - wall_start) * 1000
        )

        # Loss extraction is outside the timed region.

        loss_value = loss.detach().item()

        if not math.isfinite(loss_value):

            raise RuntimeError(
                "Non-finite benchmark loss."
            )

        losses.append(loss_value)

    memory = get_peak_memory()

    gradient_elements = validate_gradients(
        model
    )

    for name, parameter in model.named_parameters():

        if not torch.isfinite(parameter).all().item():

            raise RuntimeError(
                f"Non-finite model parameter: {name}"
            )

    statistics = {
        name: summarize_latencies(values)
        for name, values in timings.items()
    }

    total_images = (
        batch_size * benchmark_iterations
    )

    total_wall_seconds = (
        sum(timings["total_wall"]) / 1000
    )

    total_gpu_seconds = (
        sum(timings["total_gpu"]) / 1000
    )

    forward_seconds = (
        sum(timings["forward"]) / 1000
    )

    backward_seconds = (
        sum(timings["backward"]) / 1000
    )

    forward_flops = (
        FORWARD_FLOPS_PER_IMAGE
        * total_images
    )

    # Backward computation is approximated as 2x
    # forward convolution and linear computation.

    estimated_backward_flops = (
        forward_flops * 2
    )

    estimated_training_flops = (
        forward_flops * 3
    )

    optimizer_state_bytes = sum(
        value.numel() * value.element_size()
        for state in optimizer.state.values()
        for value in state.values()
        if torch.is_tensor(value)
    )

    result = {
        "batch_size": batch_size,
        "iterations": benchmark_iterations,
        "timings": statistics,
        "images_per_second": (
            total_images / total_wall_seconds
        ),
        "forward_effective_gflops": (
            forward_flops
            / forward_seconds
            / 1e9
        ),
        "estimated_backward_gflops": (
            estimated_backward_flops
            / backward_seconds
            / 1e9
        ),
        "estimated_training_gflops": (
            estimated_training_flops
            / total_gpu_seconds
            / 1e9
        ),
        "backward_forward_ratio": (
            statistics["backward"]["mean_ms"]
            / statistics["forward"]["mean_ms"]
        ),
        "optimizer_state_memory_mib": (
            to_mib(optimizer_state_bytes)
        ),
        "gradient_elements": gradient_elements,
        "first_measured_loss": losses[0],
        "last_measured_loss": losses[-1],
        **memory
    }

    print(
        f"{'Operation':<22}"
        f"{'Mean ms':>13}"
        f"{'Median ms':>13}"
        f"{'P95 ms':>13}"
    )

    print("-" * 65)

    for name, values in statistics.items():

        print(
            f"{name:<22}"
            f"{values['mean_ms']:>13.4f}"
            f"{values['median_ms']:>13.4f}"
            f"{values['p95_ms']:>13.4f}"
        )

    print(
        "\nTraining Throughput:",
        f"{result['images_per_second']:.2f} images/sec"
    )

    print(
        "Forward Effective GFLOPS:",
        f"{result['forward_effective_gflops']:.4f}"
    )

    print(
        "Estimated Backward GFLOPS:",
        f"{result['estimated_backward_gflops']:.4f}"
    )

    print(
        "Estimated Training GFLOPS:",
        f"{result['estimated_training_gflops']:.4f}"
    )

    print(
        "Backward/Forward Latency Ratio:",
        f"{result['backward_forward_ratio']:.4f}x"
    )

    print(
        "Gradient Elements:",
        f"{gradient_elements:,}"
    )

    print(
        "Optimizer State Memory:",
        f"{result['optimizer_state_memory_mib']:.4f} MiB"
    )

    print(
        "First Measured Loss:",
        f"{losses[0]:.8f}"
    )

    print(
        "Last Measured Loss:",
        f"{losses[-1]:.8f}"
    )

    print(
        "Peak Allocated VRAM:",
        f"{result['peak_allocated_mib']:.4f} MiB"
    )

    print(
        "Peak Reserved VRAM:",
        f"{result['peak_reserved_mib']:.4f} MiB"
    )

    print("Gradient Validation: PASSED")
    print("Parameter Numerical Validation: PASSED")
    print("Training Benchmark: PASSED")

    optimizer.zero_grad(set_to_none=True)

    return result


# ============================================================
# 11. SINGLE BATCH CONFIGURATION
# ============================================================

def benchmark_batch(
    batch_size,
    warmup_iterations,
    benchmark_iterations,
    monitor
):

    print_header(
        f"BATCH CONFIGURATION | SIZE={batch_size}"
    )

    monitor.set_phase(
        f"setup_batch_{batch_size}"
    )

    monitor.check_temperature()

    cleanup_gpu()

    model = build_model()

    images, labels = create_inputs(
        batch_size
    )

    try:

        inference = benchmark_inference(
            model,
            images,
            warmup_iterations,
            benchmark_iterations,
            monitor
        )

        # Release unused inference allocator cache
        # before the training benchmark.

        torch.cuda.empty_cache()

        training = benchmark_training(
            model,
            images,
            labels,
            warmup_iterations,
            benchmark_iterations,
            monitor
        )

        return {
            "batch_size": batch_size,
            "status": "completed",
            "inference": inference,
            "training": training
        }

    finally:

        del model
        del images
        del labels

        cleanup_gpu()


# ============================================================
# 12. BATCH SIZE PERFORMANCE SUMMARY
# ============================================================

def print_benchmark_summary(results):

    print_header(
        "GPU BENCHMARK PERFORMANCE SUMMARY"
    )

    print(
        f"{'Batch':<8}"
        f"{'Infer img/s':>14}"
        f"{'Train img/s':>14}"
        f"{'Forward ms':>13}"
        f"{'Backward ms':>14}"
        f"{'Train MiB':>12}"
    )

    print("-" * 80)

    completed = [
        result
        for result in results
        if result["status"] == "completed"
    ]

    for result in completed:

        inference = result["inference"]

        training = result["training"]

        print(
            f"{result['batch_size']:<8}"
            f"{inference['images_per_second']:>14.2f}"
            f"{training['images_per_second']:>14.2f}"
            f"{training['timings']['forward']['mean_ms']:>13.4f}"
            f"{training['timings']['backward']['mean_ms']:>14.4f}"
            f"{training['peak_allocated_mib']:>12.2f}"
        )

    if not completed:

        print("No completed batch configurations.")

        return None

    best_inference = max(
        completed,
        key=lambda result: (
            result["inference"]["images_per_second"]
        )
    )

    best_training = max(
        completed,
        key=lambda result: (
            result["training"]["images_per_second"]
        )
    )

    summary = {
        "best_inference_batch": (
            best_inference["batch_size"]
        ),
        "best_inference_images_per_second": (
            best_inference["inference"][
                "images_per_second"
            ]
        ),
        "best_training_batch": (
            best_training["batch_size"]
        ),
        "best_training_images_per_second": (
            best_training["training"][
                "images_per_second"
            ]
        )
    }

    print(
        "\nBest Tested Inference Batch:",
        summary["best_inference_batch"]
    )

    print(
        "Best Tested Inference Throughput:",
        f"{summary['best_inference_images_per_second']:.2f}"
    )

    print(
        "Best Tested Training Batch:",
        summary["best_training_batch"]
    )

    print(
        "Best Tested Training Throughput:",
        f"{summary['best_training_images_per_second']:.2f}"
    )

    return summary


# ============================================================
# 13. GPU TELEMETRY SUMMARY
# ============================================================

def print_telemetry_summary(summary):

    print_header("GPU TELEMETRY SUMMARY")

    print(
        "Telemetry Available:",
        summary["available"]
    )

    print(
        "Total Samples:",
        summary["sample_count"]
    )

    print(
        "Telemetry Errors:",
        summary["error_count"]
    )

    for name in GPUTelemetryMonitor.KEYS:

        if name not in summary:

            continue

        values = summary[name]

        print(
            f"{name:<32}"
            f"Avg: {values['average']:>8.2f} | "
            f"Peak: {values['maximum']:>8.2f}"
        )

    print(
        "Thermal Stop Triggered:",
        summary["thermal_stop_triggered"]
    )


# ============================================================
# 14. CSV REPORT GENERATION
# ============================================================

def write_csv(path, records):

    if not records:

        return

    with path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(records[0].keys())
        )

        writer.writeheader()

        writer.writerows(records)


def flatten_results(results):

    records = []

    for result in results:

        if result["status"] != "completed":

            continue

        inference = result["inference"]

        training = result["training"]

        timing = training["timings"]

        records.append({
            "batch_size": result["batch_size"],
            "inference_mean_ms": (
                inference["gpu_latency"]["mean_ms"]
            ),
            "inference_p95_ms": (
                inference["gpu_latency"]["p95_ms"]
            ),
            "inference_images_per_second": (
                inference["images_per_second"]
            ),
            "inference_effective_gflops": (
                inference["effective_gflops"]
            ),
            "training_forward_ms": (
                timing["forward"]["mean_ms"]
            ),
            "training_loss_ms": (
                timing["loss"]["mean_ms"]
            ),
            "training_backward_ms": (
                timing["backward"]["mean_ms"]
            ),
            "training_optimizer_ms": (
                timing["optimizer"]["mean_ms"]
            ),
            "training_total_gpu_ms": (
                timing["total_gpu"]["mean_ms"]
            ),
            "training_total_wall_ms": (
                timing["total_wall"]["mean_ms"]
            ),
            "training_images_per_second": (
                training["images_per_second"]
            ),
            "estimated_training_gflops": (
                training["estimated_training_gflops"]
            ),
            "inference_peak_allocated_mib": (
                inference["peak_allocated_mib"]
            ),
            "training_peak_allocated_mib": (
                training["peak_allocated_mib"]
            ),
            "training_peak_reserved_mib": (
                training["peak_reserved_mib"]
            ),
            "optimizer_state_memory_mib": (
                training["optimizer_state_memory_mib"]
            )
        })

    return records


# ============================================================
# 15. REPORT EXPORT
# ============================================================

def export_reports(report, telemetry_samples):

    print_header("GPU BENCHMARK REPORT EXPORT")

    OUTPUT_PATH.mkdir(
        parents=True,
        exist_ok=True
    )

    timestamp = datetime.now(
        timezone.utc
    ).strftime("%Y%m%dT%H%M%S_%fZ")

    prefix = (
        f"convnext_gpu_benchmark_{timestamp}"
    )

    json_path = (
        OUTPUT_PATH / f"{prefix}.json"
    )

    benchmark_path = (
        OUTPUT_PATH / f"{prefix}.csv"
    )

    telemetry_path = (
        OUTPUT_PATH / f"{prefix}_telemetry.csv"
    )

    with json_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            allow_nan=False
        )

    benchmark_records = flatten_results(
        report["results"]
    )

    write_csv(
        benchmark_path,
        benchmark_records
    )

    write_csv(
        telemetry_path,
        telemetry_samples
    )

    print("JSON Report:", json_path)

    if benchmark_records:

        print("Benchmark CSV:", benchmark_path)

    if telemetry_samples:

        print("Telemetry CSV:", telemetry_path)

    print("Report Export: PASSED")


# ============================================================
# 16. MAIN EXECUTION
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "TITAN ConvNeXt GPU Benchmark Engine"
        )
    )

    parser.add_argument(
        "--quick",
        action="store_true"
    )

    parser.add_argument(
        "--batch-sizes",
        nargs="+",
        type=int,
        default=BATCH_SIZES
    )

    parser.add_argument(
        "--warmup",
        type=int,
        default=WARMUP_ITERATIONS
    )

    parser.add_argument(
        "--iterations",
        type=int,
        default=BENCHMARK_ITERATIONS
    )

    args = parser.parse_args()

    batch_sizes = args.batch_sizes

    warmup_iterations = args.warmup

    benchmark_iterations = args.iterations

    if args.quick:

        batch_sizes = [1, 2, 4]

        warmup_iterations = 3

        benchmark_iterations = 5

    if (
        any(size <= 0 for size in batch_sizes)
        or warmup_iterations <= 0
        or benchmark_iterations <= 0
    ):

        parser.error(
            "Batch sizes and iteration counts "
            "must be positive."
        )

    if not torch.cuda.is_available():

        raise RuntimeError(
            "CUDA is unavailable."
        )

    torch.cuda.set_device(DEVICE)

    torch.manual_seed(SEED)

    torch.cuda.manual_seed_all(SEED)

    # Consistent FP32 configuration.

    torch.backends.cudnn.benchmark = False

    torch.backends.cuda.matmul.allow_tf32 = False

    torch.backends.cudnn.allow_tf32 = False

    print_header(
        "CONVNEXT FORWARD AND BACKWARD GPU ENGINE"
    )

    system_information = (
        get_system_information()
    )

    print_header("BENCHMARK CONFIGURATION")

    print("Batch Sizes:", batch_sizes)

    print("Image Resolution:", IMAGE_SIZE)

    print("Precision: FP32")

    print("Warm-up Iterations:", warmup_iterations)

    print(
        "Benchmark Iterations:",
        benchmark_iterations
    )

    print("Optimizer: AdamW")

    print(
        "Forward FLOPs Per Image:",
        f"{FORWARD_FLOPS_PER_IMAGE:,}"
    )

    print(
        "Thermal Stop Threshold:",
        f"{TEMPERATURE_LIMIT} C"
    )

    monitor = GPUTelemetryMonitor(
        interval=TELEMETRY_INTERVAL,
        temperature_limit=TEMPERATURE_LIMIT
    )

    results = []

    status = "completed"

    error_message = None

    monitor.start()

    try:

        for batch_size in batch_sizes:

            monitor.check_temperature()

            oom_message = None

            try:

                result = benchmark_batch(
                    batch_size,
                    warmup_iterations,
                    benchmark_iterations,
                    monitor
                )

                results.append(result)

            except torch.cuda.OutOfMemoryError as error:

                oom_message = str(error)

            # Handle OOM after leaving the exception
            # scope so traceback references can clear.

            if oom_message is not None:

                print(
                    f"\nCUDA OOM at batch "
                    f"size {batch_size}."
                )

                print(
                    "Stopping larger batch tests."
                )

                results.append({
                    "batch_size": batch_size,
                    "status": "out_of_memory",
                    "error": oom_message
                })

                status = "partial_oom"

                cleanup_gpu()

                break

            monitor.check_temperature()

    except ThermalStop as error:

        status = "thermal_stop"

        error_message = str(error)

        print("\nTHERMAL STOP:", error_message)

    except KeyboardInterrupt:

        status = "interrupted"

        print("\nBenchmark interrupted by user.")

    except Exception as error:

        status = "failed"

        error_message = str(error)

        raise

    finally:

        monitor.set_phase("finished")

        monitor.stop()

        cleanup_gpu()

        summary = print_benchmark_summary(
            results
        )

        telemetry_summary = monitor.summarize()

        print_telemetry_summary(
            telemetry_summary
        )

        report = {
            "timestamp": utc_timestamp(),
            "status": status,
            "error": error_message,
            "architecture": "TITAN ConvNeXt Tiny",
            "system": system_information,
            "configuration": {
                "batch_sizes": batch_sizes,
                "image_size": IMAGE_SIZE,
                "warmup_iterations": (
                    warmup_iterations
                ),
                "benchmark_iterations": (
                    benchmark_iterations
                ),
                "precision": "FP32",
                "optimizer": "AdamW",
                "learning_rate": LEARNING_RATE,
                "weight_decay": WEIGHT_DECAY,
                "forward_flops_per_image": (
                    FORWARD_FLOPS_PER_IMAGE
                ),
                "training_flop_multiplier": 3,
                "temperature_limit_c": (
                    TEMPERATURE_LIMIT
                ),
                "telemetry_interval_seconds": (
                    TELEMETRY_INTERVAL
                )
            },
            "results": results,
            "summary": summary,
            "telemetry": telemetry_summary
        }

        export_reports(
            report,
            monitor.samples
        )

    print_header(
        "CONVNEXT GPU BENCHMARK FINISHED"
    )

    print("Final Status:", status)

    if status == "completed":

        print(
            "TITAN - FORWARD AND BACKWARD "
            "GPU BENCHMARK COMPLETED"
        )


if __name__ == "__main__":

    main()
