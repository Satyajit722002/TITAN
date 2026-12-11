
# ============================================================
# PROJECT TITAN
# Phase 7.8 - VRAM Profiling and Batch Size Optimization
# ============================================================

import argparse
import csv
import gc
import json
import math
import shutil
import subprocess
import sys
import time

from pathlib import Path
from datetime import datetime, timezone
from dataclasses import dataclass, asdict

import numpy as np
import torch
import torch.nn as nn

from torch.utils.checkpoint import checkpoint


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = PROJECT_ROOT / "src" / "models"

sys.path.insert(0, str(MODEL_PATH))

from convnext import convnext_tiny


OUTPUT_PATH = PROJECT_ROOT / "outputs" / "benchmarks"

DEVICE = torch.device("cuda:0")

SEED = 42

IMAGE_SIZE = 32

NUM_CLASSES = 100

EXPECTED_PARAMETERS = 27_895_012

LEARNING_RATE = 1e-4

WEIGHT_DECAY = 0.05

TEMPERATURE_LIMIT = 80

MIN_FREE_VRAM_MIB = 512

DEFAULT_BATCH_SIZES = [
    1, 2, 4, 8, 16, 24, 32, 48, 64
]

WARMUP_ITERATIONS = 3

BENCHMARK_ITERATIONS = 10

NVIDIA_SMI = shutil.which("nvidia-smi")


# ============================================================
# 2. OPTIMIZATION CONFIGURATION
# ============================================================

@dataclass(frozen=True)
class TrainingConfig:

    name: str

    batch_size: int

    precision: str = "fp32"

    channels_last: bool = False

    activation_checkpointing: bool = False

    accumulation_steps: int = 1

    @property
    def effective_batch_size(self):

        return (
            self.batch_size
            * self.accumulation_steps
        )


# ============================================================
# 3. GENERAL UTILITIES
# ============================================================

def print_header(title):

    print("\n" + "=" * 80)
    print(f"TITAN - {title}")
    print("=" * 80)


def to_mib(value):

    return value / 1024**2


def synchronize():

    torch.cuda.synchronize(DEVICE)


def cleanup_gpu():

    gc.collect()

    torch.cuda.empty_cache()

    synchronize()


def timestamp():

    return datetime.now(
        timezone.utc
    ).isoformat()


class SafetyStop(RuntimeError):

    pass


# ============================================================
# 4. GPU TEMPERATURE MONITORING
# ============================================================

def get_gpu_temperature():

    if NVIDIA_SMI is None:

        raise SafetyStop(
            "nvidia-smi is unavailable. "
            "Temperature monitoring is required."
        )

    command = [
        NVIDIA_SMI,
        "--id=0",
        "--query-gpu=temperature.gpu",
        "--format=csv,noheader,nounits"
    ]

    try:

        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=5,
            check=True
        )

        temperature = float(
            result.stdout.strip()
        )

        if not math.isfinite(temperature):

            raise ValueError(
                "Invalid GPU temperature."
            )

        return temperature

    except Exception as error:

        raise SafetyStop(
            f"Temperature monitoring failed: {error}"
        ) from error


def check_temperature():

    temperature = get_gpu_temperature()

    if temperature >= TEMPERATURE_LIMIT:

        raise SafetyStop(
            f"GPU temperature reached "
            f"{temperature:.1f} C. "
            f"Experimental limit: "
            f"{TEMPERATURE_LIMIT} C."
        )

    return temperature


# ============================================================
# 5. CUDA MEMORY SNAPSHOT
# ============================================================

def get_memory_snapshot():

    synchronize()

    free_memory, total_memory = (
        torch.cuda.mem_get_info(DEVICE)
    )

    allocated = torch.cuda.memory_allocated(
        DEVICE
    )

    reserved = torch.cuda.memory_reserved(
        DEVICE
    )

    stats = torch.cuda.memory_stats(
        DEVICE
    )

    inactive_split = stats.get(
        "inactive_split_bytes.all.current",
        0
    )

    return {
        "allocated_mib": to_mib(allocated),
        "reserved_mib": to_mib(reserved),
        "reserved_unallocated_mib": to_mib(
            max(0, reserved - allocated)
        ),
        "inactive_split_mib": to_mib(
            inactive_split
        ),
        "free_device_mib": to_mib(
            free_memory
        ),
        "total_device_mib": to_mib(
            total_memory
        ),
        "device_used_mib": to_mib(
            total_memory - free_memory
        ),
        "allocation_retries": stats.get(
            "num_alloc_retries", 0
        ),
        "oom_events": stats.get(
            "num_ooms", 0
        )
    }


def print_memory_snapshot(name, snapshot):

    print(
        f"{name:<24}"
        f"Allocated: "
        f"{snapshot['allocated_mib']:>9.2f} MiB | "
        f"Reserved: "
        f"{snapshot['reserved_mib']:>9.2f} MiB | "
        f"Free: "
        f"{snapshot['free_device_mib']:>9.2f} MiB"
    )


# ============================================================
# 6. MODEL MEMORY ANALYSIS
# ============================================================

def calculate_parameter_memory(model):

    return to_mib(
        sum(
            parameter.numel()
            * parameter.element_size()
            for parameter in model.parameters()
        )
    )


def calculate_gradient_memory(model):

    return to_mib(
        sum(
            parameter.grad.numel()
            * parameter.grad.element_size()
            for parameter in model.parameters()
            if parameter.grad is not None
        )
    )


def calculate_optimizer_memory(optimizer):

    return to_mib(
        sum(
            value.numel() * value.element_size()
            for state in optimizer.state.values()
            for value in state.values()
            if torch.is_tensor(value)
            and value.is_cuda
        )
    )


# ============================================================
# 7. ACTIVATION CHECKPOINTING WRAPPER
# ============================================================

class CheckpointedStage(nn.Module):

    def __init__(self, stage):

        super().__init__()

        self.stage = stage

    def forward(self, x):

        if (
            self.training
            and torch.is_grad_enabled()
        ):

            return checkpoint(
                self.stage,
                x,
                use_reentrant=False,
                preserve_rng_state=True
            )

        return self.stage(x)


def enable_activation_checkpointing(model):

    stages = model.backbone.stages

    for index in range(len(stages)):

        stages[index] = CheckpointedStage(
            stages[index]
        )

    return model


# ============================================================
# 8. MODEL CONSTRUCTION
# ============================================================

def build_model(config):

    torch.manual_seed(SEED)

    torch.cuda.manual_seed_all(SEED)

    model = convnext_tiny(
        num_classes=NUM_CLASSES,
        stem_type="cifar",
        drop_path_rate=0.1
    )

    if config.activation_checkpointing:

        model = enable_activation_checkpointing(
            model
        )

    model = model.to(
        device=DEVICE,
        dtype=torch.float32
    )

    if config.channels_last:

        model = model.to(
            memory_format=torch.channels_last
        )

    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    if total_parameters != EXPECTED_PARAMETERS:

        raise RuntimeError(
            "Unexpected parameter count."
        )

    model.train()

    return model


# ============================================================
# 9. SYNTHETIC INPUT CONSTRUCTION
# ============================================================

def create_inputs(config):

    images = torch.randn(
        config.batch_size,
        3,
        IMAGE_SIZE,
        IMAGE_SIZE,
        device=DEVICE,
        dtype=torch.float32
    )

    labels = torch.randint(
        0,
        NUM_CLASSES,
        (config.batch_size,),
        device=DEVICE,
        dtype=torch.long
    )

    if config.channels_last:

        images = images.contiguous(
            memory_format=torch.channels_last
        )

    return images, labels


# ============================================================
# 10. GRADIENT VALIDATION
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

            return False

        gradient_elements += (
            parameter.grad.numel()
        )

    if gradient_elements != EXPECTED_PARAMETERS:

        raise RuntimeError(
            "Gradient coverage mismatch."
        )

    return True


# ============================================================
# 11. TRAINING ITERATION
# ============================================================

def training_iteration(
    model,
    optimizer,
    criterion,
    scaler,
    images,
    labels,
    config,
    profile_memory=False
):

    optimizer.zero_grad(
        set_to_none=True
    )

    use_amp = config.precision == "amp"

    snapshots = {}

    if profile_memory:

        snapshots["before_forward"] = (
            get_memory_snapshot()
        )

    accumulated_loss = torch.zeros(
        (),
        device=DEVICE
    )

    for index in range(
        config.accumulation_steps
    ):

        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16,
            enabled=use_amp
        ):

            logits = model(images)

            loss = criterion(
                logits,
                labels
            )

            scaled_loss = (
                loss
                / config.accumulation_steps
            )

        if profile_memory and index == 0:

            snapshots["after_forward"] = (
                get_memory_snapshot()
            )

        scaler.scale(
            scaled_loss
        ).backward()

        accumulated_loss += (
            loss.detach()
            / config.accumulation_steps
        )

        if profile_memory and index == 0:

            snapshots["after_backward"] = (
                get_memory_snapshot()
            )

        del logits
        del loss
        del scaled_loss

    previous_scale = scaler.get_scale()

    scaler.step(optimizer)

    scaler.update()

    current_scale = scaler.get_scale()

    skipped_update = (
        use_amp
        and current_scale < previous_scale
    )

    if profile_memory:

        snapshots["after_optimizer"] = (
            get_memory_snapshot()
        )

    return (
        accumulated_loss.detach(),
        skipped_update,
        snapshots
    )


# ============================================================
# 12. LATENCY STATISTICS
# ============================================================

def summarize_latencies(values):

    array = np.asarray(
        values,
        dtype=np.float64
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


# ============================================================
# 13. MEMORY AND PERFORMANCE BENCHMARK
# ============================================================

def benchmark_configuration(
    config,
    warmup_iterations,
    benchmark_iterations
):

    print_header(
        f"CONFIGURATION | {config.name}"
    )

    print("Physical Batch:", config.batch_size)

    print(
        "Effective Batch:",
        config.effective_batch_size
    )

    print("Precision:", config.precision)

    print(
        "Channels Last:",
        config.channels_last
    )

    print(
        "Activation Checkpointing:",
        config.activation_checkpointing
    )

    print(
        "Accumulation Steps:",
        config.accumulation_steps
    )

    cleanup_gpu()

    starting_temperature = check_temperature()

    temperatures = [
        starting_temperature
    ]

    initial_memory = get_memory_snapshot()

    if (
        initial_memory["free_device_mib"]
        < MIN_FREE_VRAM_MIB
    ):

        return {
            **asdict(config),
            "effective_batch_size": (
                config.effective_batch_size
            ),
            "status": "insufficient_headroom"
        }

    model = build_model(config)

    images, labels = create_inputs(config)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        foreach=False
    )

    criterion = nn.CrossEntropyLoss()

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=config.precision == "amp",
        init_scale=1024.0
    )

    model_memory = get_memory_snapshot()

    parameter_memory = (
        calculate_parameter_memory(model)
    )

    warmup_skipped = 0

    # --------------------------------------------------------
    # Warm-up and optimizer state allocation
    # --------------------------------------------------------

    for _ in range(warmup_iterations):

        temperatures.append(
            check_temperature()
        )

        loss, skipped, _ = training_iteration(
            model,
            optimizer,
            criterion,
            scaler,
            images,
            labels,
            config
        )

        synchronize()

        if not torch.isfinite(loss).item():

            raise RuntimeError(
                "Non-finite warm-up loss."
            )

        warmup_skipped += int(skipped)

    optimizer.zero_grad(
        set_to_none=True
    )

    synchronize()

    # --------------------------------------------------------
    # Detailed memory profiling pass
    # --------------------------------------------------------

    temperatures.append(
        check_temperature()
    )

    torch.cuda.reset_peak_memory_stats(
        DEVICE
    )

    loss, profile_skipped, snapshots = (
        training_iteration(
            model,
            optimizer,
            criterion,
            scaler,
            images,
            labels,
            config,
            profile_memory=True
        )
    )

    synchronize()

    profiling_peak_allocated = to_mib(
        torch.cuda.max_memory_allocated(
            DEVICE
        )
    )

    profiling_peak_reserved = to_mib(
        torch.cuda.max_memory_reserved(
            DEVICE
        )
    )

    gradient_memory = (
        calculate_gradient_memory(model)
    )

    optimizer_memory = (
        calculate_optimizer_memory(optimizer)
    )

    gradients_valid = validate_gradients(
        model
    )

    if (
        not gradients_valid
        and config.precision == "fp32"
    ):

        raise RuntimeError(
            "Non-finite FP32 gradients."
        )

    print("\nDetailed Memory Distribution:")

    print_memory_snapshot(
        "Initial",
        initial_memory
    )

    print_memory_snapshot(
        "Model loaded",
        model_memory
    )

    for name, snapshot in snapshots.items():

        print_memory_snapshot(
            name,
            snapshot
        )

    forward_memory_delta = (
        snapshots["after_forward"][
            "allocated_mib"
        ]
        - snapshots["before_forward"][
            "allocated_mib"
        ]
    )

    print(
        "\nParameter Memory:",
        f"{parameter_memory:.4f} MiB"
    )

    print(
        "Gradient Memory:",
        f"{gradient_memory:.4f} MiB"
    )

    print(
        "Optimizer GPU State Memory:",
        f"{optimizer_memory:.4f} MiB"
    )

    print(
        "Forward Live Memory Increase:",
        f"{forward_memory_delta:.4f} MiB"
    )

    # --------------------------------------------------------
    # Independent performance benchmark
    # --------------------------------------------------------

    optimizer.zero_grad(
        set_to_none=True
    )

    synchronize()

    torch.cuda.reset_peak_memory_stats(
        DEVICE
    )

    gpu_latencies = []

    wall_latencies = []

    losses = []

    skipped_updates = 0

    minimum_free_memory = float("inf")

    start_event = torch.cuda.Event(
        enable_timing=True
    )

    end_event = torch.cuda.Event(
        enable_timing=True
    )

    for _ in range(benchmark_iterations):

        temperatures.append(
            check_temperature()
        )

        synchronize()

        wall_start = time.perf_counter()

        start_event.record()

        loss, skipped, _ = training_iteration(
            model,
            optimizer,
            criterion,
            scaler,
            images,
            labels,
            config
        )

        end_event.record()

        synchronize()

        wall_end = time.perf_counter()

        gpu_latencies.append(
            start_event.elapsed_time(
                end_event
            )
        )

        wall_latencies.append(
            (wall_end - wall_start) * 1000
        )

        loss_value = loss.item()

        if not math.isfinite(loss_value):

            raise RuntimeError(
                "Non-finite benchmark loss."
            )

        losses.append(loss_value)

        skipped_updates += int(skipped)

        free_memory, _ = (
            torch.cuda.mem_get_info(DEVICE)
        )

        minimum_free_memory = min(
            minimum_free_memory,
            to_mib(free_memory)
        )

    peak_allocated = to_mib(
        torch.cuda.max_memory_allocated(
            DEVICE
        )
    )

    peak_reserved = to_mib(
        torch.cuda.max_memory_reserved(
            DEVICE
        )
    )

    final_memory = get_memory_snapshot()

    temperatures.append(
        check_temperature()
    )

    final_gradients_valid = (
        validate_gradients(model)
    )

    parameters_valid = all(
        torch.isfinite(parameter).all().item()
        for parameter in model.parameters()
    )

    total_images = (
        config.effective_batch_size
        * benchmark_iterations
    )

    wall_seconds = (
        sum(wall_latencies) / 1000
    )

    images_per_second = (
        total_images / wall_seconds
    )

    successful_updates = (
        benchmark_iterations
        - skipped_updates
    )

    safe_headroom = (
        minimum_free_memory
        >= MIN_FREE_VRAM_MIB
    )

    numerical_validity = (
        final_gradients_valid
        and parameters_valid
        and skipped_updates == 0
        and not profile_skipped
        and gradients_valid
    )

    recommended_candidate = (
        safe_headroom
        and numerical_validity
    )

    result = {
        **asdict(config),

        "effective_batch_size": (
            config.effective_batch_size
        ),

        "status": "completed",

        "iterations": benchmark_iterations,

        "parameter_memory_mib": (
            parameter_memory
        ),

        "gradient_memory_mib": (
            gradient_memory
        ),

        "optimizer_memory_mib": (
            optimizer_memory
        ),

        "forward_live_memory_increase_mib": (
            forward_memory_delta
        ),

        "profiling_peak_allocated_mib": (
            profiling_peak_allocated
        ),

        "profiling_peak_reserved_mib": (
            profiling_peak_reserved
        ),

        "peak_allocated_mib": (
            peak_allocated
        ),

        "peak_reserved_mib": (
            peak_reserved
        ),

        "minimum_sampled_free_vram_mib": (
            minimum_free_memory
        ),

        "gpu_latency": summarize_latencies(
            gpu_latencies
        ),

        "wall_latency": summarize_latencies(
            wall_latencies
        ),

        "images_per_second": (
            images_per_second
        ),

        "successful_updates": (
            successful_updates
        ),

        "skipped_updates": (
            skipped_updates
        ),

        "warmup_skipped_updates": (
            warmup_skipped
        ),

        "profile_skipped_update": (
            profile_skipped
        ),

        "first_loss": losses[0],

        "last_loss": losses[-1],

        "starting_temperature_c": (
            starting_temperature
        ),

        "peak_sampled_temperature_c": (
            max(temperatures)
        ),

        "safe_headroom": safe_headroom,

        "numerical_validity": (
            numerical_validity
        ),

        "recommended_candidate": (
            recommended_candidate
        ),

        "initial_memory": initial_memory,

        "model_memory": model_memory,

        "memory_snapshots": snapshots,

        "final_memory": final_memory,

        "allocation_retries_delta": (
            final_memory["allocation_retries"]
            - initial_memory["allocation_retries"]
        ),

        "oom_events_delta": (
            final_memory["oom_events"]
            - initial_memory["oom_events"]
        )
    }

    print("\nPerformance Results:")

    print(
        "Mean GPU Iteration:",
        f"{result['gpu_latency']['mean_ms']:.4f} ms"
    )

    print(
        "Mean Wall Iteration:",
        f"{result['wall_latency']['mean_ms']:.4f} ms"
    )

    print(
        "Training Throughput:",
        f"{images_per_second:.2f} images/sec"
    )

    print(
        "Peak Allocated VRAM:",
        f"{peak_allocated:.2f} MiB"
    )

    print(
        "Peak Reserved VRAM:",
        f"{peak_reserved:.2f} MiB"
    )

    print(
        "Minimum Sampled Free VRAM:",
        f"{minimum_free_memory:.2f} MiB"
    )

    print(
        "Successful Optimizer Updates:",
        successful_updates
    )

    print(
        "Skipped Optimizer Updates:",
        skipped_updates
    )

    print(
        "Peak Sampled Temperature:",
        f"{max(temperatures):.1f} C"
    )

    print(
        "Numerical Validity:",
        numerical_validity
    )

    print(
        "Recommended Candidate:",
        recommended_candidate
    )

    return result


# ============================================================
# 14. SAFE CONFIGURATION EXECUTION
# ============================================================

def run_configuration(
    config,
    warmup_iterations,
    benchmark_iterations
):

    result = None

    oom_message = None

    try:

        result = benchmark_configuration(
            config,
            warmup_iterations,
            benchmark_iterations
        )

    except torch.cuda.OutOfMemoryError as error:

        oom_message = str(error)

    # Leave exception scope before cleanup.

    cleanup_gpu()

    if oom_message is not None:

        print(
            f"\nCUDA OOM: {config.name}"
        )

        result = {
            **asdict(config),

            "effective_batch_size": (
                config.effective_batch_size
            ),

            "status": "out_of_memory",

            "error": oom_message
        }

    return result


# ============================================================
# 15. BASELINE BATCH SIZE SEARCH
# ============================================================

def search_batch_sizes(
    batch_sizes,
    warmup_iterations,
    benchmark_iterations,
    results
):

    print_header(
        "FP32 BASELINE BATCH SIZE SEARCH"
    )

    baseline_results = []

    for batch_size in batch_sizes:

        config = TrainingConfig(
            name=f"fp32_batch_{batch_size}",
            batch_size=batch_size
        )

        result = run_configuration(
            config,
            warmup_iterations,
            benchmark_iterations
        )

        baseline_results.append(result)

        results.append(result)

        if result["status"] != "completed":

            print(
                "Stopping baseline batch escalation."
            )

            break

        if not result["safe_headroom"]:

            print(
                "Minimum VRAM headroom reached."
            )

            break

        if not result["numerical_validity"]:

            print(
                "Numerical validation failed."
            )

            break

    return baseline_results


# ============================================================
# 16. OPTIMIZATION STRATEGY COMPARISON
# ============================================================

def compare_optimization_strategies(
    batch_size,
    warmup_iterations,
    benchmark_iterations,
    results
):

    print_header(
        "MEMORY OPTIMIZATION STRATEGY COMPARISON"
    )

    configurations = [

        TrainingConfig(
            name="fp32_reference",
            batch_size=batch_size
        ),

        TrainingConfig(
            name="fp32_channels_last",
            batch_size=batch_size,
            channels_last=True
        ),

        TrainingConfig(
            name="amp_fp16",
            batch_size=batch_size,
            precision="amp"
        ),

        TrainingConfig(
            name="amp_channels_last",
            batch_size=batch_size,
            precision="amp",
            channels_last=True
        ),

        TrainingConfig(
            name="fp32_checkpointing",
            batch_size=batch_size,
            activation_checkpointing=True
        ),

        TrainingConfig(
            name="amp_checkpointing",
            batch_size=batch_size,
            precision="amp",
            activation_checkpointing=True
        ),

        TrainingConfig(
            name="amp_all_optimizations",
            batch_size=batch_size,
            precision="amp",
            channels_last=True,
            activation_checkpointing=True
        )
    ]

    strategy_results = []

    for config in configurations:

        result = run_configuration(
            config,
            warmup_iterations,
            benchmark_iterations
        )

        strategy_results.append(result)

        results.append(result)

    return strategy_results


# ============================================================
# 17. GRADIENT ACCUMULATION COMPARISON
# ============================================================

def compare_gradient_accumulation(
    target_batch,
    warmup_iterations,
    benchmark_iterations,
    results
):

    print_header(
        "GRADIENT ACCUMULATION COMPARISON"
    )

    accumulation_results = []

    for accumulation_steps in [1, 2, 4]:

        if target_batch % accumulation_steps != 0:

            continue

        physical_batch = (
            target_batch
            // accumulation_steps
        )

        if physical_batch < 1:

            continue

        config = TrainingConfig(
            name=(
                f"accumulation_"
                f"{accumulation_steps}"
            ),

            batch_size=physical_batch,

            accumulation_steps=(
                accumulation_steps
            )
        )

        result = run_configuration(
            config,
            warmup_iterations,
            benchmark_iterations
        )

        accumulation_results.append(result)

        results.append(result)

    return accumulation_results


# ============================================================
# 18. OPTIMIZED BATCH SIZE SEARCH
# ============================================================

def search_optimized_batches(
    best_strategy,
    batch_sizes,
    warmup_iterations,
    benchmark_iterations,
    results
):

    print_header(
        "OPTIMIZED BATCH SIZE SEARCH"
    )

    optimized_results = []

    for batch_size in batch_sizes:

        config = TrainingConfig(
            name=(
                f"optimized_batch_"
                f"{batch_size}"
            ),

            batch_size=batch_size,

            precision=(
                best_strategy["precision"]
            ),

            channels_last=(
                best_strategy["channels_last"]
            ),

            activation_checkpointing=(
                best_strategy[
                    "activation_checkpointing"
                ]
            )
        )

        result = run_configuration(
            config,
            warmup_iterations,
            benchmark_iterations
        )

        optimized_results.append(result)

        results.append(result)

        if result["status"] != "completed":

            break

        if not result["safe_headroom"]:

            break

        if not result["numerical_validity"]:

            break

    return optimized_results


# ============================================================
# 19. STRATEGY COMPARISON SUMMARY
# ============================================================

def print_strategy_comparison(results):

    print_header(
        "OPTIMIZATION STRATEGY SUMMARY"
    )

    completed = [
        result
        for result in results
        if result["status"] == "completed"
    ]

    if not completed:

        return

    reference = next(
        (
            result
            for result in completed
            if result["name"] == "fp32_reference"
        ),
        None
    )

    print(
        f"{'Strategy':<26}"
        f"{'Images/s':>12}"
        f"{'Peak MiB':>12}"
        f"{'VRAM Saved':>14}"
        f"{'Speedup':>10}"
    )

    print("-" * 80)

    for result in completed:

        memory_saved = 0.0

        speedup = 0.0

        if reference is not None:

            memory_saved = (
                1
                - result["peak_allocated_mib"]
                / reference["peak_allocated_mib"]
            ) * 100

            speedup = (
                result["images_per_second"]
                / reference["images_per_second"]
            )

        print(
            f"{result['name']:<26}"
            f"{result['images_per_second']:>12.2f}"
            f"{result['peak_allocated_mib']:>12.2f}"
            f"{memory_saved:>13.2f}%"
            f"{speedup:>9.2f}x"
        )


# ============================================================
# 20. FINAL CONFIGURATION RECOMMENDATION
# ============================================================

def recommend_configuration(results):

    print_header(
        "AUTOMATIC CONFIGURATION RECOMMENDATION"
    )

    completed = [
        result
        for result in results
        if result["status"] == "completed"
    ]

    eligible = [
        result
        for result in completed
        if result["recommended_candidate"]
    ]

    if not eligible:

        print(
            "No configuration passed all "
            "recommendation criteria."
        )

        return None

    # Physical batch recommendations exclude
    # gradient accumulation configurations.

    physical_candidates = [
        result
        for result in eligible
        if result["accumulation_steps"] == 1
    ]

    if not physical_candidates:

        return None

    fastest = max(
        physical_candidates,
        key=lambda result: (
            result["images_per_second"]
        )
    )

    largest = max(
        physical_candidates,
        key=lambda result: (
            result["batch_size"],
            result["images_per_second"]
        )
    )

    lowest_memory = min(
        physical_candidates,
        key=lambda result: (
            result["peak_allocated_mib"]
        )
    )

    recommendation = {
        "fastest_tested_configuration": fastest,

        "largest_recommended_tested_batch": (
            largest
        ),

        "lowest_memory_configuration": (
            lowest_memory
        )
    }

    print(
        "Fastest Configuration:",
        fastest["name"]
    )

    print(
        "Recommended Physical Batch:",
        fastest["batch_size"]
    )

    print(
        "Recommended Precision:",
        fastest["precision"]
    )

    print(
        "Recommended Channels Last:",
        fastest["channels_last"]
    )

    print(
        "Recommended Checkpointing:",
        fastest["activation_checkpointing"]
    )

    print(
        "Measured Training Throughput:",
        f"{fastest['images_per_second']:.2f} images/sec"
    )

    print(
        "Peak Allocated VRAM:",
        f"{fastest['peak_allocated_mib']:.2f} MiB"
    )

    print(
        "Minimum Sampled Free VRAM:",
        f"{fastest['minimum_sampled_free_vram_mib']:.2f} MiB"
    )

    print(
        "\nLargest Recommended Tested Batch:",
        largest["batch_size"]
    )

    print(
        "Lowest Memory Configuration:",
        lowest_memory["name"]
    )

    print(
        "\nRecommendation is provisional "
        "until real-data training validation."
    )

    return recommendation


# ============================================================
# 21. COMPLETE PERFORMANCE SUMMARY
# ============================================================

def print_final_summary(results):

    print_header(
        "COMPLETE VRAM OPTIMIZATION SUMMARY"
    )

    print(
        f"{'Configuration':<27}"
        f"{'Batch':>7}"
        f"{'Eff.B':>7}"
        f"{'Img/s':>11}"
        f"{'MiB':>11}"
        f"{'Valid':>9}"
    )

    print("-" * 80)

    for result in results:

        if result["status"] != "completed":

            print(
                f"{result['name']:<27}"
                f"{result['batch_size']:>7}"
                f"  {result['status']}"
            )

            continue

        valid = (
            "YES"
            if result["recommended_candidate"]
            else "NO"
        )

        print(
            f"{result['name']:<27}"
            f"{result['batch_size']:>7}"
            f"{result['effective_batch_size']:>7}"
            f"{result['images_per_second']:>11.2f}"
            f"{result['peak_allocated_mib']:>11.2f}"
            f"{valid:>9}"
        )


# ============================================================
# 22. REPORT EXPORT
# ============================================================

def export_reports(
    results,
    recommendation,
    status,
    error_message
):

    print_header(
        "VRAM OPTIMIZATION REPORT EXPORT"
    )

    OUTPUT_PATH.mkdir(
        parents=True,
        exist_ok=True
    )

    stamp = datetime.now(
        timezone.utc
    ).strftime(
        "%Y%m%dT%H%M%S_%fZ"
    )

    prefix = (
        f"convnext_vram_optimization_{stamp}"
    )

    json_path = (
        OUTPUT_PATH / f"{prefix}.json"
    )

    csv_path = (
        OUTPUT_PATH / f"{prefix}.csv"
    )

    recommendation_path = (
        OUTPUT_PATH
        / f"{prefix}_recommended_config.json"
    )

    report = {
        "timestamp": timestamp(),

        "status": status,

        "error": error_message,

        "architecture": "TITAN ConvNeXt Tiny",

        "gpu": torch.cuda.get_device_name(
            DEVICE
        ),

        "pytorch_version": str(
            torch.__version__
        ),

        "image_size": IMAGE_SIZE,

        "temperature_limit_c": (
            TEMPERATURE_LIMIT
        ),

        "minimum_free_vram_mib": (
            MIN_FREE_VRAM_MIB
        ),

        "results": results,

        "recommendation": recommendation
    }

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

    records = []

    for result in results:

        records.append({
            "name": result["name"],

            "status": result["status"],

            "batch_size": result["batch_size"],

            "effective_batch_size": (
                result["effective_batch_size"]
            ),

            "precision": result["precision"],

            "channels_last": (
                result["channels_last"]
            ),

            "activation_checkpointing": (
                result["activation_checkpointing"]
            ),

            "accumulation_steps": (
                result["accumulation_steps"]
            ),

            "images_per_second": result.get(
                "images_per_second"
            ),

            "peak_allocated_mib": result.get(
                "peak_allocated_mib"
            ),

            "peak_reserved_mib": result.get(
                "peak_reserved_mib"
            ),

            "minimum_free_vram_mib": result.get(
                "minimum_sampled_free_vram_mib"
            ),

            "peak_temperature_c": result.get(
                "peak_sampled_temperature_c"
            ),

            "numerical_validity": result.get(
                "numerical_validity"
            ),

            "recommended_candidate": result.get(
                "recommended_candidate"
            )
        })

    if records:

        with csv_path.open(
            "w",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=list(
                    records[0].keys()
                )
            )

            writer.writeheader()

            writer.writerows(records)

        print("CSV Report:", csv_path)

    if recommendation is not None:

        best = recommendation[
            "fastest_tested_configuration"
        ]

        recommended_config = {
            "architecture": "convnext_tiny",

            "image_size": IMAGE_SIZE,

            "num_classes": NUM_CLASSES,

            "batch_size": best["batch_size"],

            "precision": best["precision"],

            "channels_last": (
                best["channels_last"]
            ),

            "activation_checkpointing": (
                best["activation_checkpointing"]
            ),

            "accumulation_steps": 1,

            "optimizer": "AdamW",

            "learning_rate": LEARNING_RATE,

            "weight_decay": WEIGHT_DECAY,

            "measured_images_per_second": (
                best["images_per_second"]
            ),

            "measured_peak_allocated_mib": (
                best["peak_allocated_mib"]
            ),

            "provisional": True
        }

        with recommendation_path.open(
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                recommended_config,
                file,
                indent=4,
                allow_nan=False
            )

        print(
            "Recommended Configuration:",
            recommendation_path
        )

    print("JSON Report:", json_path)

    print("Report Export: PASSED")


# ============================================================
# 23. MAIN EXECUTION
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "TITAN ConvNeXt VRAM Optimization Engine"
        )
    )

    parser.add_argument(
        "--quick",
        action="store_true"
    )

    parser.add_argument(
        "--max-batch",
        type=int,
        default=64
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

    if (
        args.max_batch <= 0
        or args.warmup <= 0
        or args.iterations <= 0
    ):

        parser.error(
            "Arguments must be positive."
        )

    if not torch.cuda.is_available():

        raise RuntimeError(
            "CUDA is required."
        )

    torch.cuda.set_device(DEVICE)

    torch.manual_seed(SEED)

    torch.cuda.manual_seed_all(SEED)

    torch.backends.cudnn.benchmark = False

    torch.backends.cuda.matmul.allow_tf32 = False

    torch.backends.cudnn.allow_tf32 = False

    batch_sizes = [
        batch_size
        for batch_size in DEFAULT_BATCH_SIZES
        if batch_size <= args.max_batch
    ]

    warmup_iterations = args.warmup

    benchmark_iterations = args.iterations

    if args.quick:

        batch_sizes = [
            size
            for size in [1, 2, 4, 8]
            if size <= args.max_batch
        ]

        warmup_iterations = 2

        benchmark_iterations = 3

    print_header(
        "CONVNEXT VRAM PROFILING ENGINE"
    )

    print(
        "GPU:",
        torch.cuda.get_device_name(DEVICE)
    )

    print(
        "PyTorch Version:",
        torch.__version__
    )

    print("Batch Sizes:", batch_sizes)

    print("Image Size:", IMAGE_SIZE)

    print(
        "Minimum Free VRAM:",
        f"{MIN_FREE_VRAM_MIB} MiB"
    )

    print(
        "Temperature Limit:",
        f"{TEMPERATURE_LIMIT} C"
    )

    print(
        "Warm-up Iterations:",
        warmup_iterations
    )

    print(
        "Measured Iterations:",
        benchmark_iterations
    )

    results = []

    recommendation = None

    status = "completed"

    error_message = None

    try:

        check_temperature()

        # ----------------------------------------------------
        # Phase A - Baseline batch size search
        # ----------------------------------------------------

        baseline_results = search_batch_sizes(
            batch_sizes,
            warmup_iterations,
            benchmark_iterations,
            results
        )

        eligible_baselines = [
            result
            for result in baseline_results
            if result.get(
                "recommended_candidate",
                False
            )
        ]

        if not eligible_baselines:

            raise SafetyStop(
                "No eligible FP32 baseline."
            )

        fastest_baseline = max(
            eligible_baselines,
            key=lambda result: (
                result["images_per_second"]
            )
        )

        comparison_batch = (
            fastest_baseline["batch_size"]
        )

        # ----------------------------------------------------
        # Phase B - Optimization strategy comparison
        # ----------------------------------------------------

        strategy_results = (
            compare_optimization_strategies(
                comparison_batch,
                warmup_iterations,
                benchmark_iterations,
                results
            )
        )

        print_strategy_comparison(
            strategy_results
        )

        eligible_strategies = [
            result
            for result in strategy_results
            if result.get(
                "recommended_candidate",
                False
            )
        ]

        if not eligible_strategies:

            raise SafetyStop(
                "No eligible optimization strategy."
            )

        best_strategy = max(
            eligible_strategies,
            key=lambda result: (
                result["images_per_second"]
            )
        )

        # ----------------------------------------------------
        # Phase C - Gradient accumulation comparison
        # ----------------------------------------------------

        compare_gradient_accumulation(
            comparison_batch,
            warmup_iterations,
            benchmark_iterations,
            results
        )

        # ----------------------------------------------------
        # Phase D - Optimized batch search
        # ----------------------------------------------------

        if not args.quick:

            search_optimized_batches(
                best_strategy,
                batch_sizes,
                warmup_iterations,
                benchmark_iterations,
                results
            )

    except SafetyStop as error:

        status = "safety_stop"

        error_message = str(error)

        print(
            "\nSAFETY STOP:",
            error_message
        )

    except KeyboardInterrupt:

        status = "interrupted"

        print(
            "\nBenchmark interrupted by user."
        )

    except Exception as error:

        status = "failed"

        error_message = str(error)

        raise

    finally:

        cleanup_gpu()

        print_final_summary(results)

        recommendation = (
            recommend_configuration(results)
        )

        export_reports(
            results,
            recommendation,
            status,
            error_message
        )

    print_header(
        "CONVNEXT VRAM OPTIMIZATION FINISHED"
    )

    print("Final Status:", status)

    if status == "completed":

        print(
            "TITAN - VRAM PROFILING AND "
            "BATCH SIZE OPTIMIZATION COMPLETED"
        )


if __name__ == "__main__":

    main()
