
from __future__ import annotations

import argparse
import gc
import json
import math
import random
import statistics
import subprocess
import sys
import time

from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import torch
import torch.nn as nn


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODELS_ROOT = PROJECT_ROOT / "src" / "models"

for directory in (PROJECT_ROOT, MODELS_ROOT):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))


from src.models.model_registry import build_model


OUTPUT_ROOT = (
    PROJECT_ROOT
    / "outputs"
    / "profiling"
    / "optimizer_benchmark"
)

MIB = 1024 ** 2

MODELS = (
    "convnext_tiny",
    "convnext_small",
    "swin_tiny",
    "swin_small",
)

IMPLEMENTATIONS = {
    "standard": {
        "foreach": False,
        "fused": False,
    },
    "foreach": {
        "foreach": True,
        "fused": False,
    },
    "fused": {
        "foreach": False,
        "fused": True,
    },
}


class OptimizerBenchmark:

    def __init__(
        self,
        model_name="convnext_tiny",
        batch_size=4,
        warmup=3,
        iterations=10,
        repeats=3,
        device="cuda:0",
        thermal_limit=80,
        min_free_vram=512,
        dpi=150,
    ):

        self.model_name = model_name
        self.batch_size = batch_size
        self.warmup = warmup
        self.iterations = iterations
        self.repeats = repeats
        self.device = torch.device(device)
        self.thermal_limit = thermal_limit
        self.min_free_vram = min_free_vram
        self.dpi = dpi

        self.validate_configuration()

        timestamp = datetime.now(
            timezone.utc
        ).strftime("%Y%m%dT%H%M%S_%fZ")

        self.output_dir = (
            OUTPUT_ROOT
            / model_name
            / timestamp
        )

        self.output_dir.mkdir(
            parents=True,
            exist_ok=False,
        )

        self.trials = []
        self.failures = []
        self.telemetry = []
        self.numerical_results = []
        self.generated_files = []

        self.parameter_count = None
        self.metrics = None

    # -----------------------------------------
    # Configuration
    # -----------------------------------------

    def validate_configuration(self):

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable.")

        if self.device.type != "cuda":
            raise ValueError("CUDA device required.")

        if self.device.index is None:
            self.device = torch.device(
                f"cuda:{torch.cuda.current_device()}"
            )

        if not (
            0 <= self.device.index
            < torch.cuda.device_count()
        ):
            raise ValueError("Invalid CUDA device.")

        if self.model_name not in MODELS:
            raise ValueError("Unsupported model.")

        if not 1 <= self.batch_size <= 8:
            raise ValueError("Batch size must be 1-8.")

        if not 1 <= self.warmup <= 10:
            raise ValueError("Warmup must be 1-10.")

        if not 3 <= self.iterations <= 50:
            raise ValueError("Iterations must be 3-50.")

        if not 2 <= self.repeats <= 5:
            raise ValueError("Repeats must be 2-5.")

        if not 50 <= self.thermal_limit <= 85:
            raise ValueError("Invalid thermal limit.")

        if self.min_free_vram < 512:
            raise ValueError(
                "Minimum free VRAM must be >= 512 MiB."
            )

        if self.dpi < 1:
            raise ValueError("DPI must be positive.")

    # -----------------------------------------
    # GPU safety
    # -----------------------------------------

    def synchronize(self):

        torch.cuda.synchronize(self.device)

    def check_safety(self, stage):

        free_bytes, total_bytes = (
            torch.cuda.mem_get_info(self.device)
        )

        free_mib = free_bytes / MIB

        if free_mib < self.min_free_vram:
            raise RuntimeError(
                f"SAFETY: insufficient free VRAM "
                f"({free_mib:.2f} MiB)."
            )

        properties = torch.cuda.get_device_properties(
            self.device
        )

        gpu_uuid = getattr(
            properties,
            "uuid",
            None,
        )

        if gpu_uuid:
            selector = str(gpu_uuid)

            if not selector.startswith("GPU-"):
                selector = f"GPU-{selector}"
        else:
            selector = str(self.device.index)

        command = [
            "nvidia-smi",
            f"--id={selector}",
            "--query-gpu=temperature.gpu",
            "--format=csv,noheader,nounits",
        ]

        try:
            result = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=5,
                check=True,
            )

            temperature = float(
                result.stdout.strip()
            )

            if not math.isfinite(temperature):
                raise ValueError(
                    "Invalid temperature."
                )

        except (
            OSError,
            ValueError,
            subprocess.SubprocessError,
        ) as error:

            raise RuntimeError(
                "SAFETY: GPU telemetry unavailable."
            ) from error

        self.telemetry.append({
            "stage": stage,
            "timestamp": datetime.now(
                timezone.utc
            ).isoformat(),
            "temperature_c": temperature,
            "free_vram_mib": free_mib,
            "total_vram_mib": total_bytes / MIB,
        })

        if temperature >= self.thermal_limit:
            raise RuntimeError(
                f"SAFETY: temperature "
                f"{temperature:.1f} C."
            )

    def cleanup(self):

        gc.collect()

        self.synchronize()

        torch.cuda.empty_cache()

    # -----------------------------------------
    # Optimizer construction
    # -----------------------------------------

    @staticmethod
    def build_optimizer(parameters, implementation):

        return torch.optim.AdamW(
            parameters,
            lr=1e-4,
            weight_decay=0.05,
            betas=(0.9, 0.999),
            eps=1e-8,
            **IMPLEMENTATIONS[implementation],
        )

    # -----------------------------------------
    # Numerical equivalence test
    # -----------------------------------------

    def numerical_test(self, implementation):

        parameters = []
        reference_parameters = []

        optimizer = None
        reference_optimizer = None

        try:

            generator = torch.Generator(
                device="cpu"
            ).manual_seed(42)

            gradients = []

            for shape in (
                (256, 256),
                (128, 64),
                (1024,),
                (64,),
            ):

                initial = torch.randn(
                    shape,
                    generator=generator,
                    dtype=torch.float32,
                )

                parameters.append(
                    nn.Parameter(
                        initial.to(self.device)
                    )
                )

                reference_parameters.append(
                    nn.Parameter(
                        initial.to(self.device)
                    )
                )

                gradients.append(
                    torch.randn(
                        shape,
                        generator=generator,
                    ).to(self.device)
                )

            optimizer = self.build_optimizer(
                parameters,
                implementation,
            )

            reference_optimizer = (
                self.build_optimizer(
                    reference_parameters,
                    "standard",
                )
            )

            for step in range(5):

                for parameter, reference, gradient in zip(
                    parameters,
                    reference_parameters,
                    gradients,
                ):

                    current_gradient = (
                        gradient * (1 + step * 0.1)
                    )

                    parameter.grad = (
                        current_gradient.clone()
                    )

                    reference.grad = (
                        current_gradient.clone()
                    )

                optimizer.step()
                reference_optimizer.step()

            self.synchronize()

            max_parameter_error = 0.0
            max_state_error = 0.0
            passed = True

            for parameter, reference in zip(
                parameters,
                reference_parameters,
            ):

                error = (
                    parameter.detach()
                    - reference.detach()
                ).abs().max().item()

                max_parameter_error = max(
                    max_parameter_error,
                    error,
                )

                passed = passed and torch.allclose(
                    parameter,
                    reference,
                    rtol=1e-5,
                    atol=1e-6,
                )

                state = optimizer.state[parameter]

                reference_state = (
                    reference_optimizer.state[reference]
                )

                for key in (
                    "exp_avg",
                    "exp_avg_sq",
                ):

                    error = (
                        state[key]
                        - reference_state[key]
                    ).abs().max().item()

                    max_state_error = max(
                        max_state_error,
                        error,
                    )

                    passed = passed and torch.allclose(
                        state[key],
                        reference_state[key],
                        rtol=1e-5,
                        atol=1e-6,
                    )

                passed = passed and (
                    state["step"].item()
                    == reference_state["step"].item()
                )

            return {
                "implementation": implementation,
                "status": (
                    "passed" if passed else "failed"
                ),
                "steps": 5,
                "max_parameter_absolute_error":
                    max_parameter_error,
                "max_state_absolute_error":
                    max_state_error,
                "rtol": 1e-5,
                "atol": 1e-6,
            }

        finally:

            optimizer = None
            reference_optimizer = None

            parameters.clear()
            reference_parameters.clear()

    # -----------------------------------------
    # Model initialization
    # -----------------------------------------

    def prepare_model(self):

        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)

        model = build_model(
            model_name=self.model_name,
            num_classes=100,
            image_size=32,
            drop_path_rate=0.1,
            device=str(self.device),
        )

        model.train()

        self.parameter_count = sum(
            parameter.numel()
            for parameter in model.parameters()
        )

        images = torch.randn(
            self.batch_size,
            3,
            32,
            32,
            device=self.device,
            dtype=torch.float32,
        )

        labels = torch.randint(
            0,
            100,
            (self.batch_size,),
            device=self.device,
            dtype=torch.long,
        )

        criterion = nn.CrossEntropyLoss(
            label_smoothing=0.1
        )

        return model, images, labels, criterion

    # -----------------------------------------
    # Training workload
    # -----------------------------------------

    @staticmethod
    def forward_backward(
        model,
        optimizer,
        criterion,
        images,
        labels,
    ):

        optimizer.zero_grad(
            set_to_none=True
        )

        logits = model(images)

        loss = criterion(
            logits,
            labels,
        )

        loss.backward()

        return loss.detach()

    def validate_loss(self, loss):

        if not torch.isfinite(loss).item():
            raise RuntimeError(
                "Non-finite diagnostic loss."
            )

    # -----------------------------------------
    # Optimizer benchmark trial
    # -----------------------------------------

    def run_trial(
        self,
        implementation,
        repeat,
        execution_order,
    ):

        model = None
        optimizer = None
        images = None
        labels = None
        criterion = None
        loss = None

        self.cleanup()

        self.check_safety(
            f"{implementation}_preflight"
        )

        try:

            (
                model,
                images,
                labels,
                criterion,
            ) = self.prepare_model()

            optimizer = self.build_optimizer(
                model.parameters(),
                implementation,
            )

            # Initialize optimizer states before
            # steady-state performance measurement.

            for _ in range(self.warmup):

                loss = self.forward_backward(
                    model,
                    optimizer,
                    criterion,
                    images,
                    labels,
                )

                optimizer.step()

                self.synchronize()

                self.validate_loss(loss)

                self.check_safety(
                    f"{implementation}_warmup"
                )

            start_event = torch.cuda.Event(
                enable_timing=True
            )

            end_event = torch.cuda.Event(
                enable_timing=True
            )

            start_event.record()
            end_event.record()

            self.synchronize()

            # Experiment A:
            # Isolated optimizer update timing.

            optimizer_wall_times = []
            optimizer_cuda_times = []
            optimizer_peak_memory = []
            optimizer_extra_memory = []

            for index in range(self.iterations):

                loss = self.forward_backward(
                    model,
                    optimizer,
                    criterion,
                    images,
                    labels,
                )

                self.synchronize()

                self.validate_loss(loss)

                self.check_safety(
                    f"{implementation}_optimizer_{index}"
                )

                before = torch.cuda.memory_allocated(
                    self.device
                )

                torch.cuda.reset_peak_memory_stats(
                    self.device
                )

                start_event.record()

                wall_start = time.perf_counter()

                optimizer.step()

                end_event.record()

                self.synchronize()

                wall_ms = (
                    time.perf_counter()
                    - wall_start
                ) * 1000

                event_ms = start_event.elapsed_time(
                    end_event
                )

                peak = torch.cuda.max_memory_allocated(
                    self.device
                )

                optimizer_wall_times.append(
                    wall_ms
                )

                optimizer_cuda_times.append(
                    event_ms
                )

                optimizer_peak_memory.append(
                    peak / MIB
                )

                optimizer_extra_memory.append(
                    max(0, peak - before) / MIB
                )

                self.check_safety(
                    f"{implementation}_optimizer_done"
                )

            # Experiment B:
            # Complete training iteration timing.
            # No synchronization between stages.

            full_wall_times = []
            full_cuda_times = []
            full_peak_memory = []
            full_reserved_memory = []

            for index in range(self.iterations):

                self.check_safety(
                    f"{implementation}_full_{index}"
                )

                self.synchronize()

                torch.cuda.reset_peak_memory_stats(
                    self.device
                )

                start_event.record()

                wall_start = time.perf_counter()

                loss = self.forward_backward(
                    model,
                    optimizer,
                    criterion,
                    images,
                    labels,
                )

                optimizer.step()

                end_event.record()

                self.synchronize()

                wall_ms = (
                    time.perf_counter()
                    - wall_start
                ) * 1000

                event_ms = start_event.elapsed_time(
                    end_event
                )

                full_wall_times.append(
                    wall_ms
                )

                full_cuda_times.append(
                    event_ms
                )

                full_peak_memory.append(
                    torch.cuda.max_memory_allocated(
                        self.device
                    ) / MIB
                )

                full_reserved_memory.append(
                    torch.cuda.max_memory_reserved(
                        self.device
                    ) / MIB
                )

                self.validate_loss(loss)

                self.check_safety(
                    f"{implementation}_full_done"
                )

            median_full = statistics.median(
                full_wall_times
            )

            return {
                "implementation": implementation,
                "repeat": repeat,
                "execution_order": execution_order,
                "batch_size": self.batch_size,
                "iterations": self.iterations,

                "median_optimizer_wall_ms":
                    statistics.median(
                        optimizer_wall_times
                    ),

                "median_optimizer_cuda_ms":
                    statistics.median(
                        optimizer_cuda_times
                    ),

                "optimizer_wall_std_ms":
                    statistics.stdev(
                        optimizer_wall_times
                    ),

                "optimizer_peak_allocated_mib":
                    max(optimizer_peak_memory),

                "optimizer_incremental_peak_mib":
                    max(optimizer_extra_memory),

                "median_training_wall_ms":
                    median_full,

                "median_training_cuda_ms":
                    statistics.median(
                        full_cuda_times
                    ),

                "training_images_per_second":
                    self.batch_size
                    / (median_full / 1000),

                "training_peak_allocated_mib":
                    max(full_peak_memory),

                "training_peak_reserved_mib":
                    max(full_reserved_memory),

                "final_diagnostic_loss":
                    float(loss.item()),
            }

        finally:

            optimizer = None
            model = None
            criterion = None
            images = None
            labels = None
            loss = None

            self.cleanup()

    # -----------------------------------------
    # Compatibility testing
    # -----------------------------------------

    def test_implementations(self):

        eligible = []

        for implementation in IMPLEMENTATIONS:

            self.check_safety(
                f"{implementation}_numerical_test"
            )

            try:

                result = self.numerical_test(
                    implementation
                )

            except torch.OutOfMemoryError:
                raise

            except Exception as error:

                result = {
                    "implementation": implementation,
                    "status": "error",
                    "error_type": type(error).__name__,
                    "error": str(error),
                }

            self.numerical_results.append(
                result
            )

            self.cleanup()

            print(
                f"[NUMERICAL TEST] "
                f"{implementation}: "
                f"{result['status']}"
            )

            if result["status"] == "passed":
                eligible.append(implementation)

        if "standard" not in eligible:
            raise RuntimeError(
                "Standard AdamW reference test failed."
            )

        return eligible

    # -----------------------------------------
    # Experiment execution
    # -----------------------------------------

    def run_experiments(self, eligible):

        rng = random.Random(42)

        execution_order = 0

        for repeat in range(
            1,
            self.repeats + 1,
        ):

            order = list(eligible)

            rng.shuffle(order)

            for implementation in order:

                execution_order += 1

                print(
                    f"\n[TRIAL {execution_order}] "
                    f"{implementation} "
                    f"| Repeat {repeat}"
                )

                try:

                    trial = self.run_trial(
                        implementation,
                        repeat,
                        execution_order,
                    )

                except torch.OutOfMemoryError:
                    raise

                except Exception as error:

                    if str(error).startswith("SAFETY:"):
                        raise

                    if implementation == "standard":
                        raise

                    self.failures.append({
                        "implementation": implementation,
                        "repeat": repeat,
                        "error_type": type(error).__name__,
                        "error": str(error),
                    })

                    print(f"[FAILED] {error}")

                    continue

                self.trials.append(trial)

                print(
                    f"Optimizer: "
                    f"{trial['median_optimizer_wall_ms']:.3f} ms"
                )

                print(
                    f"Training throughput: "
                    f"{trial['training_images_per_second']:.2f}"
                    " images/sec"
                )

                print(
                    f"Peak allocated: "
                    f"{trial['training_peak_allocated_mib']:.2f}"
                    " MiB"
                )

    # -----------------------------------------
    # Aggregate statistics
    # -----------------------------------------

    def aggregate_results(self):

        frame = pd.DataFrame(self.trials)

        if frame.empty:
            raise RuntimeError(
                "No successful benchmark trials."
            )

        metrics = frame.groupby(
            "implementation",
            as_index=False,
        ).agg(

            successful_repeats=(
                "repeat",
                "count",
            ),

            optimizer_wall_ms=(
                "median_optimizer_wall_ms",
                "median",
            ),

            optimizer_cuda_ms=(
                "median_optimizer_cuda_ms",
                "median",
            ),

            optimizer_incremental_peak_mib=(
                "optimizer_incremental_peak_mib",
                "max",
            ),

            training_wall_ms=(
                "median_training_wall_ms",
                "median",
            ),

            training_images_per_second=(
                "training_images_per_second",
                "median",
            ),

            training_peak_allocated_mib=(
                "training_peak_allocated_mib",
                "max",
            ),

            training_peak_reserved_mib=(
                "training_peak_reserved_mib",
                "max",
            ),
        )

        baseline = metrics.loc[
            metrics["implementation"] == "standard"
        ]

        if baseline.empty:
            raise RuntimeError(
                "Standard baseline unavailable."
            )

        baseline = baseline.iloc[0]

        metrics["optimizer_speedup"] = (
            baseline["optimizer_wall_ms"]
            / metrics["optimizer_wall_ms"]
        )

        metrics["training_speedup"] = (
            baseline["training_wall_ms"]
            / metrics["training_wall_ms"]
        )

        metrics["training_time_reduction_pct"] = (
            1
            - metrics["training_wall_ms"]
            / baseline["training_wall_ms"]
        ) * 100

        metrics["throughput_improvement_pct"] = (
            metrics["training_images_per_second"]
            / baseline["training_images_per_second"]
            - 1
        ) * 100

        metrics["additional_peak_memory_mib"] = (
            metrics["training_peak_allocated_mib"]
            - baseline["training_peak_allocated_mib"]
        )

        metrics["eligible_for_selection"] = (
            metrics["successful_repeats"]
            == self.repeats
        )

        return metrics.sort_values(
            "training_wall_ms"
        ).reset_index(drop=True)

    # -----------------------------------------
    # Export utilities
    # -----------------------------------------

    def export_csv(self, frame, filename):

        path = self.output_dir / filename

        frame.to_csv(
            path,
            index=False,
        )

        self.generated_files.append(str(path))

    def save_figure(self, figure, filename):

        path = self.output_dir / filename

        figure.savefig(
            path,
            dpi=self.dpi,
            bbox_inches="tight",
            facecolor="white",
        )

        plt.close(figure)

        self.generated_files.append(str(path))

    # -----------------------------------------
    # Visualization
    # -----------------------------------------

    def draw_metric(
        self,
        axis,
        column,
        title,
        ylabel,
    ):

        frame = self.metrics

        axis.bar(
            frame["implementation"],
            frame[column],
        )

        axis.set_title(title)
        axis.set_ylabel(ylabel)

        axis.grid(
            axis="y",
            alpha=0.25,
        )

    def generate_plots(self):

        specifications = [

            (
                "optimizer_wall_ms",
                "Optimizer Update Time",
                "Milliseconds",
                "01_optimizer_execution_time.png",
            ),

            (
                "training_wall_ms",
                "Complete Training Iteration",
                "Milliseconds",
                "02_training_iteration_time.png",
            ),

            (
                "training_images_per_second",
                "Training Throughput",
                "Images per second",
                "03_training_throughput.png",
            ),

            (
                "training_peak_allocated_mib",
                "Peak Allocated GPU Memory",
                "MiB",
                "04_peak_gpu_memory.png",
            ),

            (
                "optimizer_incremental_peak_mib",
                "Optimizer Additional Peak Memory",
                "MiB",
                "05_optimizer_memory_overhead.png",
            ),

            (
                "training_speedup",
                "Training Speedup vs Standard",
                "Speedup (x)",
                "06_training_speedup.png",
            ),
        ]

        for column, title, ylabel, filename in (
            specifications
        ):

            figure, axis = plt.subplots(
                figsize=(9, 6)
            )

            self.draw_metric(
                axis,
                column,
                title,
                ylabel,
            )

            figure.tight_layout()

            self.save_figure(
                figure,
                filename,
            )

        figure, axes = plt.subplots(
            3,
            2,
            figsize=(17, 15),
        )

        figure.suptitle(
            f"TITAN - {self.model_name} "
            "AdamW Optimization",
            fontsize=20,
            fontweight="bold",
        )

        for axis, specification in zip(
            axes.flat,
            specifications,
        ):

            column, title, ylabel, _ = (
                specification
            )

            self.draw_metric(
                axis,
                column,
                title,
                ylabel,
            )

        figure.tight_layout(
            rect=(0, 0, 1, 0.96)
        )

        self.save_figure(
            figure,
            "optimizer_benchmark_dashboard.png",
        )

    # -----------------------------------------
    # Summary generation
    # -----------------------------------------

    def generate_summary(self, eligible):

        candidates = self.metrics.loc[
            self.metrics["eligible_for_selection"]
        ]

        fastest = None
        recommendation = "standard"

        if not candidates.empty:

            fastest = json.loads(
                candidates.iloc[[0]].to_json(
                    orient="records"
                )
            )[0]

            # Require at least 5% measured training
            # time reduction before recommending
            # a non-standard implementation.

            if (
                fastest["implementation"] != "standard"
                and fastest[
                    "training_time_reduction_pct"
                ] >= 5
            ):

                recommendation = fastest[
                    "implementation"
                ]

        planned_trials = (
            len(eligible) * self.repeats
        )

        all_implementations_tested = (
            len(eligible) == len(IMPLEMENTATIONS)
        )

        status = (
            "completed"
            if (
                len(self.trials) == planned_trials
                and all_implementations_tested
            )
            else "partial"
        )

        summary_path = (
            self.output_dir
            / "optimizer_benchmark_summary.json"
        )

        summary = {
            "status": status,
            "model_name": self.model_name,
            "parameter_count": self.parameter_count,

            "configuration": {
                "device": str(self.device),
                "gpu_name": torch.cuda.get_device_name(
                    self.device
                ),
                "batch_size": self.batch_size,
                "precision": "float32",
                "warmup": self.warmup,
                "iterations": self.iterations,
                "repeats": self.repeats,
                "learning_rate": 1e-4,
                "weight_decay": 0.05,
                "thermal_limit_c":
                    self.thermal_limit,
                "min_free_vram_mib":
                    self.min_free_vram,
            },

            "planned_trials": planned_trials,

            "successful_trials": len(self.trials),

            "numerical_tests":
                self.numerical_results,

            "failed_trials":
                self.failures,

            "implementation_metrics": json.loads(
                self.metrics.to_json(
                    orient="records"
                )
            ),

            "fastest_eligible_implementation":
                fastest,

            "provisional_recommendation":
                recommendation,

            "maximum_sampled_temperature_c":
                max(
                    row["temperature_c"]
                    for row in self.telemetry
                ),

            "minimum_sampled_free_vram_mib":
                min(
                    row["free_vram_mib"]
                    for row in self.telemetry
                ),

            "generated_files":
                self.generated_files
                + [str(summary_path)],

            "notes": [
                "Synthetic CIFAR-100-shaped inputs.",
                "Identical initial seeds across trials.",
                "Optimizer states initialized during warmup.",
                "Numerical equivalence tested on small tensors.",
                "Numerical tests do not prove identical convergence.",
                "Isolated optimizer and full iteration timings "
                "are measured separately.",
                "No data loading or host transfers are timed.",
                "Uniform weight decay is used for comparison.",
                "The full TITAN training pipeline is not used.",
                "Thermal and memory safety checks are periodic.",
                "The recommendation requires at least five "
                "percent training time reduction.",
                "No training configuration is modified.",
                "Existing checkpoints remain untouched.",
            ],
        }

        summary_path.write_text(
            json.dumps(
                summary,
                indent=4,
                allow_nan=False,
            ),
            encoding="utf-8",
        )

        self.generated_files.append(
            str(summary_path)
        )

        return summary

    # -----------------------------------------
    # Central execution
    # -----------------------------------------

    def run(self):

        print("\n" + "=" * 70)

        print(
            "TITAN - ADAMW OPTIMIZER BENCHMARK"
        )

        print("=" * 70)

        print(f"Model: {self.model_name}")
        print(f"Batch size: {self.batch_size}")
        print(f"Device: {self.device}")

        with torch.cuda.device(self.device):

            self.check_safety("initial_preflight")

            eligible = self.test_implementations()

            self.run_experiments(eligible)

        self.metrics = self.aggregate_results()

        self.export_csv(
            pd.DataFrame(self.trials),
            "optimizer_benchmark_trials.csv",
        )

        self.export_csv(
            self.metrics,
            "optimizer_benchmark_metrics.csv",
        )

        self.export_csv(
            pd.DataFrame(self.numerical_results),
            "optimizer_numerical_tests.csv",
        )

        self.export_csv(
            pd.DataFrame(self.telemetry),
            "gpu_safety_telemetry.csv",
        )

        self.generate_plots()

        summary = self.generate_summary(
            eligible
        )

        print("\n" + "=" * 70)

        print("OPTIMIZER BENCHMARK SUMMARY")

        print("=" * 70)

        columns = [
            "implementation",
            "optimizer_wall_ms",
            "training_wall_ms",
            "training_images_per_second",
            "training_peak_allocated_mib",
            "optimizer_speedup",
            "training_speedup",
        ]

        print(
            self.metrics[columns].to_string(
                index=False,
                float_format=lambda value:
                    f"{value:.3f}",
            )
        )

        print(
            "\nProvisional recommendation: "
            f"{summary['provisional_recommendation']}"
        )

        print(
            "Maximum sampled temperature: "
            f"{summary['maximum_sampled_temperature_c']:.1f} C"
        )

        print(
            "Successful trials: "
            f"{summary['successful_trials']}"
            f"/{summary['planned_trials']}"
        )

        print(
            f"Status: {summary['status']}"
        )

        print(
            f"Generated files: "
            f"{len(self.generated_files)}"
        )

        print(
            f"Output directory:\n"
            f"{self.output_dir}"
        )

        return summary


def main():

    parser = argparse.ArgumentParser(
        description="TITAN AdamW Optimizer Benchmark"
    )

    parser.add_argument(
        "--model",
        choices=MODELS,
        default="convnext_tiny",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--warmup",
        type=int,
        default=3,
    )

    parser.add_argument(
        "--iterations",
        type=int,
        default=10,
    )

    parser.add_argument(
        "--repeats",
        type=int,
        default=3,
    )

    parser.add_argument(
        "--device",
        default="cuda:0",
    )

    parser.add_argument(
        "--thermal-limit",
        type=float,
        default=80,
    )

    parser.add_argument(
        "--min-free-vram",
        type=int,
        default=512,
    )

    parser.add_argument(
        "--dpi",
        type=int,
        default=150,
    )

    args = parser.parse_args()

    benchmark = OptimizerBenchmark(
        model_name=args.model,
        batch_size=args.batch_size,
        warmup=args.warmup,
        iterations=args.iterations,
        repeats=args.repeats,
        device=args.device,
        thermal_limit=args.thermal_limit,
        min_free_vram=args.min_free_vram,
        dpi=args.dpi,
    )

    summary = benchmark.run()

    if summary["status"] != "completed":
        sys.exit(1)


if __name__ == "__main__":
    main()
