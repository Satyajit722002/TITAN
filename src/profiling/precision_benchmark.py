
from __future__ import annotations

import argparse
import gc
import json
import random
import statistics
import sys
import time

from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODELS_ROOT = PROJECT_ROOT / "src" / "models"

for directory in (PROJECT_ROOT, MODELS_ROOT):

    if str(directory) not in sys.path:

        sys.path.insert(0, str(directory))


from src.profiling.optimizer_benchmark import (
    OptimizerBenchmark,
    MODELS,
    IMPLEMENTATIONS,
)


OUTPUT_ROOT = (
    PROJECT_ROOT
    / "outputs"
    / "profiling"
    / "precision_benchmark"
)

MIB = 1024 ** 2

PRECISIONS = (
    "fp32",
    "amp_fp16",
)


class PrecisionBenchmark(OptimizerBenchmark):

    def __init__(
        self,
        model_name="convnext_tiny",
        batch_size=4,
        warmup=3,
        iterations=10,
        repeats=3,
        optimizer_name="standard",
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

        self.optimizer_name = optimizer_name

        self.validate_configuration()

        if optimizer_name not in IMPLEMENTATIONS:

            raise ValueError(
                "Unsupported optimizer implementation."
            )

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
        self.iteration_records = []
        self.failures = []
        self.telemetry = []
        self.numerical_results = []
        self.generated_files = []

        self.parameter_count = None
        self.metrics = None

    # -----------------------------------------
    # Precision configuration
    # -----------------------------------------

    def autocast_context(self, precision):

        return torch.autocast(
            device_type="cuda",
            dtype=torch.float16,
            enabled=(precision == "amp_fp16"),
        )

    @staticmethod
    def build_scaler(precision):

        return torch.amp.GradScaler(
            "cuda",
            enabled=(precision == "amp_fp16"),
            init_scale=128.0,
            growth_factor=2.0,
            backoff_factor=0.5,
            growth_interval=2000,
        )

    # -----------------------------------------
    # Numerical comparison
    # -----------------------------------------

    def capture_numerical_snapshot(
        self,
        precision,
    ):

        model = None
        images = None
        labels = None
        criterion = None

        self.cleanup()

        self.check_safety(
            f"{precision}_numerical_preflight"
        )

        try:

            (
                model,
                images,
                labels,
                criterion,
            ) = self.prepare_model()

            # Disable stochastic depth and dropout
            # for the controlled numerical comparison.

            model.eval()

            model.zero_grad(
                set_to_none=True
            )

            scaler = self.build_scaler(
                precision
            )

            optimizer = self.build_optimizer(
                model.parameters(),
                self.optimizer_name,
            )

            with self.autocast_context(
                precision
            ):

                logits = model(images)

                loss = criterion(
                    logits,
                    labels,
                )

            scaler.scale(loss).backward()

            scaler.unscale_(optimizer)

            self.synchronize()

            gradients = {}

            finite_gradients = True

            for name, parameter in (
                model.named_parameters()
            ):

                if parameter.grad is None:

                    continue

                gradient = (
                    parameter.grad
                    .detach()
                    .float()
                    .cpu()
                )

                gradients[name] = gradient

                if not torch.isfinite(
                    gradient
                ).all().item():

                    finite_gradients = False

            snapshot = {

                "logits":
                    logits.detach().float().cpu(),

                "loss":
                    float(loss.detach().item()),

                "gradients":
                    gradients,

                "finite_gradients":
                    finite_gradients,

                "finite_logits":
                    bool(
                        torch.isfinite(logits)
                        .all()
                        .item()
                    ),

                "finite_loss":
                    bool(
                        torch.isfinite(loss)
                        .item()
                    ),
            }

            self.check_safety(
                f"{precision}_numerical_complete"
            )

            return snapshot

        finally:

            model = None
            images = None
            labels = None
            criterion = None

    @staticmethod
    def tensor_error(reference, candidate):

        difference = (
            candidate.double()
            - reference.double()
        )

        reference_norm = (
            torch.linalg.vector_norm(
                reference.double()
            ).item()
        )

        difference_norm = (
            torch.linalg.vector_norm(
                difference
            ).item()
        )

        return {

            "mean_absolute_error":

                difference.abs().mean().item(),

            "maximum_absolute_error":

                difference.abs().max().item(),

            "root_mean_squared_error":

                difference.square()
                .mean()
                .sqrt()
                .item(),

            "relative_l2_error":

                difference_norm
                / max(reference_norm, 1e-12),
        }

    def numerical_comparison(self):

        reference = (
            self.capture_numerical_snapshot(
                "fp32"
            )
        )

        self.cleanup()

        candidate = (
            self.capture_numerical_snapshot(
                "amp_fp16"
            )
        )

        self.cleanup()

        for name, snapshot in (
            ("fp32", reference),
            ("amp_fp16", candidate),
        ):

            if not all((

                snapshot["finite_gradients"],

                snapshot["finite_logits"],

                snapshot["finite_loss"],
            )):

                raise RuntimeError(
                    f"Non-finite numerical "
                    f"snapshot: {name}"
                )

        reference_names = set(
            reference["gradients"]
        )

        candidate_names = set(
            candidate["gradients"]
        )

        if reference_names != candidate_names:

            raise RuntimeError(
                "Gradient parameter sets differ."
            )

        if not reference_names:

            raise RuntimeError(
                "No gradients were captured."
            )

        difference_squared = 0.0

        reference_squared = 0.0

        maximum_gradient_error = 0.0

        gradient_elements = 0

        for name in sorted(reference_names):

            ref_gradient = (
                reference["gradients"][name]
                .double()
            )

            amp_gradient = (
                candidate["gradients"][name]
                .double()
            )

            difference = (
                amp_gradient - ref_gradient
            )

            difference_squared += (
                difference.square().sum().item()
            )

            reference_squared += (
                ref_gradient.square().sum().item()
            )

            maximum_gradient_error = max(

                maximum_gradient_error,

                difference.abs().max().item(),
            )

            gradient_elements += (
                difference.numel()
            )

        relative_gradient_error = (

            difference_squared ** 0.5

            / max(
                reference_squared ** 0.5,
                1e-12,
            )
        )

        logits_error = self.tensor_error(

            reference["logits"],

            candidate["logits"],
        )

        agreement = (

            reference["logits"].argmax(dim=1)

            == candidate["logits"].argmax(dim=1)

        ).float().mean().item() * 100

        result = {

            "status": "finite_comparison_completed",

            "reference_precision": "fp32",

            "candidate_precision": "amp_fp16",

            "fp32_loss": reference["loss"],

            "amp_loss": candidate["loss"],

            "absolute_loss_difference":

                abs(
                    candidate["loss"]
                    - reference["loss"]
                ),

            "logits_error": logits_error,

            "prediction_agreement_pct":
                agreement,

            "gradient_relative_l2_error":
                relative_gradient_error,

            "gradient_maximum_absolute_error":
                maximum_gradient_error,

            "gradient_elements":
                gradient_elements,

            "gradient_parameter_tensors":
                len(reference_names),

            "finite_gradients": True,
        }

        self.numerical_results.append(
            result
        )

        print(
            "\n[NUMERICAL COMPARISON]"
        )

        print(
            f"Logits relative L2 error: "
            f"{logits_error['relative_l2_error']:.8f}"
        )

        print(
            f"Gradient relative L2 error: "
            f"{relative_gradient_error:.8f}"
        )

        print(
            f"Prediction agreement: "
            f"{agreement:.2f}%"
        )

        return result

    # -----------------------------------------
    # Complete training iteration
    # -----------------------------------------

    def training_iteration(
        self,
        model,
        optimizer,
        criterion,
        scaler,
        images,
        labels,
        precision,
    ):

        optimizer.zero_grad(
            set_to_none=True
        )

        with self.autocast_context(
            precision
        ):

            logits = model(images)

            loss = criterion(
                logits,
                labels,
            )

        scaler.scale(loss).backward()

        scaler.step(optimizer)

        scaler.update()

        return loss.detach()

    # -----------------------------------------
    # Benchmark trial
    # -----------------------------------------

    def run_precision_trial(
        self,
        precision,
        repeat,
        execution_order,
    ):

        model = None
        optimizer = None
        scaler = None
        criterion = None
        images = None
        labels = None
        loss = None
        hook_handle = None

        self.cleanup()

        self.check_safety(
            f"{precision}_preflight"
        )

        records = []

        try:

            (
                model,
                images,
                labels,
                criterion,
            ) = self.prepare_model()

            optimizer = self.build_optimizer(
                model.parameters(),
                self.optimizer_name,
            )

            scaler = self.build_scaler(
                precision
            )

            optimizer_calls = 0

            def count_optimizer_call(
                optimizer,
                args,
                kwargs,
            ):

                nonlocal optimizer_calls

                optimizer_calls += 1

            hook_handle = (
                optimizer.register_step_post_hook(
                    count_optimizer_call
                )
            )

            warmup_scale_reductions = 0

            # Initialize optimizer states and
            # stabilize CUDA execution.

            for index in range(self.warmup):

                scale_before = scaler.get_scale()

                loss = self.training_iteration(

                    model,

                    optimizer,

                    criterion,

                    scaler,

                    images,

                    labels,

                    precision,
                )

                self.synchronize()

                scale_after = scaler.get_scale()

                if scale_after < scale_before:

                    warmup_scale_reductions += 1

                self.validate_loss(loss)

                self.check_safety(
                    f"{precision}_warmup_{index}"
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

            # Steady-state benchmark.

            for index in range(
                1,
                self.iterations + 1,
            ):

                self.check_safety(
                    f"{precision}_iteration_{index}"
                )

                self.synchronize()

                scale_before = scaler.get_scale()

                calls_before = optimizer_calls

                torch.cuda.reset_peak_memory_stats(
                    self.device
                )

                start_event.record()

                wall_start = time.perf_counter()

                loss = self.training_iteration(

                    model,

                    optimizer,

                    criterion,

                    scaler,

                    images,

                    labels,

                    precision,
                )

                end_event.record()

                self.synchronize()

                wall_ms = (

                    time.perf_counter()
                    - wall_start

                ) * 1000

                cuda_ms = (
                    start_event.elapsed_time(
                        end_event
                    )
                )

                peak_allocated = (

                    torch.cuda.max_memory_allocated(
                        self.device
                    ) / MIB
                )

                peak_reserved = (

                    torch.cuda.max_memory_reserved(
                        self.device
                    ) / MIB
                )

                scale_after = scaler.get_scale()

                self.validate_loss(loss)

                scale_reduced = (
                    scale_after < scale_before
                )

                step_called = (
                    optimizer_calls > calls_before
                )

                # Fused optimizers may receive the
                # step call but internally suppress
                # an update when overflow is detected.

                successful_update = (

                    step_called

                    and not scale_reduced
                )

                record = {

                    "precision": precision,

                    "repeat": repeat,

                    "iteration": index,

                    "wall_ms": wall_ms,

                    "cuda_event_span_ms":
                        cuda_ms,

                    "images_per_second":

                        self.batch_size
                        / (wall_ms / 1000),

                    "peak_allocated_mib":
                        peak_allocated,

                    "peak_reserved_mib":
                        peak_reserved,

                    "loss":
                        float(loss.item()),

                    "scale_before":
                        scale_before,

                    "scale_after":
                        scale_after,

                    "scale_reduced":
                        scale_reduced,

                    "optimizer_step_called":
                        step_called,

                    "successful_update":
                        successful_update,
                }

                records.append(record)

                self.check_safety(
                    f"{precision}_iteration_done"
                )

            self.iteration_records.extend(
                records
            )

            wall_times = [

                row["wall_ms"]

                for row in records
            ]

            median_wall = (
                statistics.median(wall_times)
            )

            successful_updates = sum(

                row["successful_update"]

                for row in records
            )

            skipped_updates = (

                self.iterations
                - successful_updates
            )

            return {

                "precision": precision,

                "repeat": repeat,

                "execution_order":
                    execution_order,

                "batch_size":
                    self.batch_size,

                "optimizer":
                    self.optimizer_name,

                "median_wall_ms":
                    median_wall,

                "mean_wall_ms":
                    statistics.mean(wall_times),

                "std_wall_ms":
                    statistics.stdev(wall_times),

                "median_cuda_event_span_ms":

                    statistics.median(

                        row["cuda_event_span_ms"]

                        for row in records
                    ),

                "images_per_second":

                    self.batch_size
                    / (median_wall / 1000),

                "peak_allocated_mib":

                    max(

                        row["peak_allocated_mib"]

                        for row in records
                    ),

                "peak_reserved_mib":

                    max(

                        row["peak_reserved_mib"]

                        for row in records
                    ),

                "successful_updates":
                    successful_updates,

                "skipped_updates":
                    skipped_updates,

                "update_success_pct":

                    successful_updates
                    / self.iterations
                    * 100,

                "warmup_scale_reductions":
                    warmup_scale_reductions,

                "initial_measured_scale":
                    records[0]["scale_before"],

                "final_scale":
                    records[-1]["scale_after"],

                "final_diagnostic_loss":
                    records[-1]["loss"],
            }

        finally:

            if hook_handle is not None:

                hook_handle.remove()

            hook_handle = None
            model = None
            optimizer = None
            scaler = None
            criterion = None
            images = None
            labels = None
            loss = None

            self.cleanup()

    # -----------------------------------------
    # Randomized experiment execution
    # -----------------------------------------

    def run_precision_experiments(self):

        rng = random.Random(42)

        execution_order = 0

        for repeat in range(
            1,
            self.repeats + 1,
        ):

            order = list(PRECISIONS)

            rng.shuffle(order)

            for precision in order:

                execution_order += 1

                print(
                    f"\n[TRIAL {execution_order}] "
                    f"{precision} | Repeat {repeat}"
                )

                try:

                    result = (
                        self.run_precision_trial(

                            precision,

                            repeat,

                            execution_order,
                        )
                    )

                except torch.OutOfMemoryError:

                    raise

                except Exception as error:

                    if (
                        str(error).startswith(
                            "SAFETY:"
                        )
                        or precision == "fp32"
                    ):

                        raise

                    self.failures.append({

                        "precision": precision,

                        "repeat": repeat,

                        "error_type":
                            type(error).__name__,

                        "error":
                            str(error),
                    })

                    print(f"[FAILED] {error}")

                    continue

                self.trials.append(result)

                print(

                    f"Iteration latency: "

                    f"{result['median_wall_ms']:.3f}"

                    " ms"
                )

                print(

                    f"Throughput: "

                    f"{result['images_per_second']:.2f}"

                    " images/sec"
                )

                print(

                    f"Peak allocated: "

                    f"{result['peak_allocated_mib']:.2f}"

                    " MiB"
                )

                print(

                    f"Skipped updates: "

                    f"{result['skipped_updates']}"
                )

    # -----------------------------------------
    # Aggregate results
    # -----------------------------------------

    def aggregate_precision_results(self):

        frame = pd.DataFrame(
            self.trials
        )

        if frame.empty:

            raise RuntimeError(
                "No successful precision trials."
            )

        metrics = frame.groupby(

            "precision",

            as_index=False,

        ).agg(

            successful_repeats=(
                "repeat",
                "count",
            ),

            median_training_wall_ms=(
                "median_wall_ms",
                "median",
            ),

            median_cuda_event_span_ms=(
                "median_cuda_event_span_ms",
                "median",
            ),

            median_images_per_second=(
                "images_per_second",
                "median",
            ),

            peak_allocated_mib=(
                "peak_allocated_mib",
                "max",
            ),

            peak_reserved_mib=(
                "peak_reserved_mib",
                "max",
            ),

            successful_updates=(
                "successful_updates",
                "sum",
            ),

            skipped_updates=(
                "skipped_updates",
                "sum",
            ),

            warmup_scale_reductions=(
                "warmup_scale_reductions",
                "sum",
            ),
        )

        baseline_rows = metrics.loc[
            metrics["precision"] == "fp32"
        ]

        if baseline_rows.empty:

            raise RuntimeError(
                "FP32 baseline unavailable."
            )

        baseline = baseline_rows.iloc[0]

        metrics["training_speedup"] = (

            baseline["median_training_wall_ms"]

            / metrics["median_training_wall_ms"]
        )

        metrics["throughput_improvement_pct"] = (

            metrics["median_images_per_second"]

            / baseline["median_images_per_second"]

            - 1

        ) * 100

        metrics["allocated_memory_saved_mib"] = (

            baseline["peak_allocated_mib"]

            - metrics["peak_allocated_mib"]
        )

        metrics["allocated_memory_reduction_pct"] = (

            metrics["allocated_memory_saved_mib"]

            / baseline["peak_allocated_mib"]

            * 100
        )

        metrics["update_success_pct"] = (

            metrics["successful_updates"]

            / (

                metrics["successful_updates"]

                + metrics["skipped_updates"]
            )

            * 100
        )

        metrics["eligible_for_selection"] = (

            (

                metrics["successful_repeats"]

                == self.repeats
            )

            & (

                metrics["skipped_updates"] == 0
            )
        )

        return metrics.sort_values(

            "median_training_wall_ms"

        ).reset_index(drop=True)

    # -----------------------------------------
    # Visualization
    # -----------------------------------------

    def draw_precision_metric(
        self,
        axis,
        column,
        title,
        ylabel,
    ):

        axis.bar(

            self.metrics["precision"],

            self.metrics[column],
        )

        axis.set_title(title)

        axis.set_ylabel(ylabel)

        axis.grid(
            axis="y",
            alpha=0.25,
        )

    def generate_precision_plots(self):

        specifications = [

            (
                "median_training_wall_ms",
                "Training Iteration Latency",
                "Milliseconds",
                "01_training_latency.png",
            ),

            (
                "median_images_per_second",
                "Training Throughput",
                "Images per second",
                "02_training_throughput.png",
            ),

            (
                "peak_allocated_mib",
                "Peak Allocated GPU Memory",
                "MiB",
                "03_allocated_memory.png",
            ),

            (
                "peak_reserved_mib",
                "Peak Reserved GPU Memory",
                "MiB",
                "04_reserved_memory.png",
            ),

            (
                "training_speedup",
                "Speedup vs FP32",
                "Speedup (x)",
                "05_precision_speedup.png",
            ),

            (
                "update_success_pct",
                "Optimizer Update Success",
                "Percentage",
                "06_update_success.png",
            ),
        ]

        for (
            column,
            title,
            ylabel,
            filename,
        ) in specifications:

            figure, axis = plt.subplots(
                figsize=(9, 6)
            )

            self.draw_precision_metric(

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

        records = pd.DataFrame(
            self.iteration_records
        )

        figure, axis = plt.subplots(
            figsize=(11, 6)
        )

        amp_records = records.loc[

            records["precision"] == "amp_fp16"
        ]

        for repeat, group in amp_records.groupby(
            "repeat"
        ):

            axis.plot(

                group["iteration"],

                group["scale_after"],

                marker="o",

                label=f"Repeat {repeat}",
            )

        axis.set_title(
            "AMP Gradient Scaling Behavior"
        )

        axis.set_xlabel(
            "Measured iteration"
        )

        axis.set_ylabel(
            "Gradient scale"
        )

        if not amp_records.empty:

            axis.legend()

        axis.grid(alpha=0.25)

        figure.tight_layout()

        self.save_figure(

            figure,

            "07_gradient_scaling.png",
        )

        figure, axes = plt.subplots(

            3,

            2,

            figsize=(17, 15),
        )

        figure.suptitle(

            f"TITAN - {self.model_name} "
            "Precision Optimization",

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

            self.draw_precision_metric(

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

            "precision_benchmark_dashboard.png",
        )

    # -----------------------------------------
    # Precision recommendation
    # -----------------------------------------

    def generate_precision_summary(self):

        recommendation = "fp32"

        reason = (
            "Retain the established FP32 baseline."
        )

        numerical = (

            self.numerical_results[0]

            if self.numerical_results

            else None
        )

        amp_rows = self.metrics.loc[

            self.metrics["precision"] == "amp_fp16"
        ]

        numerical_screen_passed = (

            numerical is not None

            and numerical["finite_gradients"]

            and numerical[
                "gradient_relative_l2_error"
            ] <= 0.05

            and numerical["logits_error"][
                "relative_l2_error"
            ] <= 0.05
        )

        if not amp_rows.empty:

            amp = amp_rows.iloc[0]

            if (

                bool(
                    amp["eligible_for_selection"]
                )

                and numerical_screen_passed

                and amp["training_speedup"]
                >= 1.05
            ):

                recommendation = "amp_fp16"

                reason = (
                    "AMP achieved at least 1.05x "
                    "speedup with no measured skipped "
                    "updates and passed the provisional "
                    "numerical screen."
                )

            elif (

                bool(
                    amp["eligible_for_selection"]
                )

                and numerical_screen_passed

                and amp[
                    "allocated_memory_reduction_pct"
                ] >= 15
            ):

                reason = (
                    "FP32 remains the default. "
                    "AMP is a memory-saving candidate "
                    "requiring a larger-batch experiment."
                )

        planned_trials = (

            len(PRECISIONS)
            * self.repeats
        )

        status = (

            "completed"

            if (

                len(self.trials)
                == planned_trials

                and numerical is not None
            )

            else "partial"
        )

        summary_path = (

            self.output_dir

            / "precision_benchmark_summary.json"
        )

        summary = {

            "status": status,

            "model_name":
                self.model_name,

            "parameter_count":
                self.parameter_count,

            "configuration": {

                "batch_size":
                    self.batch_size,

                "warmup":
                    self.warmup,

                "iterations":
                    self.iterations,

                "repeats":
                    self.repeats,

                "optimizer":
                    self.optimizer_name,

                "device":
                    str(self.device),

                "gpu_name":

                    torch.cuda.get_device_name(
                        self.device
                    ),

                "initial_gradient_scale":
                    128.0,

                "thermal_limit_c":
                    self.thermal_limit,

                "min_free_vram_mib":
                    self.min_free_vram,
            },

            "planned_trials":
                planned_trials,

            "successful_trials":
                len(self.trials),

            "failed_trials":
                self.failures,

            "numerical_comparison":
                numerical,

            "numerical_screen_passed":
                numerical_screen_passed,

            "precision_metrics":

                json.loads(

                    self.metrics.to_json(
                        orient="records"
                    )
                ),

            "provisional_recommendation":
                recommendation,

            "recommendation_reason":
                reason,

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

                "Both precision modes use FP32 "
                "model parameters.",

                "AMP selectively uses FP16 "
                "through CUDA autocast.",

                "GradScaler is enabled only "
                "for AMP.",

                "Synthetic inputs have CIFAR-100 "
                "image dimensions.",

                "Numerical comparison uses evaluation "
                "mode with gradients enabled.",

                "The numerical comparison covers "
                "one controlled input batch.",

                "Relative L2 thresholds are "
                "provisional engineering heuristics.",

                "Prediction agreement is not "
                "classification accuracy.",

                "Numerical similarity does not "
                "establish equivalent convergence.",

                "Training timing includes gradient "
                "reset, forward, loss, backward, "
                "optimizer and scaler operations.",

                "Data loading and host transfers "
                "are excluded from timed iterations.",

                "CUDA event spans may include "
                "GPU idle intervals.",

                "Successful updates are inferred "
                "from optimizer hooks and scale changes.",

                "GPU safety checks are periodic.",

                "No training checkpoints or "
                "configuration files are modified.",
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
            "TITAN - PRECISION OPTIMIZATION"
        )

        print("=" * 70)

        print(f"Model: {self.model_name}")

        print(f"Batch size: {self.batch_size}")

        print(f"Optimizer: {self.optimizer_name}")

        print(f"Device: {self.device}")

        with torch.cuda.device(self.device):

            self.check_safety(
                "initial_preflight"
            )

            try:

                self.numerical_comparison()

            except torch.OutOfMemoryError:

                raise

            except Exception as error:

                if str(error).startswith(
                    "SAFETY:"
                ):

                    raise

                self.failures.append({

                    "stage":
                        "numerical_comparison",

                    "error_type":
                        type(error).__name__,

                    "error":
                        str(error),
                })

                print(
                    f"[NUMERICAL WARNING] {error}"
                )

            self.cleanup()

            self.run_precision_experiments()

        self.metrics = (
            self.aggregate_precision_results()
        )

        self.export_csv(

            pd.DataFrame(self.trials),

            "precision_benchmark_trials.csv",
        )

        self.export_csv(

            pd.DataFrame(
                self.iteration_records
            ),

            "precision_iteration_metrics.csv",
        )

        self.export_csv(

            self.metrics,

            "precision_benchmark_metrics.csv",
        )

        self.export_csv(

            pd.json_normalize(
                self.numerical_results
            ),

            "precision_numerical_comparison.csv",
        )

        self.export_csv(

            pd.DataFrame(self.telemetry),

            "gpu_safety_telemetry.csv",
        )

        self.generate_precision_plots()

        summary = (
            self.generate_precision_summary()
        )

        print("\n" + "=" * 70)

        print(
            "PRECISION BENCHMARK SUMMARY"
        )

        print("=" * 70)

        columns = [

            "precision",

            "median_training_wall_ms",

            "median_images_per_second",

            "peak_allocated_mib",

            "training_speedup",

            "allocated_memory_reduction_pct",

            "skipped_updates",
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
            summary["recommendation_reason"]
        )

        print(

            "Numerical screen passed: "

            f"{summary['numerical_screen_passed']}"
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

        description=(
            "TITAN Precision Optimization Benchmark"
        )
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
        "--optimizer",
        choices=tuple(IMPLEMENTATIONS),
        default="standard",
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

    benchmark = PrecisionBenchmark(

        model_name=args.model,

        batch_size=args.batch_size,

        optimizer_name=args.optimizer,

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
