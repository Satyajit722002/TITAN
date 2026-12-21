
from __future__ import annotations

import argparse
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
    / "memory_layout_benchmark"
)

MIB = 1024 ** 2

LAYOUTS = {
    "contiguous": torch.contiguous_format,
    "channels_last": torch.channels_last,
}


class MemoryLayoutBenchmark(OptimizerBenchmark):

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
        self.optimizer_name = optimizer_name
        self.device = torch.device(device)
        self.thermal_limit = thermal_limit
        self.min_free_vram = min_free_vram
        self.dpi = dpi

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
        self.layout_records = []
        self.telemetry = []
        self.failures = []
        self.generated_files = []

        self.parameter_count = None
        self.numerical_result = None
        self.metrics = None

    # -----------------------------------------
    # Memory layout configuration
    # -----------------------------------------

    def prepare_layout(self, layout):

        model, images, labels, criterion = (
            self.prepare_model()
        )

        memory_format = LAYOUTS[layout]

        model = model.to(
            memory_format=memory_format
        )

        images = images.contiguous(
            memory_format=memory_format
        )

        if not images.is_contiguous(
            memory_format=memory_format
        ):
            raise RuntimeError(
                f"Input layout conversion failed: "
                f"{layout}"
            )

        return model, images, labels, criterion

    # -----------------------------------------
    # Tensor layout inspection
    # -----------------------------------------

    def inspect_layout(
        self,
        model,
        images,
        layout,
        repeat,
    ):

        four_dimensional_parameters = 0
        channels_last_parameters = 0
        contiguous_parameters = 0

        for name, parameter in (
            model.named_parameters()
        ):

            if parameter.ndim != 4:
                continue

            four_dimensional_parameters += 1

            is_contiguous = (
                parameter.is_contiguous()
            )

            is_channels_last = (
                parameter.is_contiguous(
                    memory_format=torch.channels_last
                )
            )

            contiguous_parameters += int(
                is_contiguous
            )

            channels_last_parameters += int(
                is_channels_last
            )

            self.layout_records.append({

                "layout": layout,
                "repeat": repeat,
                "tensor_type": "parameter",
                "tensor_name": name,

                "shape": json.dumps(
                    list(parameter.shape)
                ),

                "strides": json.dumps(
                    list(parameter.stride())
                ),

                "contiguous": is_contiguous,

                "channels_last":
                    is_channels_last,

                "payload_mib":

                    parameter.numel()
                    * parameter.element_size()
                    / MIB,
            })

        self.layout_records.append({

            "layout": layout,
            "repeat": repeat,
            "tensor_type": "input",
            "tensor_name": "images",

            "shape": json.dumps(
                list(images.shape)
            ),

            "strides": json.dumps(
                list(images.stride())
            ),

            "contiguous":
                images.is_contiguous(),

            "channels_last":

                images.is_contiguous(
                    memory_format=torch.channels_last
                ),

            "payload_mib":

                images.numel()
                * images.element_size()
                / MIB,
        })

        return {

            "four_dimensional_parameters":
                four_dimensional_parameters,

            "channels_last_parameters":
                channels_last_parameters,

            "contiguous_parameters":
                contiguous_parameters,

            "input_strides":
                list(images.stride()),
        }

    # -----------------------------------------
    # Numerical validation
    # -----------------------------------------

    def capture_snapshot(self, layout):

        self.cleanup()

        self.check_safety(
            f"{layout}_numerical_preflight"
        )

        model = None
        images = None
        labels = None
        criterion = None
        logits = None
        loss = None

        try:

            model, images, labels, criterion = (
                self.prepare_layout(layout)
            )

            # Disable stochastic layers for a
            # controlled numerical comparison.

            model.eval()

            model.zero_grad(
                set_to_none=True
            )

            logits = model(images)

            loss = criterion(
                logits,
                labels,
            )

            loss.backward()

            self.synchronize()

            gradients = {}

            for name, parameter in (
                model.named_parameters()
            ):

                if parameter.grad is not None:

                    gradient = (
                        parameter.grad
                        .detach()
                        .float()
                        .cpu()
                        .contiguous()
                    )

                    if not torch.isfinite(
                        gradient
                    ).all().item():

                        raise RuntimeError(
                            f"Non-finite gradient: "
                            f"{name}"
                        )

                    gradients[name] = gradient

            self.validate_loss(loss)

            if not torch.isfinite(
                logits
            ).all().item():

                raise RuntimeError(
                    "Non-finite logits."
                )

            snapshot = {

                "logits":

                    logits.detach()
                    .float()
                    .cpu(),

                "loss":
                    float(loss.item()),

                "gradients":
                    gradients,
            }

            self.check_safety(
                f"{layout}_numerical_complete"
            )

            return snapshot

        finally:

            model = None
            images = None
            labels = None
            criterion = None
            logits = None
            loss = None

            self.cleanup()

    def numerical_comparison(self):

        reference = self.capture_snapshot(
            "contiguous"
        )

        candidate = self.capture_snapshot(
            "channels_last"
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
                "No gradients captured."
            )

        ref_logits = (
            reference["logits"].double()
        )

        candidate_logits = (
            candidate["logits"].double()
        )

        logits_difference = (
            candidate_logits - ref_logits
        )

        logits_relative_l2 = (

            torch.linalg.vector_norm(
                logits_difference
            ).item()

            / max(

                torch.linalg.vector_norm(
                    ref_logits
                ).item(),

                1e-12,
            )
        )

        gradient_difference_squared = 0.0
        gradient_reference_squared = 0.0
        maximum_gradient_error = 0.0
        gradient_elements = 0

        for name in sorted(reference_names):

            ref_gradient = (
                reference["gradients"][name]
                .double()
            )

            candidate_gradient = (
                candidate["gradients"][name]
                .double()
            )

            difference = (
                candidate_gradient
                - ref_gradient
            )

            gradient_difference_squared += (
                difference.square().sum().item()
            )

            gradient_reference_squared += (
                ref_gradient.square().sum().item()
            )

            maximum_gradient_error = max(

                maximum_gradient_error,

                difference.abs().max().item(),
            )

            gradient_elements += (
                difference.numel()
            )

        gradient_relative_l2 = (

            gradient_difference_squared ** 0.5

            / max(
                gradient_reference_squared ** 0.5,
                1e-12,
            )
        )

        prediction_agreement = (

            reference["logits"].argmax(dim=1)

            == candidate["logits"].argmax(dim=1)

        ).float().mean().item() * 100

        numerical_passed = (

            logits_relative_l2 <= 1e-3

            and gradient_relative_l2 <= 1e-3
        )

        self.numerical_result = {

            "status": "completed",

            "numerical_screen_passed":
                numerical_passed,

            "contiguous_loss":
                reference["loss"],

            "channels_last_loss":
                candidate["loss"],

            "absolute_loss_difference":

                abs(
                    candidate["loss"]
                    - reference["loss"]
                ),

            "logits_relative_l2_error":
                logits_relative_l2,

            "logits_maximum_absolute_error":

                logits_difference.abs()
                .max()
                .item(),

            "gradient_relative_l2_error":
                gradient_relative_l2,

            "gradient_maximum_absolute_error":
                maximum_gradient_error,

            "gradient_elements":
                gradient_elements,

            "prediction_agreement_pct":
                prediction_agreement,

            "relative_l2_threshold":
                1e-3,
        }

        print("\n[NUMERICAL COMPARISON]")

        print(
            f"Logits relative L2 error: "
            f"{logits_relative_l2:.8f}"
        )

        print(
            f"Gradient relative L2 error: "
            f"{gradient_relative_l2:.8f}"
        )

        print(
            f"Numerical screen passed: "
            f"{numerical_passed}"
        )

        return self.numerical_result

    # -----------------------------------------
    # Training iteration
    # -----------------------------------------

    def training_iteration(
        self,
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

        optimizer.step()

        return loss.detach()

    # -----------------------------------------
    # Forward-only benchmark
    # -----------------------------------------

    def benchmark_forward(
        self,
        model,
        images,
        layout,
    ):

        model.eval()

        wall_times = []

        start_event = torch.cuda.Event(
            enable_timing=True
        )

        end_event = torch.cuda.Event(
            enable_timing=True
        )

        event_times = []

        start_event.record()
        end_event.record()

        self.synchronize()

        with torch.inference_mode():

            for _ in range(self.warmup):

                logits = model(images)

                self.synchronize()

            for index in range(self.iterations):

                self.check_safety(
                    f"{layout}_forward_{index}"
                )

                self.synchronize()

                start_event.record()

                start = time.perf_counter()

                logits = model(images)

                end_event.record()

                self.synchronize()

                wall_ms = (

                    time.perf_counter() - start

                ) * 1000

                wall_times.append(wall_ms)

                event_times.append(

                    start_event.elapsed_time(
                        end_event
                    )
                )

                if not torch.isfinite(
                    logits
                ).all().item():

                    raise RuntimeError(
                        "Non-finite inference logits."
                    )

        model.train()

        return {

            "median_forward_wall_ms":

                statistics.median(
                    wall_times
                ),

            "median_forward_cuda_ms":

                statistics.median(
                    event_times
                ),
        }

    # -----------------------------------------
    # Full benchmark trial
    # -----------------------------------------

    def run_layout_trial(
        self,
        layout,
        repeat,
        execution_order,
    ):

        model = None
        optimizer = None
        criterion = None
        images = None
        labels = None
        loss = None

        records = []

        self.cleanup()

        self.check_safety(
            f"{layout}_preflight"
        )

        try:

            model, images, labels, criterion = (
                self.prepare_layout(layout)
            )

            layout_information = (
                self.inspect_layout(
                    model,
                    images,
                    layout,
                    repeat,
                )
            )

            optimizer = self.build_optimizer(
                model.parameters(),
                self.optimizer_name,
            )

            forward_metrics = (
                self.benchmark_forward(
                    model,
                    images,
                    layout,
                )
            )

            model.train()

            for index in range(self.warmup):

                loss = self.training_iteration(
                    model,
                    optimizer,
                    criterion,
                    images,
                    labels,
                )

                self.synchronize()

                self.validate_loss(loss)

                self.check_safety(
                    f"{layout}_warmup_{index}"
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

            for index in range(
                1,
                self.iterations + 1,
            ):

                self.check_safety(
                    f"{layout}_iteration_{index}"
                )

                self.synchronize()

                torch.cuda.reset_peak_memory_stats(
                    self.device
                )

                start_event.record()

                start = time.perf_counter()

                loss = self.training_iteration(
                    model,
                    optimizer,
                    criterion,
                    images,
                    labels,
                )

                end_event.record()

                self.synchronize()

                wall_ms = (

                    time.perf_counter() - start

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

                self.validate_loss(loss)

                records.append({

                    "layout": layout,
                    "repeat": repeat,
                    "iteration": index,

                    "wall_ms":
                        wall_ms,

                    "cuda_event_span_ms":
                        cuda_ms,

                    "images_per_second":

                        self.batch_size
                        / (wall_ms / 1000),

                    "peak_allocated_mib":
                        peak_allocated,

                    "peak_reserved_mib":
                        peak_reserved,

                    "diagnostic_loss":
                        float(loss.item()),
                })

                self.check_safety(
                    f"{layout}_iteration_done"
                )

            self.iteration_records.extend(
                records
            )

            wall_times = [

                row["wall_ms"]

                for row in records
            ]

            median_wall = statistics.median(
                wall_times
            )

            return {

                "layout": layout,

                "repeat": repeat,

                "execution_order":
                    execution_order,

                "batch_size":
                    self.batch_size,

                "optimizer":
                    self.optimizer_name,

                **forward_metrics,

                "median_training_wall_ms":
                    median_wall,

                "training_wall_std_ms":

                    statistics.stdev(
                        wall_times
                    ),

                "median_training_cuda_ms":

                    statistics.median(

                        row["cuda_event_span_ms"]

                        for row in records
                    ),

                "training_images_per_second":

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

                "final_diagnostic_loss":

                    records[-1][
                        "diagnostic_loss"
                    ],

                **layout_information,
            }

        finally:

            model = None
            optimizer = None
            criterion = None
            images = None
            labels = None
            loss = None

            self.cleanup()

    # -----------------------------------------
    # Randomized experiment execution
    # -----------------------------------------

    def run_experiments(self):

        rng = random.Random(42)

        execution_order = 0

        for repeat in range(
            1,
            self.repeats + 1,
        ):

            order = list(LAYOUTS)

            rng.shuffle(order)

            for layout in order:

                execution_order += 1

                print(
                    f"\n[TRIAL {execution_order}] "
                    f"{layout} | Repeat {repeat}"
                )

                try:

                    trial = self.run_layout_trial(
                        layout,
                        repeat,
                        execution_order,
                    )

                except torch.OutOfMemoryError:

                    raise

                except Exception as error:

                    if (

                        str(error).startswith(
                            "SAFETY:"
                        )

                        or layout == "contiguous"
                    ):

                        raise

                    self.failures.append({

                        "layout": layout,

                        "repeat": repeat,

                        "error_type":
                            type(error).__name__,

                        "error": str(error),
                    })

                    print(f"[FAILED] {error}")

                    continue

                self.trials.append(trial)

                print(
                    f"Forward latency: "
                    f"{trial['median_forward_wall_ms']:.3f} ms"
                )

                print(
                    f"Training latency: "
                    f"{trial['median_training_wall_ms']:.3f} ms"
                )

                print(
                    f"Throughput: "
                    f"{trial['training_images_per_second']:.2f}"
                    " images/sec"
                )

                print(
                    f"Peak allocated: "
                    f"{trial['peak_allocated_mib']:.2f} MiB"
                )

    # -----------------------------------------
    # Aggregate statistics
    # -----------------------------------------

    def aggregate_results(self):

        frame = pd.DataFrame(
            self.trials
        )

        if frame.empty:

            raise RuntimeError(
                "No successful benchmark trials."
            )

        metrics = frame.groupby(

            "layout",

            as_index=False,

        ).agg(

            successful_repeats=(
                "repeat",
                "count",
            ),

            forward_wall_ms=(
                "median_forward_wall_ms",
                "median",
            ),

            forward_cuda_ms=(
                "median_forward_cuda_ms",
                "median",
            ),

            training_wall_ms=(
                "median_training_wall_ms",
                "median",
            ),

            training_cuda_ms=(
                "median_training_cuda_ms",
                "median",
            ),

            training_images_per_second=(
                "training_images_per_second",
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

            four_dimensional_parameters=(
                "four_dimensional_parameters",
                "first",
            ),

            channels_last_parameters=(
                "channels_last_parameters",
                "first",
            ),
        )

        baseline_rows = metrics.loc[

            metrics["layout"] == "contiguous"
        ]

        if baseline_rows.empty:

            raise RuntimeError(
                "Contiguous baseline unavailable."
            )

        baseline = baseline_rows.iloc[0]

        metrics["forward_speedup"] = (

            baseline["forward_wall_ms"]

            / metrics["forward_wall_ms"]
        )

        metrics["training_speedup"] = (

            baseline["training_wall_ms"]

            / metrics["training_wall_ms"]
        )

        metrics["throughput_improvement_pct"] = (

            metrics["training_images_per_second"]

            / baseline["training_images_per_second"]

            - 1

        ) * 100

        metrics["allocated_memory_change_mib"] = (

            metrics["peak_allocated_mib"]

            - baseline["peak_allocated_mib"]
        )

        metrics["allocated_memory_change_pct"] = (

            metrics["allocated_memory_change_mib"]

            / baseline["peak_allocated_mib"]

            * 100
        )

        metrics["eligible_for_selection"] = (

            metrics["successful_repeats"]

            == self.repeats
        )

        return metrics.sort_values(

            "training_wall_ms"

        ).reset_index(drop=True)

    # -----------------------------------------
    # Visualization
    # -----------------------------------------

    def draw_layout_metric(
        self,
        axis,
        column,
        title,
        ylabel,
    ):

        axis.bar(

            self.metrics["layout"],

            self.metrics[column],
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
                "forward_wall_ms",
                "Forward-Only Latency",
                "Milliseconds",
                "01_forward_latency.png",
            ),

            (
                "training_wall_ms",
                "Training Iteration Latency",
                "Milliseconds",
                "02_training_latency.png",
            ),

            (
                "training_images_per_second",
                "Training Throughput",
                "Images per second",
                "03_training_throughput.png",
            ),

            (
                "peak_allocated_mib",
                "Peak Allocated GPU Memory",
                "MiB",
                "04_allocated_memory.png",
            ),

            (
                "peak_reserved_mib",
                "Peak Reserved GPU Memory",
                "MiB",
                "05_reserved_memory.png",
            ),

            (
                "training_speedup",
                "Training Speedup vs Contiguous",
                "Speedup (x)",
                "06_layout_speedup.png",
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

            self.draw_layout_metric(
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
            "Memory Layout Optimization",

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

            self.draw_layout_metric(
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

            "memory_layout_dashboard.png",
        )

    # -----------------------------------------
    # Summary and recommendation
    # -----------------------------------------

    def generate_summary(self):

        recommendation = "contiguous"

        reason = (
            "Retain the established contiguous "
            "memory format."
        )

        candidate_rows = self.metrics.loc[

            self.metrics["layout"]
            == "channels_last"
        ]

        numerical_passed = (

            self.numerical_result is not None

            and self.numerical_result[
                "numerical_screen_passed"
            ]
        )

        if not candidate_rows.empty:

            candidate = candidate_rows.iloc[0]

            if (

                numerical_passed

                and bool(
                    candidate[
                        "eligible_for_selection"
                    ]
                )

                and candidate[
                    "training_speedup"
                ] >= 1.05

                and candidate[
                    "allocated_memory_change_pct"
                ] <= 10
            ):

                recommendation = "channels_last"

                reason = (

                    "Channels-last achieved at least "
                    "1.05x training speedup, passed "
                    "the numerical screen and remained "
                    "within the memory overhead limit."
                )

        planned_trials = (

            len(LAYOUTS) * self.repeats
        )

        status = (

            "completed"

            if (

                len(self.trials) == planned_trials

                and self.numerical_result is not None
            )

            else "partial"
        )

        summary_path = (

            self.output_dir

            / "memory_layout_summary.json"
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

                "precision":
                    "fp32",

                "optimizer":
                    self.optimizer_name,

                "warmup":
                    self.warmup,

                "iterations":
                    self.iterations,

                "repeats":
                    self.repeats,

                "device":
                    str(self.device),

                "gpu_name":

                    torch.cuda.get_device_name(
                        self.device
                    ),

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
                self.numerical_result,

            "layout_metrics":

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

                "Both configurations use FP32.",

                "Logical tensor shapes are unchanged.",

                "Channels-last conversion applies "
                "to eligible four-dimensional tensors.",

                "Some singleton-dimension tensors "
                "can satisfy both layout checks.",

                "Input and parameter strides are "
                "recorded before training.",

                "Intermediate activation layouts "
                "are not continuously inspected.",

                "Layout conversion cost is excluded "
                "from measured training iterations.",

                "Forward-only measurements use "
                "evaluation and inference mode.",

                "Full training measurements use "
                "training mode and gradients.",

                "Synthetic CIFAR-100-shaped inputs "
                "are used.",

                "Numerical screening uses one "
                "controlled batch.",

                "Numerical thresholds are "
                "provisional engineering heuristics.",

                "No host-to-device transfer or "
                "DataLoader timing is included.",

                "Thermal and VRAM safety checks "
                "are periodic.",

                "No existing training configuration "
                "or checkpoint is modified.",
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
            "TITAN - MEMORY LAYOUT OPTIMIZATION"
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

            self.run_experiments()

        self.metrics = (
            self.aggregate_results()
        )

        self.export_csv(

            pd.DataFrame(self.trials),

            "memory_layout_trials.csv",
        )

        self.export_csv(

            pd.DataFrame(
                self.iteration_records
            ),

            "memory_layout_iterations.csv",
        )

        self.export_csv(

            self.metrics,

            "memory_layout_metrics.csv",
        )

        self.export_csv(

            pd.DataFrame(
                self.layout_records
            ),

            "tensor_layout_inspection.csv",
        )

        self.export_csv(

            pd.DataFrame(

                [self.numerical_result]

                if self.numerical_result

                else []
            ),

            "layout_numerical_comparison.csv",
        )

        self.export_csv(

            pd.DataFrame(self.telemetry),

            "gpu_safety_telemetry.csv",
        )

        self.generate_plots()

        summary = self.generate_summary()

        print("\n" + "=" * 70)

        print("MEMORY LAYOUT BENCHMARK SUMMARY")

        print("=" * 70)

        columns = [

            "layout",

            "forward_wall_ms",

            "training_wall_ms",

            "training_images_per_second",

            "peak_allocated_mib",

            "forward_speedup",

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
            summary["recommendation_reason"]
        )

        print(

            "Maximum sampled temperature: "

            f"{summary['maximum_sampled_temperature_c']:.1f} C"
        )

        print(

            f"Successful trials: "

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
            "TITAN Memory Layout Optimization"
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

    benchmark = MemoryLayoutBenchmark(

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
