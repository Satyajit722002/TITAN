
from __future__ import annotations

import argparse
import json
import math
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
    / "batch_size_benchmark"
)

MIB = 1024 ** 2

DEFAULT_BATCH_SIZES = {
    "convnext_tiny": [1, 2, 4, 8, 16, 24, 32],
    "convnext_small": [1, 2, 4, 8, 12, 16],
    "swin_tiny": [1, 2, 4, 8, 12, 16],
    "swin_small": [1, 2, 4, 8, 12, 16],
}

LAYOUTS = {
    "contiguous": torch.contiguous_format,
    "channels_last": torch.channels_last,
}


class BatchSizeBenchmark(OptimizerBenchmark):

    def __init__(
        self,
        model_name="convnext_tiny",
        batch_sizes=None,
        warmup=3,
        iterations=10,
        repeats=3,
        optimizer_name="standard",
        layout="contiguous",
        device="cuda:0",
        thermal_limit=80,
        min_free_vram=512,
        forecast_margin=256,
        dpi=150,
    ):

        self.model_name = model_name
        self.batch_size = 1
        self.warmup = warmup
        self.iterations = iterations
        self.repeats = repeats
        self.device = torch.device(device)
        self.thermal_limit = thermal_limit
        self.min_free_vram = min_free_vram
        self.forecast_margin = forecast_margin
        self.optimizer_name = optimizer_name
        self.layout = layout
        self.dpi = dpi

        self.validate_configuration()

        if optimizer_name not in IMPLEMENTATIONS:
            raise ValueError(
                "Unsupported optimizer."
            )

        if layout not in LAYOUTS:
            raise ValueError(
                "Unsupported memory layout."
            )

        if forecast_margin < 128:
            raise ValueError(
                "Forecast margin must be >= 128 MiB."
            )

        candidates = (
            DEFAULT_BATCH_SIZES[model_name]
            if batch_sizes is None
            else batch_sizes
        )

        self.batch_sizes = sorted(set(candidates))

        if not self.batch_sizes:
            raise ValueError(
                "At least one batch size is required."
            )

        if any(
            size < 1 or size > 32
            for size in self.batch_sizes
        ):
            raise ValueError(
                "Batch sizes must be between 1 and 32."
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
        self.telemetry = []
        self.decisions = []
        self.failures = []
        self.generated_files = []

        self.parameter_count = None
        self.metrics = None

    # -----------------------------------------
    # Memory forecasting
    # -----------------------------------------

    def forecast_memory(self, batch_size):

        if not self.trials:
            return None

        frame = pd.DataFrame(self.trials)

        observed = (
            frame.groupby("batch_size")[
                "peak_reserved_mib"
            ]
            .max()
            .sort_index()
        )

        sizes = observed.index.tolist()
        peaks = observed.tolist()

        latest_size = sizes[-1]
        latest_peak = peaks[-1]

        if len(sizes) == 1:

            # Conservative initial estimate:
            # scale the entire observed footprint.

            predicted = (
                latest_peak
                * batch_size
                / latest_size
            )

        else:

            slopes = []

            for index in range(1, len(sizes)):

                slope = (
                    peaks[index] - peaks[index - 1]
                ) / (
                    sizes[index] - sizes[index - 1]
                )

                slopes.append(max(0.0, slope))

            slope = max(slopes)

            predicted = (
                latest_peak
                + slope
                * (batch_size - latest_size)
            )

        return (
            max(latest_peak, predicted)
            + self.forecast_margin
        )

    def evaluate_candidate(self, batch_size):

        self.cleanup()

        self.check_safety(
            f"batch_{batch_size}_candidate"
        )

        free_bytes, total_bytes = (
            torch.cuda.mem_get_info(self.device)
        )

        free_mib = free_bytes / MIB

        available_budget = (
            free_mib - self.min_free_vram
        )

        predicted = self.forecast_memory(
            batch_size
        )

        allowed = (
            predicted is None
            or predicted <= available_budget
        )

        decision = {
            "batch_size": batch_size,
            "free_vram_mib": free_mib,
            "total_vram_mib": total_bytes / MIB,
            "available_budget_mib":
                available_budget,
            "forecast_reserved_mib": predicted,
            "forecast_margin_mib":
                self.forecast_margin,
            "decision":
                "approved" if allowed else "skipped",
            "reason": (
                "Within estimated memory budget."
                if allowed
                else "Forecast exceeds memory budget."
            ),
        }

        self.decisions.append(decision)

        return allowed

    # -----------------------------------------
    # Workload preparation
    # -----------------------------------------

    def prepare_batch(self, batch_size):

        self.batch_size = batch_size

        model, images, labels, criterion = (
            self.prepare_model()
        )

        memory_format = LAYOUTS[self.layout]

        model = model.to(
            memory_format=memory_format
        )

        images = images.contiguous(
            memory_format=memory_format
        )

        optimizer = self.build_optimizer(
            model.parameters(),
            self.optimizer_name,
        )

        return (
            model,
            optimizer,
            images,
            labels,
            criterion,
        )

    # -----------------------------------------
    # Training iteration
    # -----------------------------------------

    @staticmethod
    def training_iteration(
        model,
        optimizer,
        images,
        labels,
        criterion,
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

    @staticmethod
    def validate_gradients(model):

        flags = []

        for parameter in model.parameters():

            if parameter.grad is not None:

                flags.append(
                    torch.isfinite(
                        parameter.grad
                    ).all()
                )

        if not flags:
            raise RuntimeError(
                "No gradients were generated."
            )

        if not torch.stack(flags).all().item():
            raise RuntimeError(
                "Non-finite gradients detected."
            )

    # -----------------------------------------
    # Individual batch-size trial
    # -----------------------------------------

    def run_trial(self, batch_size, repeat):

        model = None
        optimizer = None
        images = None
        labels = None
        criterion = None
        loss = None

        records = []

        self.cleanup()

        self.check_safety(
            f"batch_{batch_size}_preflight"
        )

        telemetry_start = len(self.telemetry)

        try:

            (
                model,
                optimizer,
                images,
                labels,
                criterion,
            ) = self.prepare_batch(batch_size)

            self.synchronize()

            torch.cuda.reset_peak_memory_stats(
                self.device
            )

            # Warmup initializes optimizer states
            # and stabilizes GPU execution.

            for index in range(self.warmup):

                loss = self.training_iteration(
                    model,
                    optimizer,
                    images,
                    labels,
                    criterion,
                )

                self.synchronize()

                self.validate_loss(loss)

                self.check_safety(
                    f"batch_{batch_size}_warmup_{index}"
                )

            warmup_peak_allocated = (
                torch.cuda.max_memory_allocated(
                    self.device
                ) / MIB
            )

            warmup_peak_reserved = (
                torch.cuda.max_memory_reserved(
                    self.device
                ) / MIB
            )

            self.validate_gradients(model)

            self.check_safety(
                f"batch_{batch_size}_warmup_complete"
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

            # Steady-state training benchmark.

            for index in range(
                1,
                self.iterations + 1,
            ):

                self.check_safety(
                    f"batch_{batch_size}_iteration_{index}"
                )

                self.synchronize()

                torch.cuda.reset_peak_memory_stats(
                    self.device
                )

                start_event.record()

                wall_start = time.perf_counter()

                loss = self.training_iteration(
                    model,
                    optimizer,
                    images,
                    labels,
                    criterion,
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

                self.validate_loss(loss)

                records.append({
                    "batch_size": batch_size,
                    "repeat": repeat,
                    "iteration": index,
                    "wall_ms": wall_ms,
                    "cuda_event_span_ms": cuda_ms,
                    "images_per_second": (
                        batch_size
                        / (wall_ms / 1000)
                    ),
                    "peak_allocated_mib":
                        peak_allocated,
                    "peak_reserved_mib":
                        peak_reserved,
                    "diagnostic_loss":
                        float(loss.item()),
                })

                self.check_safety(
                    f"batch_{batch_size}_iteration_done"
                )

            # Numerical validation is deliberately
            # outside the measured training region.

            self.validate_gradients(model)

            self.check_safety(
                f"batch_{batch_size}_trial_complete"
            )

            self.iteration_records.extend(records)

            wall_times = [
                row["wall_ms"]
                for row in records
            ]

            median_wall = statistics.median(
                wall_times
            )

            samples = self.telemetry[
                telemetry_start:
            ]

            return {
                "batch_size": batch_size,
                "repeat": repeat,
                "precision": "fp32",
                "optimizer": self.optimizer_name,
                "layout": self.layout,
                "median_wall_ms": median_wall,
                "mean_wall_ms":
                    statistics.mean(wall_times),
                "std_wall_ms":
                    statistics.stdev(wall_times),
                "median_cuda_event_span_ms":
                    statistics.median(
                        row["cuda_event_span_ms"]
                        for row in records
                    ),
                "images_per_second": (
                    batch_size
                    / (median_wall / 1000)
                ),
                "peak_allocated_mib": max(
                    warmup_peak_allocated,
                    max(
                        row["peak_allocated_mib"]
                        for row in records
                    ),
                ),
                "peak_reserved_mib": max(
                    warmup_peak_reserved,
                    max(
                        row["peak_reserved_mib"]
                        for row in records
                    ),
                ),
                "minimum_sampled_free_vram_mib":
                    min(
                        row["free_vram_mib"]
                        for row in samples
                    ),
                "maximum_sampled_temperature_c":
                    max(
                        row["temperature_c"]
                        for row in samples
                    ),
                "final_diagnostic_loss":
                    records[-1]["diagnostic_loss"],
                "gradient_screen_passed": True,
            }

        finally:

            model = None
            optimizer = None
            images = None
            labels = None
            criterion = None
            loss = None

            self.cleanup()

    # -----------------------------------------
    # Progressive batch-size exploration
    # -----------------------------------------

    def run_experiments(self):

        for batch_size in self.batch_sizes:

            print(
                f"\n[BATCH SIZE {batch_size}]"
            )

            if not self.evaluate_candidate(
                batch_size
            ):

                print(
                    "[SKIPPED] Estimated memory "
                    "requirement exceeds budget."
                )

                # Larger candidates are not attempted
                # after a memory forecast rejection.

                break

            stop_search = False

            for repeat in range(
                1,
                self.repeats + 1,
            ):

                print(
                    f"Repeat {repeat}/{self.repeats}"
                )

                failure = None

                try:

                    trial = self.run_trial(
                        batch_size,
                        repeat,
                    )

                except torch.OutOfMemoryError as error:

                    failure = {
                        "batch_size": batch_size,
                        "repeat": repeat,
                        "error_type": "OutOfMemoryError",
                        "error": str(error),
                    }

                # Cleanup outside the exception
                # handler avoids retaining traceback
                # references to workload tensors.

                if failure is not None:

                    self.failures.append(failure)

                    self.cleanup()

                    print(
                        "[OOM] Stopping batch-size "
                        "escalation."
                    )

                    stop_search = True

                    break

                self.trials.append(trial)

                print(
                    f"Latency: "
                    f"{trial['median_wall_ms']:.3f} ms"
                )

                print(
                    f"Throughput: "
                    f"{trial['images_per_second']:.2f}"
                    " images/sec"
                )

                print(
                    f"Peak allocated: "
                    f"{trial['peak_allocated_mib']:.2f}"
                    " MiB"
                )

                print(
                    f"Peak reserved: "
                    f"{trial['peak_reserved_mib']:.2f}"
                    " MiB"
                )

            if stop_search:
                break

    # -----------------------------------------
    # Aggregate benchmark results
    # -----------------------------------------

    def aggregate_results(self):

        frame = pd.DataFrame(self.trials)

        if frame.empty:
            raise RuntimeError(
                "No successful benchmark trials."
            )

        metrics = frame.groupby(
            "batch_size",
            as_index=False,
        ).agg(
            successful_repeats=(
                "repeat",
                "count",
            ),
            median_wall_ms=(
                "median_wall_ms",
                "median",
            ),
            median_cuda_event_span_ms=(
                "median_cuda_event_span_ms",
                "median",
            ),
            images_per_second=(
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
            minimum_free_vram_mib=(
                "minimum_sampled_free_vram_mib",
                "min",
            ),
            maximum_temperature_c=(
                "maximum_sampled_temperature_c",
                "max",
            ),
        )

        metrics = metrics.sort_values(
            "batch_size"
        ).reset_index(drop=True)

        baseline = metrics.iloc[0]

        metrics["throughput_speedup"] = (
            metrics["images_per_second"]
            / baseline["images_per_second"]
        )

        metrics["relative_scaling_efficiency_pct"] = (
            metrics["throughput_speedup"]
            / (
                metrics["batch_size"]
                / baseline["batch_size"]
            )
            * 100
        )

        metrics["milliseconds_per_image"] = (
            metrics["median_wall_ms"]
            / metrics["batch_size"]
        )

        metrics["throughput_per_gib_allocated"] = (
            metrics["images_per_second"]
            / (metrics["peak_allocated_mib"] / 1024)
        )

        metrics["estimated_45000_image_seconds"] = (
            45000 / metrics["images_per_second"]
        )

        metrics["eligible_for_selection"] = (
            (
                metrics["successful_repeats"]
                == self.repeats
            )
            & (
                metrics["minimum_free_vram_mib"]
                >= self.min_free_vram
            )
            & (
                metrics["maximum_temperature_c"]
                < self.thermal_limit
            )
        )

        return metrics

    # -----------------------------------------
    # Configuration selection
    # -----------------------------------------

    def select_batch_sizes(self):

        eligible = self.metrics.loc[
            self.metrics["eligible_for_selection"]
        ].copy()

        if eligible.empty:

            return {
                "status": "no_eligible_configuration",
                "recommended_batch_size": None,
            }

        fastest = eligible.sort_values(
            ["images_per_second", "batch_size"],
            ascending=[False, True],
        ).iloc[0]

        # Prefer the smallest batch delivering
        # at least 95% of maximum throughput.

        threshold = (
            fastest["images_per_second"] * 0.95
        )

        near_optimal = eligible.loc[
            eligible["images_per_second"]
            >= threshold
        ]

        recommended = near_optimal.sort_values(
            "batch_size"
        ).iloc[0]

        memory_efficient = eligible.sort_values(
            "throughput_per_gib_allocated",
            ascending=False,
        ).iloc[0]

        return {
            "status": "selected",
            "fastest_batch_size":
                int(fastest["batch_size"]),
            "fastest_images_per_second":
                float(fastest["images_per_second"]),
            "largest_eligible_batch_size":
                int(eligible["batch_size"].max()),
            "recommended_batch_size":
                int(recommended["batch_size"]),
            "recommended_images_per_second":
                float(
                    recommended["images_per_second"]
                ),
            "recommended_peak_allocated_mib":
                float(
                    recommended["peak_allocated_mib"]
                ),
            "recommended_peak_reserved_mib":
                float(
                    recommended["peak_reserved_mib"]
                ),
            "recommended_minimum_free_vram_mib":
                float(
                    recommended["minimum_free_vram_mib"]
                ),
            "memory_efficient_batch_size":
                int(memory_efficient["batch_size"]),
            "throughput_retained_pct": float(
                recommended["images_per_second"]
                / fastest["images_per_second"]
                * 100
            ),
            "selection_policy": (
                "Smallest eligible batch size "
                "retaining at least 95 percent "
                "of maximum measured throughput."
            ),
        }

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

        axis.plot(
            self.metrics["batch_size"],
            self.metrics[column],
            marker="o",
            linewidth=2,
        )

        axis.set_title(title)
        axis.set_xlabel("Batch size")
        axis.set_ylabel(ylabel)

        axis.set_xticks(
            self.metrics["batch_size"]
        )

        axis.grid(alpha=0.25)

    def generate_plots(self):

        specifications = [
            (
                "images_per_second",
                "Training Throughput",
                "Images per second",
                "01_training_throughput.png",
            ),
            (
                "median_wall_ms",
                "Training Iteration Latency",
                "Milliseconds",
                "02_iteration_latency.png",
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
                "relative_scaling_efficiency_pct",
                "Relative Batch Scaling Efficiency",
                "Percentage",
                "05_scaling_efficiency.png",
            ),
            (
                "milliseconds_per_image",
                "Processing Time Per Image",
                "Milliseconds",
                "06_time_per_image.png",
            ),
            (
                "throughput_per_gib_allocated",
                "Memory Efficiency",
                "Images/sec per GiB",
                "07_memory_efficiency.png",
            ),
            (
                "estimated_45000_image_seconds",
                "Estimated Compute-Only Epoch Time",
                "Seconds",
                "08_estimated_epoch_time.png",
            ),
        ]

        for column, title, ylabel, filename in (
            specifications
        ):

            figure, axis = plt.subplots(
                figsize=(10, 6)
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
            4,
            2,
            figsize=(17, 21),
        )

        figure.suptitle(
            f"TITAN - {self.model_name} "
            "Batch-Size Optimization",
            fontsize=20,
            fontweight="bold",
        )

        for axis, specification in zip(
            axes.flat,
            specifications,
        ):

            column, title, ylabel, _ = specification

            self.draw_metric(
                axis,
                column,
                title,
                ylabel,
            )

        figure.tight_layout(
            rect=(0, 0, 1, 0.97)
        )

        self.save_figure(
            figure,
            "batch_size_dashboard.png",
        )

    # -----------------------------------------
    # Summary generation
    # -----------------------------------------

    def generate_summary(self):

        selection = self.select_batch_sizes()

        tested_sizes = sorted(
            set(
                row["batch_size"]
                for row in self.trials
            )
        )

        fully_tested_sizes = (
            self.metrics.loc[
                self.metrics["successful_repeats"]
                == self.repeats,
                "batch_size",
            ]
            .astype(int)
            .tolist()
        )

        status = (
            "completed"
            if (
                selection["status"] == "selected"
                and fully_tested_sizes
                == self.batch_sizes
                and not self.failures
            )
            else "bounded_search"
            if selection["status"] == "selected"
            else "partial"
        )

        summary_path = (
            self.output_dir
            / "batch_size_summary.json"
        )

        summary = {
            "status": status,
            "model_name": self.model_name,
            "parameter_count": self.parameter_count,
            "configuration": {
                "device": str(self.device),
                "gpu_name":
                    torch.cuda.get_device_name(
                        self.device
                    ),
                "precision": "fp32",
                "optimizer": self.optimizer_name,
                "layout": self.layout,
                "warmup": self.warmup,
                "iterations": self.iterations,
                "repeats": self.repeats,
                "thermal_limit_c":
                    self.thermal_limit,
                "min_free_vram_mib":
                    self.min_free_vram,
                "forecast_margin_mib":
                    self.forecast_margin,
            },
            "candidate_batch_sizes":
                self.batch_sizes,
            "tested_batch_sizes":
                tested_sizes,
            "fully_tested_batch_sizes":
                fully_tested_sizes,
            "untested_batch_sizes": [
                size
                for size in self.batch_sizes
                if size not in tested_sizes
            ],
            "successful_trials": len(self.trials),
            "failed_trials": self.failures,
            "memory_forecast_decisions":
                self.decisions,
            "batch_size_metrics": json.loads(
                self.metrics.to_json(
                    orient="records"
                )
            ),
            "selection": selection,
            "maximum_sampled_temperature_c": max(
                row["temperature_c"]
                for row in self.telemetry
            ),
            "minimum_sampled_free_vram_mib": min(
                row["free_vram_mib"]
                for row in self.telemetry
            ),
            "generated_files": (
                self.generated_files
                + [str(summary_path)]
            ),
            "notes": [
                "Synthetic CIFAR-100-shaped inputs.",
                "All experiments use FP32.",
                "Batch sizes are tested progressively.",
                "Memory forecasts are heuristic estimates.",
                "Forecasting cannot guarantee OOM prevention.",
                "Search stops after a forecast rejection or OOM.",
                "Thermal and memory checks are periodic.",
                "Gradient checks occur outside timed regions.",
                "The benchmark excludes data loading.",
                "Estimated epoch time assumes 45000 images.",
                "Estimated epoch time excludes validation, "
                "checkpointing and other training overhead.",
                "Different batch sizes imply different "
                "optimization dynamics during real training.",
                "Recommendations are provisional.",
                "No existing checkpoints or training "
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
        print("TITAN - ADAPTIVE BATCH-SIZE OPTIMIZATION")
        print("=" * 70)

        print(f"Model: {self.model_name}")
        print(f"Candidates: {self.batch_sizes}")
        print(f"Optimizer: {self.optimizer_name}")
        print(f"Layout: {self.layout}")
        print(f"Device: {self.device}")

        with torch.cuda.device(self.device):

            self.check_safety(
                "initial_preflight"
            )

            self.run_experiments()

        self.metrics = self.aggregate_results()

        self.export_csv(
            pd.DataFrame(self.trials),
            "batch_size_trials.csv",
        )

        self.export_csv(
            pd.DataFrame(self.iteration_records),
            "batch_size_iterations.csv",
        )

        self.export_csv(
            self.metrics,
            "batch_size_metrics.csv",
        )

        self.export_csv(
            pd.DataFrame(self.decisions),
            "memory_forecast_decisions.csv",
        )

        self.export_csv(
            pd.DataFrame(self.telemetry),
            "gpu_safety_telemetry.csv",
        )

        self.generate_plots()

        summary = self.generate_summary()

        print("\n" + "=" * 70)
        print("BATCH-SIZE BENCHMARK SUMMARY")
        print("=" * 70)

        columns = [
            "batch_size",
            "median_wall_ms",
            "images_per_second",
            "peak_allocated_mib",
            "peak_reserved_mib",
            "minimum_free_vram_mib",
            "eligible_for_selection",
        ]

        print(
            self.metrics[columns].to_string(
                index=False,
                float_format=lambda value:
                    f"{value:.3f}",
            )
        )

        selection = summary["selection"]

        print(
            "\nFastest batch size: "
            f"{selection.get('fastest_batch_size')}"
        )

        print(
            "Largest eligible batch size: "
            f"{selection.get('largest_eligible_batch_size')}"
        )

        print(
            "Recommended batch size: "
            f"{selection.get('recommended_batch_size')}"
        )

        print(
            "Memory-efficient batch size: "
            f"{selection.get('memory_efficient_batch_size')}"
        )

        print(
            "Maximum sampled temperature: "
            f"{summary['maximum_sampled_temperature_c']:.1f} C"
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
            "TITAN Adaptive Batch-Size Benchmark"
        )
    )

    parser.add_argument(
        "--model",
        choices=MODELS,
        default="convnext_tiny",
    )

    parser.add_argument(
        "--batch-sizes",
        nargs="+",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--optimizer",
        choices=tuple(IMPLEMENTATIONS),
        default="standard",
    )

    parser.add_argument(
        "--layout",
        choices=tuple(LAYOUTS),
        default="contiguous",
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
        "--forecast-margin",
        type=int,
        default=256,
    )

    parser.add_argument(
        "--dpi",
        type=int,
        default=150,
    )

    args = parser.parse_args()

    benchmark = BatchSizeBenchmark(
        model_name=args.model,
        batch_sizes=args.batch_sizes,
        optimizer_name=args.optimizer,
        layout=args.layout,
        warmup=args.warmup,
        iterations=args.iterations,
        repeats=args.repeats,
        device=args.device,
        thermal_limit=args.thermal_limit,
        min_free_vram=args.min_free_vram,
        forecast_margin=args.forecast_margin,
        dpi=args.dpi,
    )

    summary = benchmark.run()

    if summary["status"] == "partial":
        sys.exit(1)


if __name__ == "__main__":
    main()
