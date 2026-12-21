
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

from torch.utils.checkpoint import checkpoint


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
    / "activation_checkpoint_benchmark"
)

MIB = 1024 ** 2

MODES = (
    "conventional",
    "checkpointed",
)


class ActivationCheckpointBenchmark(OptimizerBenchmark):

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

        if iterations < 2:
            raise ValueError(
                "At least two iterations are required."
            )

        if optimizer_name not in IMPLEMENTATIONS:
            raise ValueError(
                "Unsupported optimizer."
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
        self.generated_files = []
        self.failures = []

        self.parameter_count = None
        self.numerical_result = None
        self.metrics = None

    # -----------------------------------------
    # Checkpointed forward propagation
    # -----------------------------------------

    @staticmethod
    def forward_model(model, images, mode):

        if mode == "conventional":
            return model(images)

        if mode == "checkpointed":

            return checkpoint(
                model,
                images,
                use_reentrant=False,
                preserve_rng_state=True,
            )

        raise ValueError(
            f"Unsupported mode: {mode}"
        )

    # -----------------------------------------
    # Numerical validation
    # -----------------------------------------

    def capture_snapshot(self, mode):

        self.cleanup()

        self.check_safety(
            f"{mode}_numerical_preflight"
        )

        model = None
        images = None
        labels = None
        criterion = None
        logits = None
        loss = None

        try:

            model, images, labels, criterion = (
                self.prepare_model()
            )

            model.eval()

            model.zero_grad(
                set_to_none=True
            )

            logits = self.forward_model(
                model,
                images,
                mode,
            )

            loss = criterion(
                logits,
                labels,
            )

            loss.backward()

            self.synchronize()

            self.validate_loss(loss)

            if not torch.isfinite(
                logits
            ).all().item():

                raise RuntimeError(
                    "Non-finite logits."
                )

            gradients = {}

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

                if not torch.isfinite(
                    gradient
                ).all().item():

                    raise RuntimeError(
                        f"Non-finite gradient: {name}"
                    )

                gradients[name] = gradient

            if not gradients:
                raise RuntimeError(
                    "No gradients captured."
                )

            snapshot = {
                "logits":
                    logits.detach().float().cpu(),
                "loss":
                    float(loss.item()),
                "gradients":
                    gradients,
            }

            self.check_safety(
                f"{mode}_numerical_complete"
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
            "conventional"
        )

        candidate = self.capture_snapshot(
            "checkpointed"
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

        difference_squared = 0.0
        reference_squared = 0.0
        maximum_gradient_error = 0.0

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

        gradient_relative_l2 = (
            difference_squared ** 0.5
            / max(
                reference_squared ** 0.5,
                1e-12,
            )
        )

        loss_difference = abs(
            candidate["loss"]
            - reference["loss"]
        )

        passed = (
            logits_relative_l2 <= 1e-3
            and gradient_relative_l2 <= 1e-3
            and loss_difference <= 1e-3
        )

        self.numerical_result = {
            "status": "completed",
            "numerical_screen_passed": passed,
            "conventional_loss":
                reference["loss"],
            "checkpointed_loss":
                candidate["loss"],
            "absolute_loss_difference":
                loss_difference,
            "logits_relative_l2_error":
                logits_relative_l2,
            "gradient_relative_l2_error":
                gradient_relative_l2,
            "maximum_gradient_absolute_error":
                maximum_gradient_error,
            "relative_l2_threshold": 1e-3,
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
            f"Numerical screen passed: {passed}"
        )

        return self.numerical_result

    # -----------------------------------------
    # Complete training iteration
    # -----------------------------------------

    def training_iteration(
        self,
        model,
        optimizer,
        criterion,
        images,
        labels,
        mode,
    ):

        optimizer.zero_grad(
            set_to_none=True
        )

        logits = self.forward_model(
            model,
            images,
            mode,
        )

        loss = criterion(
            logits,
            labels,
        )

        loss.backward()

        optimizer.step()

        return loss.detach()

    @staticmethod
    def validate_gradients(model):

        flags = [
            torch.isfinite(parameter.grad).all()
            for parameter in model.parameters()
            if parameter.grad is not None
        ]

        if not flags:
            raise RuntimeError(
                "No gradients generated."
            )

        if not torch.stack(flags).all().item():
            raise RuntimeError(
                "Non-finite gradients detected."
            )

    # -----------------------------------------
    # Training benchmark
    # -----------------------------------------

    def run_trial(
        self,
        mode,
        repeat,
        execution_order,
    ):

        self.cleanup()

        self.check_safety(
            f"{mode}_preflight"
        )

        model = None
        optimizer = None
        criterion = None
        images = None
        labels = None
        loss = None

        records = []

        try:

            model, images, labels, criterion = (
                self.prepare_model()
            )

            model.train()

            optimizer = self.build_optimizer(
                model.parameters(),
                self.optimizer_name,
            )

            self.synchronize()

            torch.cuda.reset_peak_memory_stats(
                self.device
            )

            for index in range(self.warmup):

                loss = self.training_iteration(
                    model,
                    optimizer,
                    criterion,
                    images,
                    labels,
                    mode,
                )

                self.synchronize()

                self.validate_loss(loss)

                self.check_safety(
                    f"{mode}_warmup_{index}"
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
                    f"{mode}_iteration_{index}"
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
                    criterion,
                    images,
                    labels,
                    mode,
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
                    "mode": mode,
                    "repeat": repeat,
                    "iteration": index,
                    "wall_ms": wall_ms,
                    "cuda_event_span_ms": cuda_ms,
                    "images_per_second": (
                        self.batch_size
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
                    f"{mode}_iteration_done"
                )

            self.validate_gradients(model)

            self.check_safety(
                f"{mode}_trial_complete"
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
                "mode": mode,
                "repeat": repeat,
                "execution_order": execution_order,
                "batch_size": self.batch_size,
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
                    self.batch_size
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
                "gradient_screen_passed": True,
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
    # Randomized benchmark execution
    # -----------------------------------------

    def run_experiments(self):

        rng = random.Random(42)

        execution_order = 0

        for repeat in range(
            1,
            self.repeats + 1,
        ):

            order = list(MODES)

            rng.shuffle(order)

            for mode in order:

                execution_order += 1

                print(
                    f"\n[TRIAL {execution_order}] "
                    f"{mode} | Repeat {repeat}"
                )

                # Safety violations and unexpected
                # errors terminate the experiment.

                result = self.run_trial(
                    mode,
                    repeat,
                    execution_order,
                )

                self.trials.append(result)

                print(
                    f"Latency: "
                    f"{result['median_wall_ms']:.3f} ms"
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

    # -----------------------------------------
    # Aggregate results
    # -----------------------------------------

    def aggregate_results(self):

        frame = pd.DataFrame(self.trials)

        metrics = frame.groupby(
            "mode",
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
        )

        baseline = metrics.loc[
            metrics["mode"] == "conventional"
        ].iloc[0]

        metrics["memory_saved_mib"] = (
            baseline["peak_allocated_mib"]
            - metrics["peak_allocated_mib"]
        )

        metrics["memory_reduction_pct"] = (
            metrics["memory_saved_mib"]
            / baseline["peak_allocated_mib"]
            * 100
        )

        metrics["latency_overhead_pct"] = (
            metrics["median_wall_ms"]
            / baseline["median_wall_ms"]
            - 1
        ) * 100

        metrics["throughput_retained_pct"] = (
            metrics["images_per_second"]
            / baseline["images_per_second"]
            * 100
        )

        metrics["images_per_second_per_gib"] = (
            metrics["images_per_second"]
            / (
                metrics["peak_allocated_mib"]
                / 1024
            )
        )

        return metrics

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

        axis.bar(
            self.metrics["mode"],
            self.metrics[column],
        )

        axis.set_title(title)
        axis.set_ylabel(ylabel)
        axis.grid(axis="y", alpha=0.25)

    def generate_plots(self):

        specifications = [
            (
                "median_wall_ms",
                "Training Iteration Latency",
                "Milliseconds",
                "01_training_latency.png",
            ),
            (
                "images_per_second",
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
                "memory_reduction_pct",
                "Allocated Memory Reduction",
                "Percentage",
                "05_memory_reduction.png",
            ),
            (
                "latency_overhead_pct",
                "Additional Training Latency",
                "Percentage",
                "06_latency_overhead.png",
            ),
            (
                "images_per_second_per_gib",
                "Memory Efficiency",
                "Images/sec per GiB",
                "07_memory_efficiency.png",
            ),
            (
                "throughput_retained_pct",
                "Throughput Retained",
                "Percentage",
                "08_throughput_retained.png",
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
            4,
            2,
            figsize=(17, 21),
        )

        figure.suptitle(
            f"TITAN - {self.model_name} "
            "Activation Checkpointing",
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
            "activation_checkpoint_dashboard.png",
        )

    # -----------------------------------------
    # Recommendation engine
    # -----------------------------------------

    def generate_summary(self):

        candidate = self.metrics.loc[
            self.metrics["mode"] == "checkpointed"
        ].iloc[0]

        numerical_passed = bool(
            self.numerical_result[
                "numerical_screen_passed"
            ]
        )

        recommendation = "conventional"

        reason = (
            "Retain conventional training "
            "for the tested batch size."
        )

        if (
            numerical_passed
            and candidate["successful_repeats"]
            == self.repeats
            and candidate["memory_reduction_pct"]
            >= 15
            and candidate["throughput_retained_pct"]
            >= 80
        ):

            recommendation = (
                "checkpointing_candidate"
            )

            reason = (
                "Checkpointing saved at least "
                "15 percent allocated memory "
                "while retaining at least "
                "80 percent throughput. "
                "Validate with larger batches "
                "before adopting."
            )

        elif not numerical_passed:

            reason = (
                "Checkpointing failed the "
                "provisional numerical screen."
            )

        summary_path = (
            self.output_dir
            / "activation_checkpoint_summary.json"
        )

        summary = {
            "status": "completed",
            "model_name": self.model_name,
            "parameter_count":
                self.parameter_count,
            "configuration": {
                "batch_size": self.batch_size,
                "precision": "fp32",
                "optimizer": self.optimizer_name,
                "checkpoint_scope": "whole_model",
                "use_reentrant": False,
                "preserve_rng_state": True,
                "warmup": self.warmup,
                "iterations": self.iterations,
                "repeats": self.repeats,
                "device": str(self.device),
                "gpu_name":
                    torch.cuda.get_device_name(
                        self.device
                    ),
                "thermal_limit_c":
                    self.thermal_limit,
                "min_free_vram_mib":
                    self.min_free_vram,
            },
            "successful_trials":
                len(self.trials),
            "numerical_comparison":
                self.numerical_result,
            "checkpoint_metrics": json.loads(
                self.metrics.to_json(
                    orient="records"
                )
            ),
            "provisional_recommendation":
                recommendation,
            "recommendation_reason":
                reason,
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
                "Both modes use FP32.",
                "Non-reentrant checkpointing is used.",
                "RNG state preservation is enabled.",
                "Whole-model checkpointing is tested.",
                "Selective block checkpointing "
                "is not evaluated.",
                "Numerical comparison uses eval mode.",
                "Training benchmarks use train mode.",
                "Memory metrics include warmup peaks.",
                "DataLoader overhead is excluded.",
                "Safety monitoring is periodic.",
                "Checkpointing does not reduce "
                "parameter or optimizer state memory.",
                "Recommendation thresholds are "
                "provisional engineering heuristics.",
                "No existing model files or training "
                "checkpoints are modified.",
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
            "TITAN - ACTIVATION CHECKPOINTING"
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

            self.numerical_comparison()

            self.cleanup()

            self.run_experiments()

        self.metrics = self.aggregate_results()

        self.export_csv(
            pd.DataFrame(self.trials),
            "activation_checkpoint_trials.csv",
        )

        self.export_csv(
            pd.DataFrame(self.iteration_records),
            "activation_checkpoint_iterations.csv",
        )

        self.export_csv(
            self.metrics,
            "activation_checkpoint_metrics.csv",
        )

        self.export_csv(
            pd.DataFrame([self.numerical_result]),
            "checkpoint_numerical_comparison.csv",
        )

        self.export_csv(
            pd.DataFrame(self.telemetry),
            "gpu_safety_telemetry.csv",
        )

        self.generate_plots()

        summary = self.generate_summary()

        print("\n" + "=" * 70)

        print(
            "ACTIVATION CHECKPOINTING SUMMARY"
        )

        print("=" * 70)

        columns = [
            "mode",
            "median_wall_ms",
            "images_per_second",
            "peak_allocated_mib",
            "memory_reduction_pct",
            "latency_overhead_pct",
            "throughput_retained_pct",
        ]

        print(
            self.metrics[columns].to_string(
                index=False,
                float_format=lambda value:
                    f"{value:.3f}",
            )
        )

        print(
            "\nNumerical screen passed: "
            f"{self.numerical_result['numerical_screen_passed']}"
        )

        print(
            "Provisional recommendation: "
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
            "TITAN Activation Checkpoint Benchmark"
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

    benchmark = ActivationCheckpointBenchmark(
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

    benchmark.run()


if __name__ == "__main__":
    main()
