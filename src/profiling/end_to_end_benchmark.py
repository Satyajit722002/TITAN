
from __future__ import annotations

import argparse
import gc
import json
import multiprocessing
import random
import statistics
import sys
import time

from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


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


DATA_ROOT = (
    PROJECT_ROOT / "data" / "raw" / "cifar100"
)

# Ensure local dataset modules are discoverable.
DATASETS_ROOT = PROJECT_ROOT / "src" / "datasets"

if str(DATASETS_ROOT) not in sys.path:
    sys.path.insert(0, str(DATASETS_ROOT))

from src.datasets.cifar100_dataset import SPLIT_PATH

OUTPUT_ROOT = (
    PROJECT_ROOT / "outputs" / "profiling"
    / "end_to_end_benchmark"
)

MIB = 1024 ** 2
SEED = 42

LOADER_CONFIGURATIONS = {
    "baseline": {
        "workers": 0,
        "pin_memory": False,
    },
    "pinned_baseline": {
        "workers": 0,
        "pin_memory": True,
    },
    "workers_2": {
        "workers": 2,
        "pin_memory": True,
    },
    "workers_4": {
        "workers": 4,
        "pin_memory": True,
    },
}

LAYOUTS = {
    "contiguous": torch.contiguous_format,
    "channels_last": torch.channels_last,
}


def seed_worker(worker_id):

    worker_seed = torch.initial_seed() % (2 ** 32)

    random.seed(worker_seed)
    np.random.seed(worker_seed)


class EndToEndBenchmark(OptimizerBenchmark):

    def __init__(
        self,
        model_name="convnext_tiny",
        batch_size=4,
        warmup=3,
        iterations=20,
        repeats=3,
        optimizer_name="standard",
        layout="contiguous",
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
        self.layout = layout
        self.device = torch.device(device)
        self.thermal_limit = thermal_limit
        self.min_free_vram = min_free_vram
        self.dpi = dpi

        if model_name not in MODELS:
            raise ValueError("Unsupported model.")

        if optimizer_name not in IMPLEMENTATIONS:
            raise ValueError("Unsupported optimizer.")

        if layout not in LAYOUTS:
            raise ValueError("Unsupported memory layout.")

        if not 1 <= batch_size <= 32:
            raise ValueError("Batch size must be 1-32.")

        if not 1 <= warmup <= 10:
            raise ValueError("Warmup must be 1-10.")

        if not 5 <= iterations <= 100:
            raise ValueError("Iterations must be 5-100.")

        if not 2 <= repeats <= 5:
            raise ValueError("Repeats must be 2-5.")

        if not 50 <= thermal_limit <= 85:
            raise ValueError("Invalid thermal threshold.")

        if min_free_vram < 512:
            raise ValueError("Minimum free VRAM is 512 MiB.")

        if dpi <= 0:
            raise ValueError("DPI must be positive.")

        if (
            self.device.type != "cuda"
            or not torch.cuda.is_available()
        ):
            raise RuntimeError("CUDA GPU is required.")

        timestamp = datetime.now(
            timezone.utc
        ).strftime("%Y%m%dT%H%M%S_%fZ")

        self.output_dir = (
            OUTPUT_ROOT / model_name / timestamp
        )

        self.output_dir.mkdir(
            parents=True,
            exist_ok=False,
        )

        self.dataset = None
        self.parameter_count = None
        self.trials = []
        self.iteration_records = []
        self.stage_records = []
        self.telemetry = []
        self.generated_files = []
        self.metrics = None

    # -----------------------------------------
    # Actual CIFAR-100 dataset
    # -----------------------------------------

    def prepare_dataset(self):

        transform = transforms.Compose([
            transforms.RandomCrop(
                32,
                padding=4,
                padding_mode="reflect",
            ),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=(
                    0.5070420877587145,
                    0.4866209038841231,
                    0.4412916291360295,
                ),
                std=(
                    0.26725825995588215,
                    0.25643577862547895,
                    0.2761462458375908,
                ),
            ),
        ])

        dataset = datasets.CIFAR100(
            root=str(DATA_ROOT),
            train=True,
            download=False,
            transform=transform,
        )

        if len(dataset) != 50000:
            raise RuntimeError(
                "Unexpected CIFAR-100 dataset size."
            )

        if not SPLIT_PATH.exists():
            raise FileNotFoundError(
                f"Training split not found: {SPLIT_PATH}"
            )

        with np.load(
            SPLIT_PATH,
            allow_pickle=False,
        ) as split:

            if "train_indices" not in split.files:
                raise KeyError(
                    "Expected train_indices in splits.npz. "
                    f"Available keys: {split.files}"
                )

            train_indices = np.asarray(
                split["train_indices"]
            )

        if (
            train_indices.ndim != 1
            or len(train_indices) != 45000
            or not np.issubdtype(
                train_indices.dtype,
                np.integer,
            )
            or len(np.unique(train_indices)) != 45000
            or train_indices.min() < 0
            or train_indices.max() >= len(dataset)
        ):
            raise RuntimeError(
                "Invalid training split indices."
            )

        # Separate passes for throughput and
        # synchronized stage diagnostics.

        required_samples = (
            2 * (self.warmup + self.iterations)
            * self.batch_size
        )

        if required_samples > len(train_indices):
            raise RuntimeError(
                "Insufficient training samples."
            )

        generator = np.random.default_rng(SEED)

        selected_indices = generator.permutation(
            train_indices
        )[:required_samples]

        self.dataset = Subset(
            dataset,
            selected_indices.tolist(),
        )

        print(f"Training split: {len(train_indices)}")
        print(f"Benchmark subset: {len(self.dataset)}")
        print("Held-out test split is not used.")

    # -----------------------------------------
    # DataLoader configuration
    # -----------------------------------------

    def build_loader(self, configuration):

        settings = LOADER_CONFIGURATIONS[
            configuration
        ]

        workers = settings["workers"]

        generator = torch.Generator()
        generator.manual_seed(SEED)

        options = {
            "dataset": self.dataset,
            "batch_size": self.batch_size,
            "shuffle": False,
            "drop_last": True,
            "num_workers": workers,
            "pin_memory": settings["pin_memory"],
            "persistent_workers": workers > 0,
            "worker_init_fn": seed_worker,
            "generator": generator,
        }

        if workers > 0:

            options["prefetch_factor"] = 2
            options["timeout"] = 60

        return DataLoader(**options)

    # -----------------------------------------
    # Transfer and training operations
    # -----------------------------------------

    def transfer_batch(self, batch):

        images, labels = batch

        pinned = (
            images.is_pinned()
            and labels.is_pinned()
        )

        images = images.to(
            device=self.device,
            non_blocking=pinned,
            memory_format=LAYOUTS[self.layout],
        )

        labels = labels.to(
            device=self.device,
            non_blocking=pinned,
        )

        return images, labels, pinned

    @staticmethod
    def training_iteration(
        model,
        optimizer,
        criterion,
        images,
        labels,
    ):

        optimizer.zero_grad(set_to_none=True)

        logits = model(images)

        loss = criterion(logits, labels)

        loss.backward()

        optimizer.step()

        return loss.detach()

    def warmup_workload(
        self,
        iterator,
        model,
        optimizer,
        criterion,
        configuration,
    ):

        for index in range(self.warmup):

            batch = next(iterator)

            images, labels, _ = (
                self.transfer_batch(batch)
            )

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
                f"{configuration}_warmup_{index}"
            )

    # -----------------------------------------
    # End-to-end throughput measurement
    # -----------------------------------------

    def benchmark_pipeline(
        self,
        iterator,
        model,
        optimizer,
        criterion,
        configuration,
        repeat,
    ):

        records = []
        losses = []

        self.synchronize()

        torch.cuda.reset_peak_memory_stats(
            self.device
        )

        self.check_safety(
            f"{configuration}_pipeline_start"
        )

        wall_start = time.perf_counter()

        for index in range(
            1,
            self.iterations + 1,
        ):

            retrieval_start = time.perf_counter()

            batch = next(iterator)

            retrieval_ms = (
                time.perf_counter()
                - retrieval_start
            ) * 1000

            images, labels, pinned = (
                self.transfer_batch(batch)
            )

            loss = self.training_iteration(
                model,
                optimizer,
                criterion,
                images,
                labels,
            )

            # Avoid per-iteration scalar extraction
            # and explicit CUDA synchronization.

            losses.append(loss)

            records.append({
                "configuration": configuration,
                "repeat": repeat,
                "iteration": index,
                "samples": self.batch_size,
                "host_batch_wait_ms": retrieval_ms,
                "actually_pinned": pinned,
            })

        # Synchronize only at the end of the window.

        self.synchronize()

        elapsed_seconds = (
            time.perf_counter() - wall_start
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

        loss_values = (
            torch.stack(losses)
            .float()
            .cpu()
            .tolist()
        )

        if not np.isfinite(loss_values).all():
            raise RuntimeError(
                "Non-finite training loss detected."
            )

        self.check_safety(
            f"{configuration}_pipeline_complete"
        )

        for record, loss_value in zip(
            records,
            loss_values,
        ):

            record["diagnostic_loss"] = loss_value

        self.iteration_records.extend(records)

        samples = (
            self.iterations * self.batch_size
        )

        return {
            "elapsed_seconds": elapsed_seconds,
            "samples": samples,
            "images_per_second": (
                samples / elapsed_seconds
            ),
            "average_iteration_ms": (
                elapsed_seconds
                / self.iterations
                * 1000
            ),
            "median_host_batch_wait_ms":
                statistics.median(
                    row["host_batch_wait_ms"]
                    for row in records
                ),
            "peak_allocated_mib": peak_allocated,
            "peak_reserved_mib": peak_reserved,
            "actually_pinned": all(
                row["actually_pinned"]
                for row in records
            ),
            "mean_diagnostic_loss":
                statistics.mean(loss_values),
        }

    # -----------------------------------------
    # Isolated stage diagnostics
    # -----------------------------------------

    def measure_stage(self, operation):

        self.synchronize()

        start = time.perf_counter()

        result = operation()

        self.synchronize()

        elapsed_ms = (
            time.perf_counter() - start
        ) * 1000

        return result, elapsed_ms

    def benchmark_stages(
        self,
        iterator,
        model,
        optimizer,
        criterion,
        configuration,
        repeat,
    ):

        records = []

        for index in range(
            1,
            self.iterations + 1,
        ):

            self.check_safety(
                f"{configuration}_stage_{index}"
            )

            self.synchronize()

            start = time.perf_counter()

            batch = next(iterator)

            loading_ms = (
                time.perf_counter() - start
            ) * 1000

            transferred, transfer_ms = (
                self.measure_stage(
                    lambda: self.transfer_batch(batch)
                )
            )

            images, labels, pinned = transferred

            _, reset_ms = self.measure_stage(
                lambda: optimizer.zero_grad(
                    set_to_none=True
                )
            )

            logits, forward_ms = (
                self.measure_stage(
                    lambda: model(images)
                )
            )

            loss, loss_ms = self.measure_stage(
                lambda: criterion(logits, labels)
            )

            _, backward_ms = self.measure_stage(
                loss.backward
            )

            _, optimizer_ms = self.measure_stage(
                optimizer.step
            )

            self.validate_loss(loss)

            stages = {
                "data_loading": loading_ms,
                "host_to_device": transfer_ms,
                "gradient_reset": reset_ms,
                "forward": forward_ms,
                "loss": loss_ms,
                "backward": backward_ms,
                "optimizer": optimizer_ms,
            }

            for stage, duration in stages.items():

                records.append({
                    "configuration": configuration,
                    "repeat": repeat,
                    "iteration": index,
                    "stage": stage,
                    "wall_ms": duration,
                    "actually_pinned": pinned,
                })

            del logits, loss, images, labels
            del transferred, batch

            self.check_safety(
                f"{configuration}_stage_complete"
            )

        self.stage_records.extend(records)

    # -----------------------------------------
    # Individual benchmark trial
    # -----------------------------------------

    def run_trial(
        self,
        configuration,
        repeat,
        execution_order,
    ):

        self.cleanup()

        self.check_safety(
            f"{configuration}_preflight"
        )

        telemetry_start = len(self.telemetry)

        model = None
        optimizer = None
        criterion = None
        loader = None
        iterator = None

        try:

            random.seed(SEED)
            np.random.seed(SEED)
            torch.manual_seed(SEED)

            model, synthetic_images, synthetic_labels, criterion = (
                self.prepare_model()
            )

            # Synthetic inputs are not used.

            del synthetic_images, synthetic_labels

            model = model.to(
                memory_format=LAYOUTS[self.layout]
            )

            model.train()

            optimizer = self.build_optimizer(
                model.parameters(),
                self.optimizer_name,
            )

            loader = self.build_loader(
                configuration
            )

            startup_start = time.perf_counter()

            iterator = iter(loader)

            first_batch = next(iterator)

            startup_ms = (
                time.perf_counter()
                - startup_start
            ) * 1000

            # Use the first batch for warmup.

            images, labels, _ = (
                self.transfer_batch(first_batch)
            )

            loss = self.training_iteration(
                model,
                optimizer,
                criterion,
                images,
                labels,
            )

            self.synchronize()
            self.validate_loss(loss)

            del first_batch, images, labels, loss

            for index in range(self.warmup - 1):

                batch = next(iterator)

                images, labels, _ = (
                    self.transfer_batch(batch)
                )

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
                    f"{configuration}_warmup_{index}"
                )

                del batch, images, labels, loss

            pipeline_metrics = (
                self.benchmark_pipeline(
                    iterator,
                    model,
                    optimizer,
                    criterion,
                    configuration,
                    repeat,
                )
            )

            # Separate synchronized diagnostics.
            # These measurements do not contribute
            # to the end-to-end throughput result.

            self.warmup_workload(
                iterator,
                model,
                optimizer,
                criterion,
                configuration,
            )

            self.benchmark_stages(
                iterator,
                model,
                optimizer,
                criterion,
                configuration,
                repeat,
            )

            samples = self.telemetry[
                telemetry_start:
            ]

            return {
                "configuration": configuration,
                "repeat": repeat,
                "execution_order": execution_order,
                "batch_size": self.batch_size,
                "workers": LOADER_CONFIGURATIONS[
                    configuration
                ]["workers"],
                "pin_memory": LOADER_CONFIGURATIONS[
                    configuration
                ]["pin_memory"],
                "startup_ms": startup_ms,
                **pipeline_metrics,
                "maximum_temperature_c": max(
                    row["temperature_c"]
                    for row in samples
                ),
                "minimum_free_vram_mib": min(
                    row["free_vram_mib"]
                    for row in samples
                ),
            }

        finally:

            iterator = None
            loader = None
            optimizer = None
            model = None
            criterion = None

            gc.collect()

            self.cleanup()

    # -----------------------------------------
    # Randomized experiment execution
    # -----------------------------------------

    def run_experiments(self):

        rng = random.Random(SEED)

        execution_order = 0

        for repeat in range(
            1,
            self.repeats + 1,
        ):

            order = list(
                LOADER_CONFIGURATIONS
            )

            rng.shuffle(order)

            for configuration in order:

                execution_order += 1

                print(
                    f"\n[TRIAL {execution_order}] "
                    f"{configuration} | Repeat {repeat}"
                )

                result = self.run_trial(
                    configuration,
                    repeat,
                    execution_order,
                )

                self.trials.append(result)

                print(
                    f"Throughput: "
                    f"{result['images_per_second']:.2f}"
                    " images/sec"
                )

                print(
                    f"Batch wait: "
                    f"{result['median_host_batch_wait_ms']:.3f}"
                    " ms"
                )

                print(
                    f"Peak allocated: "
                    f"{result['peak_allocated_mib']:.2f}"
                    " MiB"
                )

    # -----------------------------------------
    # Aggregate performance metrics
    # -----------------------------------------

    def aggregate_results(self):

        frame = pd.DataFrame(self.trials)

        metrics = frame.groupby(
            "configuration",
            as_index=False,
        ).agg(
            successful_repeats=("repeat", "count"),
            workers=("workers", "first"),
            pin_memory=("pin_memory", "first"),
            actually_pinned=("actually_pinned", "all"),
            startup_ms=("startup_ms", "median"),
            images_per_second=(
                "images_per_second", "median"
            ),
            throughput_std=(
                "images_per_second", "std"
            ),
            throughput_mean=(
                "images_per_second", "mean"
            ),
            average_iteration_ms=(
                "average_iteration_ms", "median"
            ),
            median_host_batch_wait_ms=(
                "median_host_batch_wait_ms", "median"
            ),
            peak_allocated_mib=(
                "peak_allocated_mib", "max"
            ),
            peak_reserved_mib=(
                "peak_reserved_mib", "max"
            ),
            maximum_temperature_c=(
                "maximum_temperature_c", "max"
            ),
            minimum_free_vram_mib=(
                "minimum_free_vram_mib", "min"
            ),
        )

        baseline = metrics.loc[
            metrics["configuration"] == "baseline"
        ].iloc[0]

        metrics["throughput_speedup"] = (
            metrics["images_per_second"]
            / baseline["images_per_second"]
        )

        metrics["throughput_improvement_pct"] = (
            metrics["throughput_speedup"] - 1
        ) * 100

        metrics["throughput_cv_pct"] = (
            metrics["throughput_std"]
            / metrics["throughput_mean"]
            * 100
        )

        metrics["estimated_epoch_minutes"] = (
            45000
            / metrics["images_per_second"]
            / 60
        )

        metrics["eligible"] = (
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
            & (
                ~metrics["pin_memory"]
                | metrics["actually_pinned"]
            )
        )

        return metrics.sort_values(
            "images_per_second",
            ascending=False,
        ).reset_index(drop=True)

    def aggregate_stages(self):

        frame = pd.DataFrame(
            self.stage_records
        )

        return frame.groupby(
            ["configuration", "stage"],
            as_index=False,
        ).agg(
            samples=("wall_ms", "count"),
            median_wall_ms=("wall_ms", "median"),
            mean_wall_ms=("wall_ms", "mean"),
            maximum_wall_ms=("wall_ms", "max"),
        )

    # -----------------------------------------
    # Configuration recommendation
    # -----------------------------------------

    def select_configuration(self):

        eligible = self.metrics.loc[
            self.metrics["eligible"]
        ]

        if eligible.empty:

            return {
                "status": "no_eligible_configuration"
            }

        fastest = eligible.iloc[0]

        candidates = eligible.loc[
            eligible["images_per_second"]
            >= fastest["images_per_second"] * 0.95
        ]

        recommended = candidates.sort_values(
            ["workers", "images_per_second"],
            ascending=[True, False],
        ).iloc[0]

        return {
            "status": "selected",
            "fastest_configuration":
                fastest["configuration"],
            "fastest_images_per_second":
                float(fastest["images_per_second"]),
            "recommended_configuration":
                recommended["configuration"],
            "recommended_workers":
                int(recommended["workers"]),
            "recommended_pin_memory":
                bool(recommended["pin_memory"]),
            "recommended_images_per_second":
                float(recommended["images_per_second"]),
            "throughput_retained_pct": float(
                recommended["images_per_second"]
                / fastest["images_per_second"]
                * 100
            ),
            "selection_policy": (
                "Fewest workers among eligible "
                "configurations retaining at least "
                "95 percent of maximum throughput."
            ),
        }

    # -----------------------------------------
    # Performance visualization
    # -----------------------------------------

    def draw_metric(
        self,
        axis,
        column,
        title,
        ylabel,
    ):

        axis.bar(
            self.metrics["configuration"],
            self.metrics[column],
        )

        axis.set_title(title)
        axis.set_ylabel(ylabel)

        axis.tick_params(
            axis="x",
            labelrotation=15,
        )

        axis.grid(axis="y", alpha=0.25)

    def generate_plots(self, stage_metrics):

        specifications = [
            (
                "images_per_second",
                "End-to-End Training Throughput",
                "Images/sec",
                "01_pipeline_throughput.png",
            ),
            (
                "median_host_batch_wait_ms",
                "Host Batch Retrieval Latency",
                "Milliseconds",
                "02_batch_wait.png",
            ),
            (
                "average_iteration_ms",
                "Average Pipeline Iteration Time",
                "Milliseconds",
                "03_iteration_latency.png",
            ),
            (
                "peak_allocated_mib",
                "Peak Allocated GPU Memory",
                "MiB",
                "04_allocated_memory.png",
            ),
            (
                "startup_ms",
                "DataLoader Startup Latency",
                "Milliseconds",
                "05_loader_startup.png",
            ),
            (
                "throughput_speedup",
                "Speedup vs Baseline",
                "Speedup (x)",
                "06_pipeline_speedup.png",
            ),
            (
                "estimated_epoch_minutes",
                "Estimated Training Epoch Duration",
                "Minutes",
                "07_estimated_epoch_time.png",
            ),
            (
                "maximum_temperature_c",
                "Maximum Sampled GPU Temperature",
                "Celsius",
                "08_gpu_temperature.png",
            ),
        ]

        for column, title, ylabel, filename in (
            specifications
        ):

            figure, axis = plt.subplots(
                figsize=(10, 6)
            )

            self.draw_metric(
                axis, column, title, ylabel
            )

            figure.tight_layout()

            self.save_figure(figure, filename)

        pivot = stage_metrics.pivot(
            index="configuration",
            columns="stage",
            values="median_wall_ms",
        )

        figure, axis = plt.subplots(
            figsize=(12, 7)
        )

        pivot.plot(
            kind="bar",
            stacked=True,
            ax=axis,
        )

        axis.set_title(
            "Isolated Stage Latency Diagnostics"
        )

        axis.set_ylabel("Milliseconds")
        axis.set_xlabel("DataLoader configuration")
        axis.tick_params(axis="x", labelrotation=15)

        figure.tight_layout()

        self.save_figure(
            figure,
            "09_stage_latency.png",
        )

        figure, axes = plt.subplots(
            4, 2,
            figsize=(18, 21),
        )

        figure.suptitle(
            f"TITAN - {self.model_name} "
            "End-to-End Performance",
            fontsize=20,
            fontweight="bold",
        )

        for axis, specification in zip(
            axes.flat,
            specifications,
        ):

            column, title, ylabel, _ = specification

            self.draw_metric(
                axis, column, title, ylabel
            )

        figure.tight_layout(
            rect=(0, 0, 1, 0.97)
        )

        self.save_figure(
            figure,
            "end_to_end_dashboard.png",
        )

    # -----------------------------------------
    # Summary generation
    # -----------------------------------------

    def generate_summary(self, stage_metrics):

        selection = self.select_configuration()

        summary_path = (
            self.output_dir
            / "end_to_end_summary.json"
        )

        summary = {
            "status": (
                "completed"
                if selection["status"] == "selected"
                else "partial"
            ),
            "model_name": self.model_name,
            "parameter_count": self.parameter_count,
            "dataset": {
                "name": "CIFAR-100",
                "training_split_size": 45000,
                "benchmark_subset_size":
                    len(self.dataset),
                "split_path": str(SPLIT_PATH),
                "held_out_test_used": False,
            },
            "configuration": {
                "batch_size": self.batch_size,
                "precision": "fp32",
                "optimizer": self.optimizer_name,
                "layout": self.layout,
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
            "successful_trials": len(self.trials),
            "planned_trials": (
                len(LOADER_CONFIGURATIONS)
                * self.repeats
            ),
            "pipeline_metrics": json.loads(
                self.metrics.to_json(
                    orient="records"
                )
            ),
            "stage_metrics": json.loads(
                stage_metrics.to_json(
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
                "Actual CIFAR-100 training images are used.",
                "The held-out test split is not trained on.",
                "DataLoader startup is measured separately.",
                "Pipeline timing avoids explicit "
                "per-iteration synchronization.",
                "Stage diagnostics use synchronization "
                "and are measured in a separate pass.",
                "Isolated stage medians are not exact "
                "end-to-end time contributions.",
                "Different worker counts may produce "
                "different random augmentations.",
                "Pinned memory permits asynchronous "
                "transfer submission but does not "
                "guarantee copy-compute overlap.",
                "No dedicated CUDA transfer stream is used.",
                "Thermal safety monitoring is periodic.",
                "Epoch estimates exclude validation "
                "and checkpointing.",
                "No existing model files, configurations "
                "or checkpoints are modified.",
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
        print("TITAN - END-TO-END TRAINING BENCHMARK")
        print("=" * 70)

        print(f"Model: {self.model_name}")
        print(f"Batch size: {self.batch_size}")
        print(f"Optimizer: {self.optimizer_name}")
        print(f"Layout: {self.layout}")

        self.prepare_dataset()

        with torch.cuda.device(self.device):

            self.check_safety(
                "initial_preflight"
            )

            self.run_experiments()

        self.metrics = self.aggregate_results()

        stage_metrics = self.aggregate_stages()

        self.export_csv(
            pd.DataFrame(self.trials),
            "end_to_end_trials.csv",
        )

        self.export_csv(
            pd.DataFrame(self.iteration_records),
            "pipeline_iterations.csv",
        )

        self.export_csv(
            pd.DataFrame(self.stage_records),
            "pipeline_stage_trials.csv",
        )

        self.export_csv(
            self.metrics,
            "end_to_end_metrics.csv",
        )

        self.export_csv(
            stage_metrics,
            "pipeline_stage_metrics.csv",
        )

        self.export_csv(
            pd.DataFrame(self.telemetry),
            "gpu_safety_telemetry.csv",
        )

        self.generate_plots(stage_metrics)

        summary = self.generate_summary(
            stage_metrics
        )

        print("\n" + "=" * 70)
        print("END-TO-END BENCHMARK SUMMARY")
        print("=" * 70)

        columns = [
            "configuration",
            "workers",
            "images_per_second",
            "median_host_batch_wait_ms",
            "peak_allocated_mib",
            "throughput_speedup",
        ]

        print(
            self.metrics[columns].to_string(
                index=False,
                float_format=lambda value:
                    f"{value:.3f}",
            )
        )

        print(
            "\nRecommended configuration: "
            f"{summary['selection'].get('recommended_configuration')}"
        )

        print(
            "Maximum sampled temperature: "
            f"{summary['maximum_sampled_temperature_c']:.1f} C"
        )

        print(f"Status: {summary['status']}")

        print(
            f"Generated files: "
            f"{len(self.generated_files)}"
        )

        print(
            f"Output directory:\n{self.output_dir}"
        )

        return summary


def main():

    parser = argparse.ArgumentParser(
        description=(
            "TITAN End-to-End Training Benchmark"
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
        default=20,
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

    benchmark = EndToEndBenchmark(
        model_name=args.model,
        batch_size=args.batch_size,
        optimizer_name=args.optimizer,
        layout=args.layout,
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

    multiprocessing.freeze_support()

    main()
