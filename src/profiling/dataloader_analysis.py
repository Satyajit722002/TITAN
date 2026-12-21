
from __future__ import annotations

import argparse
import gc
import json
import math
import multiprocessing
import random
import statistics
import sys
import time

from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import psutil
import torch

from torch.utils.data import DataLoader, Subset


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASETS_ROOT = PROJECT_ROOT / "src" / "datasets"

for directory in (PROJECT_ROOT, DATASETS_ROOT):

    if str(directory) not in sys.path:

        sys.path.insert(0, str(directory))


PROFILING_ROOT = PROJECT_ROOT / "outputs" / "profiling"

DATALOADER_ROOT = PROFILING_ROOT / "dataloader_analysis"

DATA_ROOT = PROJECT_ROOT / "data" / "raw" / "cifar100"

MIB = 1024 ** 2


@dataclass(frozen=True)
class LoaderConfiguration:

    name: str

    num_workers: int

    pin_memory: bool

    prefetch_factor: int | None

    persistent_workers: bool


CONFIGURATIONS = (

    LoaderConfiguration(
        "baseline", 0, False, None, False
    ),

    LoaderConfiguration(
        "pinned_baseline", 0, True, None, False
    ),

    LoaderConfiguration(
        "workers_2", 2, True, 2, True
    ),

    LoaderConfiguration(
        "workers_4", 4, True, 2, True
    ),

    LoaderConfiguration(
        "workers_6", 6, True, 2, True
    ),

    LoaderConfiguration(
        "workers_8", 8, True, 2, True
    ),

    LoaderConfiguration(
        "prefetch_1", 4, True, 1, True
    ),

    LoaderConfiguration(
        "prefetch_4", 4, True, 4, True
    ),

    LoaderConfiguration(
        "unpinned_workers_4", 4, False, 2, True
    ),
)


def seed_worker(worker_id):

    seed = torch.initial_seed() % (2 ** 32)

    random.seed(seed)

    import numpy as np

    np.random.seed(seed)


class DataLoaderAnalyzer:

    def __init__(
        self,
        batch_size=32,
        batches=50,
        warmup=5,
        repeats=2,
        device="cuda:0",
        dpi=150,
        max_workers=8,
    ):

        self.batch_size = batch_size

        self.batches = batches

        self.warmup = warmup

        self.repeats = repeats

        self.device = torch.device(device)

        self.dpi = dpi

        self.max_workers = max_workers

        self.validate_configuration()

        timestamp = datetime.now(
            timezone.utc
        ).strftime("%Y%m%dT%H%M%S_%fZ")

        self.output_dir = (
            DATALOADER_ROOT / timestamp
        )

        self.output_dir.mkdir(
            parents=True,
            exist_ok=False,
        )

        self.configurations = [

            config

            for config in CONFIGURATIONS

            if config.num_workers <= max_workers
        ]

        self.process = psutil.Process()

        self.dataset = None

        self.dataset_source = None

        self.trial_records = []

        self.batch_records = []

        self.failed_trials = []

        self.generated_files = []

        self.metrics = None

    # -----------------------------------------
    # Configuration
    # -----------------------------------------

    def validate_configuration(self):

        if not torch.cuda.is_available():

            raise RuntimeError(
                "CUDA is unavailable."
            )

        if self.device.type != "cuda":

            raise ValueError(
                "CUDA device required."
            )

        if not 1 <= self.batch_size <= 128:

            raise ValueError(
                "Batch size must be 1-128."
            )

        if not 10 <= self.batches <= 200:

            raise ValueError(
                "Measured batches must be 10-200."
            )

        if not 1 <= self.warmup <= 20:

            raise ValueError(
                "Warmup must be 1-20."
            )

        if not 2 <= self.repeats <= 5:

            raise ValueError(
                "Repeats must be 2-5."
            )

        if not 0 <= self.max_workers <= 8:

            raise ValueError(
                "Maximum workers must be 0-8."
            )

        if self.dpi < 1:

            raise ValueError(
                "DPI must be positive."
            )

    # -----------------------------------------
    # CIFAR-100 dataset preparation
    # -----------------------------------------

    def prepare_dataset(self):

        from torchvision.datasets import CIFAR100

        from torchvision import transforms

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

        dataset = CIFAR100(

            root=str(DATA_ROOT),

            train=True,

            transform=transform,

            download=False,
        )

        if len(dataset) != 50000:

            raise RuntimeError(
                "Unexpected CIFAR-100 dataset size."
            )

        required_samples = (

            self.warmup + self.batches

        ) * self.batch_size

        if required_samples > len(dataset):

            raise ValueError(
                "Experiment requires too many samples."
            )

        generator = torch.Generator()

        generator.manual_seed(42)

        indices = torch.randperm(

            len(dataset),

            generator=generator,

        )[:required_samples].tolist()

        self.dataset = Subset(

            dataset,

            indices,
        )

        self.dataset_source = (

            "torchvision CIFAR100 original training "
            "archive; deterministic diagnostic subset"
        )

        print(
            f"Original training images: {len(dataset):,}"
        )

        print(
            f"Diagnostic subset: {len(self.dataset):,}"
        )

        print(
            f"Dataset directory: {DATA_ROOT}"
        )

    # -----------------------------------------
    # Safety checks
    # -----------------------------------------

    def check_resources(self):

        free_bytes, total_bytes = (

            torch.cuda.mem_get_info(
                self.device
            )
        )

        if free_bytes / MIB < 512:

            raise RuntimeError(
                "Insufficient free GPU memory."
            )

        available_ram = (

            psutil.virtual_memory().available
            / MIB
        )

        if available_ram < 2048:

            raise RuntimeError(
                "Less than 2 GiB host RAM available."
            )

        return {

            "free_vram_mib": free_bytes / MIB,

            "available_ram_mib": available_ram,
        }

    def process_tree_memory(self):

        processes = [

            self.process,

            *self.process.children(
                recursive=True
            ),
        ]

        total_rss = 0

        for process in processes:

            try:

                total_rss += (
                    process.memory_info().rss
                )

            except (

                psutil.NoSuchProcess,

                psutil.AccessDenied,
            ):

                continue

        return total_rss / MIB

    # -----------------------------------------
    # DataLoader construction
    # -----------------------------------------

    def build_loader(self, config):

        generator = torch.Generator()

        generator.manual_seed(42)

        kwargs = {

            "dataset": self.dataset,

            "batch_size": self.batch_size,

            "shuffle": False,

            "drop_last": True,

            "num_workers": config.num_workers,

            "pin_memory": config.pin_memory,

            "persistent_workers":
                config.persistent_workers,

            "worker_init_fn": seed_worker,

            "generator": generator,
        }

        if config.num_workers > 0:

            kwargs["prefetch_factor"] = (
                config.prefetch_factor
            )

            kwargs["timeout"] = 60

        return DataLoader(**kwargs)

    # -----------------------------------------
    # Batch extraction
    # -----------------------------------------

    @staticmethod
    def extract_batch(batch):

        if isinstance(batch, dict):

            return (
                batch["image"],
                batch["label"],
            )

        if isinstance(batch, (tuple, list)):

            return batch[0], batch[1]

        raise TypeError(
            "Unsupported dataset batch format."
        )

    # -----------------------------------------
    # Host-to-device measurement
    # -----------------------------------------

    def measure_transfer(self, images, labels):

        pinned = (

            images.is_pinned()

            and labels.is_pinned()
        )

        torch.cuda.synchronize(
            self.device
        )

        start = time.perf_counter()

        gpu_images = images.to(

            self.device,

            non_blocking=pinned,
        )

        gpu_labels = labels.to(

            self.device,

            non_blocking=pinned,
        )

        submission_ms = (

            time.perf_counter() - start

        ) * 1000

        torch.cuda.synchronize(
            self.device
        )

        completed_ms = (

            time.perf_counter() - start

        ) * 1000

        transferred_bytes = (

            images.numel()
            * images.element_size()

            + labels.numel()
            * labels.element_size()
        )

        del gpu_images
        del gpu_labels

        return {

            "pinned": pinned,

            "submission_ms": submission_ms,

            "completed_ms": completed_ms,

            "transferred_bytes":
                transferred_bytes,
        }

    # -----------------------------------------
    # Controlled DataLoader trial
    # -----------------------------------------

    def run_trial(
        self,
        config,
        repeat,
        execution_order,
    ):

        loader = None
        iterator = None

        records = []

        self.check_resources()

        baseline_rss = (
            self.process_tree_memory()
        )

        try:

            random.seed(42)

            torch.manual_seed(42)

            loader = self.build_loader(
                config
            )

            startup_start = time.perf_counter()

            iterator = iter(loader)

            first_batch = next(iterator)

            startup_ms = (

                time.perf_counter()
                - startup_start

            ) * 1000

            images, labels = (
                self.extract_batch(first_batch)
            )

            self.measure_transfer(
                images,
                labels,
            )

            del first_batch
            del images
            del labels

            # The first batch is included in warmup.

            for _ in range(self.warmup - 1):

                batch = next(iterator)

                images, labels = (
                    self.extract_batch(batch)
                )

                self.measure_transfer(
                    images,
                    labels,
                )

                del batch
                del images
                del labels

            self.check_resources()

            warm_rss = (
                self.process_tree_memory()
            )

            # Pure DataLoader throughput.
            # No model or GPU transfers in this loop.

            loading_start = time.perf_counter()

            for batch_index in range(
                1,
                self.batches + 1,
            ):

                wait_start = time.perf_counter()

                batch = next(iterator)

                wait_ms = (

                    time.perf_counter()
                    - wait_start

                ) * 1000

                images, labels = (
                    self.extract_batch(batch)
                )

                records.append({

                    "configuration": config.name,

                    "repeat": repeat,

                    "batch": batch_index,

                    "batch_wait_ms": wait_ms,

                    "samples": int(
                        images.shape[0]
                    ),

                    "images_pinned":
                        images.is_pinned(),

                    "labels_pinned":
                        labels.is_pinned(),
                })

                # Keep only the most recent batch
                # for the separate transfer test.

                del batch

            loading_seconds = (

                time.perf_counter()
                - loading_start
            )

            final_rss = (
                self.process_tree_memory()
            )

            samples = sum(

                row["samples"]

                for row in records
            )

            # Transfer benchmark using the last
            # batch, separate from loader timing.

            transfer_records = []

            for _ in range(3):

                self.measure_transfer(
                    images,
                    labels,
                )

            for _ in range(10):

                transfer_records.append(

                    self.measure_transfer(
                        images,
                        labels,
                    )
                )

            transfer_ms = statistics.median(

                row["completed_ms"]

                for row in transfer_records
            )

            submission_ms = statistics.median(

                row["submission_ms"]

                for row in transfer_records
            )

            transfer_bytes = (

                transfer_records[0]
                ["transferred_bytes"]
            )

            wait_values = [

                row["batch_wait_ms"]

                for row in records
            ]

            trial = {

                **asdict(config),

                "repeat": repeat,

                "execution_order":
                    execution_order,

                "batch_size":
                    self.batch_size,

                "measured_batches":
                    self.batches,

                "measured_samples":
                    samples,

                "startup_ms":
                    startup_ms,

                "loading_seconds":
                    loading_seconds,

                "loading_images_per_second":

                    samples / loading_seconds,

                "median_batch_wait_ms":

                    statistics.median(
                        wait_values
                    ),

                "p95_batch_wait_ms":

                    float(

                        pd.Series(
                            wait_values
                        ).quantile(0.95)
                    ),

                "maximum_batch_wait_ms":

                    max(wait_values),

                "median_transfer_ms":
                    transfer_ms,

                "median_transfer_submission_ms":
                    submission_ms,

                "effective_transfer_mib_per_second":

                    (
                        transfer_bytes / MIB
                    ) / (transfer_ms / 1000),

                "actual_pinned_memory":

                    transfer_records[0]["pinned"],

                "baseline_process_tree_rss_mib":
                    baseline_rss,

                "warm_process_tree_rss_mib":
                    warm_rss,

                "final_process_tree_rss_mib":
                    final_rss,

                "maximum_sampled_rss_increase_mib":

                    max(

                        0.0,

                        warm_rss - baseline_rss,

                        final_rss - baseline_rss,
                    ),
            }

            self.batch_records.extend(
                records
            )

            del images
            del labels

            return trial

        finally:

            # Release the loader and its persistent
            # worker iterator between configurations.

            iterator = None
            loader = None

            gc.collect()

            torch.cuda.synchronize(
                self.device
            )

            torch.cuda.empty_cache()

    # -----------------------------------------
    # Experiment execution
    # -----------------------------------------

    def run_experiments(self):

        execution_order = 0

        rng = random.Random(42)

        for repeat in range(
            1,
            self.repeats + 1,
        ):

            configurations = list(
                self.configurations
            )

            rng.shuffle(configurations)

            for config in configurations:

                execution_order += 1

                print(

                    f"\n[TRIAL] {execution_order} "

                    f"| {config.name} "

                    f"| Repeat {repeat}"
                )

                try:

                    result = self.run_trial(

                        config,

                        repeat,

                        execution_order,
                    )

                except Exception as error:

                    failure = {

                        "configuration":
                            config.name,

                        "repeat": repeat,

                        "error_type":
                            type(error).__name__,

                        "error": str(error),
                    }

                    self.failed_trials.append(
                        failure
                    )

                    print(
                        f"[FAILED] {error}"
                    )

                    # Abort on explicit resource
                    # exhaustion or CUDA OOM.

                    if (

                        isinstance(
                            error,
                            torch.OutOfMemoryError
                        )

                        or "Insufficient free GPU"
                        in str(error)

                        or "host RAM available"
                        in str(error)
                    ):

                        raise

                    continue

                self.trial_records.append(
                    result
                )

                print(

                    f"Loading throughput: "

                    f"{result['loading_images_per_second']:.2f}"

                    " images/sec"
                )

                print(

                    f"Median batch wait: "

                    f"{result['median_batch_wait_ms']:.3f}"

                    " ms"
                )

                print(

                    f"Median H2D transfer: "

                    f"{result['median_transfer_ms']:.3f}"

                    " ms"
                )

        if not self.trial_records:

            raise RuntimeError(
                "All DataLoader trials failed."
            )

    # -----------------------------------------
    # Aggregate statistics
    # -----------------------------------------

    def aggregate_results(self):

        frame = pd.DataFrame(
            self.trial_records
        )

        metrics = frame.groupby(

            "name",

            as_index=False,

        ).agg(

            num_workers=(
                "num_workers",
                "first",
            ),

            pin_memory=(
                "pin_memory",
                "first",
            ),

            prefetch_factor=(
                "prefetch_factor",
                "first",
            ),

            successful_repeats=(
                "repeat",
                "count",
            ),

            median_startup_ms=(
                "startup_ms",
                "median",
            ),

            median_loading_images_per_second=(
                "loading_images_per_second",
                "median",
            ),

            std_loading_images_per_second=(
                "loading_images_per_second",
                "std",
            ),

            median_batch_wait_ms=(
                "median_batch_wait_ms",
                "median",
            ),

            median_trial_p95_wait_ms=(
                "p95_batch_wait_ms",
                "median",
            ),

            median_transfer_ms=(
                "median_transfer_ms",
                "median",
            ),

            median_transfer_mib_per_second=(
                "effective_transfer_mib_per_second",
                "median",
            ),

            maximum_sampled_rss_increase_mib=(
                "maximum_sampled_rss_increase_mib",
                "max",
            ),

            actual_pinned_memory=(
                "actual_pinned_memory",
                "all",
            ),
        )

        metrics["throughput_cv_pct"] = (

            metrics[
                "std_loading_images_per_second"
            ]

            / metrics[
                "median_loading_images_per_second"
            ]

            * 100
        )

        baseline = metrics.loc[

            metrics["name"] == "baseline",

            "median_loading_images_per_second",
        ]

        if not baseline.empty:

            metrics["speedup_vs_baseline"] = (

                metrics[
                    "median_loading_images_per_second"
                ]

                / float(baseline.iloc[0])
            )

        else:

            metrics["speedup_vs_baseline"] = (
                float("nan")
            )

        metrics["eligible_for_selection"] = (

            metrics["successful_repeats"]
            == self.repeats
        )

        return metrics.sort_values(

            "median_loading_images_per_second",

            ascending=False,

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

        self.generated_files.append(
            str(path)
        )

    def save_figure(self, figure, filename):

        path = self.output_dir / filename

        figure.savefig(

            path,

            dpi=self.dpi,

            bbox_inches="tight",

            facecolor="white",
        )

        plt.close(figure)

        self.generated_files.append(
            str(path)
        )

    # -----------------------------------------
    # Visualization
    # -----------------------------------------

    def draw_metric(
        self,
        axis,
        column,
        title,
        xlabel,
    ):

        frame = self.metrics

        axis.barh(

            frame["name"],

            frame[column],
        )

        axis.set_title(title)

        axis.set_xlabel(xlabel)

        axis.invert_yaxis()

        axis.grid(
            axis="x",
            alpha=0.25,
        )

    def generate_plots(self):

        specifications = [

            (

                "median_loading_images_per_second",

                "DataLoader Throughput",

                "Images per second",

                "01_loading_throughput.png",
            ),

            (

                "median_startup_ms",

                "Worker Startup Latency",

                "Milliseconds",

                "02_startup_latency.png",
            ),

            (

                "median_batch_wait_ms",

                "Median Batch Waiting Time",

                "Milliseconds",

                "03_batch_wait_time.png",
            ),

            (

                "median_trial_p95_wait_ms",

                "Batch Waiting Tail Latency",

                "Median trial p95 (ms)",

                "04_tail_latency.png",
            ),

            (

                "median_transfer_ms",

                "Host-to-Device Transfer",

                "Milliseconds",

                "05_h2d_transfer.png",
            ),

            (

                "maximum_sampled_rss_increase_mib",

                "Process Tree RSS Increase",

                "Memory (MiB)",

                "06_host_memory.png",
            ),
        ]

        for (
            column,
            title,
            xlabel,
            filename,
        ) in specifications:

            figure, axis = plt.subplots(
                figsize=(12, 7)
            )

            self.draw_metric(

                axis,

                column,

                title,

                xlabel,
            )

            figure.tight_layout()

            self.save_figure(
                figure,
                filename,
            )

        figure, axes = plt.subplots(

            3,

            2,

            figsize=(22, 17),
        )

        figure.suptitle(

            "TITAN - DataLoader Performance Analysis",

            fontsize=20,

            fontweight="bold",
        )

        for axis, specification in zip(

            axes.flat,

            specifications,
        ):

            column, title, xlabel, _ = (
                specification
            )

            self.draw_metric(

                axis,

                column,

                title,

                xlabel,
            )

        figure.tight_layout(
            rect=(0, 0, 1, 0.96)
        )

        self.save_figure(

            figure,

            "dataloader_dashboard.png",
        )

    # -----------------------------------------
    # Summary generation
    # -----------------------------------------

    def generate_summary(self):

        eligible = self.metrics[

            self.metrics[
                "eligible_for_selection"
            ]
        ]

        fastest = None

        practical_candidate = None

        if not eligible.empty:

            fastest = json.loads(

                eligible.iloc[[0]].to_json(
                    orient="records"
                )

            )[0]

            threshold = (

                fastest[
                    "median_loading_images_per_second"
                ]

                * 0.95
            )

            candidates = eligible[

                eligible[
                    "median_loading_images_per_second"
                ] >= threshold
            ]

            candidates = candidates.sort_values([

                "num_workers",

                "maximum_sampled_rss_increase_mib",

                "median_transfer_ms",
            ])

            practical_candidate = json.loads(

                candidates.iloc[[0]].to_json(
                    orient="records"
                )

            )[0]

        summary_path = (

            self.output_dir

            / "dataloader_analysis_summary.json"
        )

        planned_trials = (

            len(self.configurations)

            * self.repeats
        )

        summary = {

            "status":

                "completed"

                if len(self.trial_records)
                == planned_trials

                else "partial",

            "dataset": "CIFAR-100",

            "dataset_source":
                self.dataset_source,

            "diagnostic_subset_size":
                len(self.dataset),

            "configuration": {

                "batch_size": self.batch_size,

                "warmup_batches": self.warmup,

                "measured_batches": self.batches,

                "repeats": self.repeats,

                "max_workers": self.max_workers,

                "seed": 42,
            },

            "system": {

                "physical_cpu_cores":

                    psutil.cpu_count(
                        logical=False
                    ),

                "logical_cpu_cores":

                    psutil.cpu_count(
                        logical=True
                    ),

                "total_ram_mib":

                    psutil.virtual_memory().total
                    / MIB,

                "gpu_name":

                    torch.cuda.get_device_name(
                        self.device
                    ),
            },

            "planned_trials": planned_trials,

            "successful_trials":
                len(self.trial_records),

            "failed_trials":
                self.failed_trials,

            "fastest_loader": fastest,

            "practical_loader_candidate":
                practical_candidate,

            "configuration_metrics":

                json.loads(

                    self.metrics.to_json(
                        orient="records"
                    )
                ),

            "generated_files":

                self.generated_files

                + [str(summary_path)],

            "notes": [

                "Loading throughput excludes "
                "model computation and GPU transfers.",

                "The diagnostic subset is sampled "
                "from the original training archive, "
                "not the TITAN stratified training split.",

                "The official test archive is not used.",

                "The torchvision dataset loads "
                "CIFAR-100 into host memory.",

                "Results therefore do not represent "
                "continuous disk-read throughput.",

                "Startup latency includes iterator "
                "construction and first batch retrieval.",

                "Host-to-device transfers are measured "
                "separately with synchronization.",

                "Transfer results include allocation "
                "and Python dispatch overhead.",

                "Process tree RSS can double-count "
                "shared memory across processes.",

                "Memory measurements are sampled "
                "and are not continuous peak measurements.",

                "The practical candidate is within "
                "95 percent of the fastest eligible "
                "loader, favoring fewer workers.",

                "The selected candidate is provisional "
                "until validated with real model training.",

                "No model checkpoints or training "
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
            "TITAN - DATALOADER BOTTLENECK ANALYSIS"
        )

        print("=" * 70)

        print(
            f"Batch size: {self.batch_size}"
        )

        print(
            f"Configurations: "
            f"{len(self.configurations)}"
        )

        print(
            f"Repeats: {self.repeats}"
        )

        with torch.cuda.device(self.device):

            self.check_resources()

            self.prepare_dataset()

            self.run_experiments()

        self.metrics = (
            self.aggregate_results()
        )

        self.export_csv(

            pd.DataFrame(
                self.trial_records
            ),

            "dataloader_trials.csv",
        )

        self.export_csv(

            pd.DataFrame(
                self.batch_records
            ),

            "batch_wait_metrics.csv",
        )

        self.export_csv(

            self.metrics,

            "dataloader_configuration_metrics.csv",
        )

        self.generate_plots()

        summary = self.generate_summary()

        print("\n" + "=" * 70)

        print("DATALOADER ANALYSIS SUMMARY")

        print("=" * 70)

        columns = [

            "name",

            "num_workers",

            "median_loading_images_per_second",

            "median_batch_wait_ms",

            "median_transfer_ms",
        ]

        print(

            self.metrics[columns].to_string(

                index=False,

                float_format=lambda value:
                    f"{value:.3f}",
            )
        )

        fastest = summary[
            "fastest_loader"
        ]

        candidate = summary[
            "practical_loader_candidate"
        ]

        if fastest:

            print(

                "\nFastest configuration: "

                f"{fastest['name']}"
            )

            print(

                "Fastest loading throughput: "

                f"{fastest['median_loading_images_per_second']:.2f}"

                " images/sec"
            )

        if candidate:

            print(

                "Practical candidate: "

                f"{candidate['name']}"
            )

            print(

                "Recommended candidate workers: "

                f"{candidate['num_workers']}"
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
            "TITAN DataLoader Bottleneck Analysis"
        )
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
    )

    parser.add_argument(
        "--batches",
        type=int,
        default=50,
    )

    parser.add_argument(
        "--warmup",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--repeats",
        type=int,
        default=2,
    )

    parser.add_argument(
        "--device",
        default="cuda:0",
    )

    parser.add_argument(
        "--max-workers",
        type=int,
        default=8,
    )

    parser.add_argument(
        "--dpi",
        type=int,
        default=150,
    )

    args = parser.parse_args()

    analyzer = DataLoaderAnalyzer(

        batch_size=args.batch_size,

        batches=args.batches,

        warmup=args.warmup,

        repeats=args.repeats,

        device=args.device,

        max_workers=args.max_workers,

        dpi=args.dpi,
    )

    summary = analyzer.run()

    if summary["status"] != "completed":

        sys.exit(1)


if __name__ == "__main__":

    multiprocessing.freeze_support()

    main()
