
from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import time

from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import torch

if __package__:
    from .operator_analysis import discover_latest_trace
else:
    from operator_analysis import discover_latest_trace


PROJECT_ROOT = Path(__file__).resolve().parents[2]

PROFILING_ROOT = PROJECT_ROOT / "outputs" / "profiling"

SYNC_ROOT = PROFILING_ROOT / "synchronization_analysis"


class SynchronizationAnalyzer:

    MODES = (
        "asynchronous",
        "explicit_synchronize",
        "scalar_item",
        "tensor_cpu",
    )

    def __init__(
        self,
        trace_path,
        device="cuda:0",
        matrix_size=512,
        iterations=30,
        repeats=5,
        warmup=5,
        output_root=SYNC_ROOT,
        dpi=150,
    ):

        self.trace_path = Path(trace_path).resolve()
        self.device = torch.device(device)

        self.matrix_size = matrix_size
        self.iterations = iterations
        self.repeats = repeats
        self.warmup = warmup
        self.dpi = dpi

        self.validate_configuration()

        timestamp = datetime.now(
            timezone.utc
        ).strftime("%Y%m%dT%H%M%S_%fZ")

        self.output_dir = (
            Path(output_root) / timestamp
        )

        self.output_dir.mkdir(
            parents=True,
            exist_ok=False,
        )

        self.generated_files = []
        self.warnings = []

        self.events = self.load_trace()

        self.sync_events = None
        self.sync_metrics = None
        self.benchmark_results = None
        self.benchmark_metrics = None

    # -----------------------------------------
    # Configuration validation
    # -----------------------------------------

    def validate_configuration(self):

        if not self.trace_path.is_file():
            raise FileNotFoundError(self.trace_path)

        if self.device.type != "cuda":
            raise ValueError(
                "This experiment requires CUDA."
            )

        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is unavailable."
            )

        if (
            self.device.index is not None
            and self.device.index
            >= torch.cuda.device_count()
        ):
            raise ValueError(
                "Invalid CUDA device index."
            )

        if not 1 <= self.matrix_size <= 1024:
            raise ValueError(
                "Matrix size must be between 1 and 1024."
            )

        if not 1 <= self.iterations <= 200:
            raise ValueError(
                "Iterations must be between 1 and 200."
            )

        if not 2 <= self.repeats <= 10:
            raise ValueError(
                "Repeats must be between 2 and 10."
            )

        if not 1 <= self.warmup <= 20:
            raise ValueError(
                "Warmup must be between 1 and 20."
            )

        if self.dpi < 1:
            raise ValueError(
                "DPI must be positive."
            )

    # -----------------------------------------
    # Existing trace analysis
    # -----------------------------------------

    def load_trace(self):

        payload = json.loads(
            self.trace_path.read_text(
                encoding="utf-8-sig"
            )
        )

        if not isinstance(payload, dict):
            raise ValueError(
                "Invalid trace JSON."
            )

        events = payload.get("traceEvents")

        if not isinstance(events, list):
            raise ValueError(
                "Missing traceEvents."
            )

        return events

    @staticmethod
    def classify_event(name, category):

        name = name.lower()

        if category in (
            "cuda_runtime",
            "cuda_driver",
        ):

            if (
                "devicesynchronize" in name
                or "ctxsynchronize" in name
            ):
                return "device_synchronization"

            if "streamsynchronize" in name:
                return "stream_synchronization"

            if "eventsynchronize" in name:
                return "event_synchronization"

            if "streamwaitevent" in name:
                return "stream_dependency"

            if "memcpyasync" in name:
                return "asynchronous_copy_api"

            if "memcpy" in name:
                return "synchronous_copy_api"

        if category == "cpu_op":

            if name in (
                "aten::item",
                "aten::_local_scalar_dense",
            ):
                return "scalar_extraction"

            if name in (
                "aten::to",
                "aten::_to_copy",
                "aten::copy_",
            ):
                return "tensor_copy_candidate"

        return None

    def extract_synchronization_events(self):

        rows = []

        for event in self.events:

            if not isinstance(event, dict):
                continue

            if event.get("ph") != "X":
                continue

            name = str(
                event.get("name", "unknown")
            )

            category = str(
                event.get("cat", "")
            ).lower()

            event_type = self.classify_event(
                name,
                category,
            )

            if event_type is None:
                continue

            try:

                start = float(event["ts"])
                duration = float(event["dur"])

            except (
                KeyError,
                TypeError,
                ValueError,
            ):
                continue

            if (
                not math.isfinite(start)
                or not math.isfinite(duration)
                or duration < 0
            ):
                continue

            rows.append({

                "event": name,

                "category": category,

                "event_type": event_type,

                "pid": event.get("pid"),

                "tid": event.get("tid"),

                "start_us": start,

                "duration_us": duration,
            })

        columns = [

            "event",
            "category",
            "event_type",
            "pid",
            "tid",
            "start_us",
            "duration_us",
        ]

        frame = pd.DataFrame(
            rows,
            columns=columns,
        )

        if not frame.empty:

            frame["relative_start_us"] = (
                frame["start_us"]
                - frame["start_us"].min()
            )

            frame = frame.sort_values(
                "start_us"
            ).reset_index(drop=True)

        return frame

    def aggregate_synchronization_events(self):

        columns = [

            "event_type",
            "calls",
            "total_duration_us",
            "mean_duration_us",
            "maximum_duration_us",
        ]

        if self.sync_events.empty:

            return pd.DataFrame(
                columns=columns
            )

        result = self.sync_events.groupby(

            "event_type",

            as_index=False,

        ).agg(

            calls=(
                "duration_us",
                "count",
            ),

            total_duration_us=(
                "duration_us",
                "sum",
            ),

            mean_duration_us=(
                "duration_us",
                "mean",
            ),

            maximum_duration_us=(
                "duration_us",
                "max",
            ),
        )

        return result.sort_values(

            "total_duration_us",

            ascending=False,

        ).reset_index(drop=True)

    # -----------------------------------------
    # GPU safety preflight
    # -----------------------------------------

    def check_gpu_memory(self):

        free_memory, total_memory = (
            torch.cuda.mem_get_info(
                self.device
            )
        )

        free_mib = free_memory / 1024**2

        if free_mib < 512:

            raise RuntimeError(
                f"Insufficient free VRAM: "
                f"{free_mib:.2f} MiB"
            )

        return {

            "free_vram_mib": free_mib,

            "total_vram_mib":
                total_memory / 1024**2,
        }

    # -----------------------------------------
    # Controlled CUDA workload
    # -----------------------------------------

    def prepare_workload(self):

        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)

        matrix_a = torch.randn(

            self.matrix_size,
            self.matrix_size,

            device=self.device,

            dtype=torch.float32,
        )

        matrix_b = torch.randn_like(
            matrix_a
        )

        matrix_output = torch.empty_like(
            matrix_a
        )

        scalar_output = torch.empty(

            (),

            device=self.device,

            dtype=torch.float32,
        )

        return (
            matrix_a,
            matrix_b,
            matrix_output,
            scalar_output,
        )

    @staticmethod
    def execute_operations(workload):

        (
            matrix_a,
            matrix_b,
            matrix_output,
            scalar_output,
        ) = workload

        torch.mm(

            matrix_a,

            matrix_b,

            out=matrix_output,
        )

        torch.relu_(matrix_output)

        torch.mean(

            matrix_output,

            out=scalar_output,
        )

        return matrix_output, scalar_output

    def apply_mode(
        self,
        mode,
        matrix_output,
        scalar_output,
    ):

        if mode == "asynchronous":

            return

        if mode == "explicit_synchronize":

            torch.cuda.synchronize(
                self.device
            )

        elif mode == "scalar_item":

            scalar_output.item()

        elif mode == "tensor_cpu":

            matrix_output.cpu()

        else:

            raise ValueError(
                f"Unknown mode: {mode}"
            )

    def warmup_mode(self, mode, workload):

        for _ in range(self.warmup):

            matrix_output, scalar_output = (
                self.execute_operations(workload)
            )

            self.apply_mode(

                mode,

                matrix_output,

                scalar_output,
            )

        torch.cuda.synchronize(
            self.device
        )

    # -----------------------------------------
    # Timing individual experiments
    # -----------------------------------------

    def benchmark_mode(
        self,
        mode,
        workload,
        repeat_index,
        execution_order,
    ):

        self.check_gpu_memory()

        self.warmup_mode(
            mode,
            workload,
        )

        start_event = torch.cuda.Event(
            enable_timing=True
        )

        end_event = torch.cuda.Event(
            enable_timing=True
        )

        # Initialize event resources outside
        # the measured workload.

        start_event.record()
        end_event.record()

        torch.cuda.synchronize(
            self.device
        )

        start_event.record()

        wall_start = time.perf_counter()

        for _ in range(self.iterations):

            matrix_output, scalar_output = (
                self.execute_operations(workload)
            )

            self.apply_mode(

                mode,

                matrix_output,

                scalar_output,
            )

        submission_end = time.perf_counter()

        end_event.record()

        torch.cuda.synchronize(
            self.device
        )

        wall_end = time.perf_counter()

        cuda_elapsed_ms = (
            start_event.elapsed_time(
                end_event
            )
        )

        submission_ms = (
            submission_end - wall_start
        ) * 1000

        wall_elapsed_ms = (
            wall_end - wall_start
        ) * 1000

        final_wait_ms = (
            wall_end - submission_end
        ) * 1000

        if not torch.isfinite(
            scalar_output
        ).item():

            raise RuntimeError(
                "Non-finite workload output."
            )

        return {

            "mode": mode,

            "repeat": repeat_index,

            "execution_order": execution_order,

            "matrix_size": self.matrix_size,

            "iterations": self.iterations,

            "wall_elapsed_ms":
                wall_elapsed_ms,

            "submission_elapsed_ms":
                submission_ms,

            "final_wait_and_event_ms":
                final_wait_ms,

            "cuda_event_span_ms":
                cuda_elapsed_ms,

            "wall_ms_per_iteration":
                wall_elapsed_ms / self.iterations,

            "iterations_per_second":

                self.iterations
                / (wall_elapsed_ms / 1000),

            "explicit_sync_calls_inside_loop":

                self.iterations
                if mode == "explicit_synchronize"
                else 0,

            "scalar_extractions_inside_loop":

                self.iterations
                if mode == "scalar_item"
                else 0,

            "cpu_tensor_copies_inside_loop":

                self.iterations
                if mode == "tensor_cpu"
                else 0,

            "logical_host_transfer_bytes":

                (
                    self.iterations * 4
                    if mode == "scalar_item"
                    else (
                        self.iterations
                        * self.matrix_size**2
                        * 4
                        if mode == "tensor_cpu"
                        else 0
                    )
                ),
        }

    def run_benchmarks(self):

        self.check_gpu_memory()

        rows = []

        generator = random.Random(42)

        with torch.cuda.device(
            self.device
        ), torch.no_grad():

            workload = self.prepare_workload()

            for repeat in range(
                1,
                self.repeats + 1,
            ):

                modes = list(self.MODES)

                generator.shuffle(modes)

                for order, mode in enumerate(
                    modes,
                    start=1,
                ):

                    result = self.benchmark_mode(

                        mode=mode,

                        workload=workload,

                        repeat_index=repeat,

                        execution_order=order,
                    )

                    rows.append(result)

                    print(

                        f"[BENCHMARK] "

                        f"Repeat {repeat}/{self.repeats} "

                        f"| {mode:<22} "

                        f"| "

                        f"{result['wall_elapsed_ms']:.3f} ms"
                    )

        return pd.DataFrame(rows)

    # -----------------------------------------
    # Benchmark aggregation
    # -----------------------------------------

    def aggregate_benchmarks(self):

        rows = []

        baseline = self.benchmark_results.loc[

            self.benchmark_results["mode"]
            == "asynchronous",

            "wall_elapsed_ms",
        ].median()

        for mode in self.MODES:

            frame = self.benchmark_results[

                self.benchmark_results["mode"]
                == mode
            ]

            median_wall = float(

                frame["wall_elapsed_ms"].median()
            )

            mean_wall = float(

                frame["wall_elapsed_ms"].mean()
            )

            standard_deviation = float(

                frame["wall_elapsed_ms"].std(
                    ddof=1
                )
            )

            rows.append({

                "mode": mode,

                "repeats": len(frame),

                "median_wall_ms":
                    median_wall,

                "mean_wall_ms":
                    mean_wall,

                "std_wall_ms":
                    standard_deviation,

                "minimum_wall_ms":
                    float(
                        frame["wall_elapsed_ms"].min()
                    ),

                "maximum_wall_ms":
                    float(
                        frame["wall_elapsed_ms"].max()
                    ),

                "median_submission_ms":
                    float(
                        frame[
                            "submission_elapsed_ms"
                        ].median()
                    ),

                "median_final_wait_ms":
                    float(
                        frame[
                            "final_wait_and_event_ms"
                        ].median()
                    ),

                "median_cuda_event_span_ms":
                    float(
                        frame[
                            "cuda_event_span_ms"
                        ].median()
                    ),

                "median_iterations_per_second":
                    float(
                        frame[
                            "iterations_per_second"
                        ].median()
                    ),

                "relative_wall_time":
                    median_wall / baseline,

                "wall_time_change_pct":

                    (
                        median_wall / baseline - 1
                    ) * 100,

                "coefficient_of_variation_pct":

                    standard_deviation
                    / mean_wall * 100,
            })

        return pd.DataFrame(rows)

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

    def draw_wall_time(self, axis):

        frame = self.benchmark_metrics

        axis.barh(

            frame["mode"],

            frame["median_wall_ms"],

            color="#2563EB",
        )

        axis.set_title(
            "Median End-to-End Execution Time",
            fontweight="bold",
        )

        axis.set_xlabel("Time (ms)")

        axis.grid(
            axis="x",
            alpha=0.25,
        )

        axis.invert_yaxis()

    def draw_relative_performance(self, axis):

        frame = self.benchmark_metrics

        axis.barh(

            frame["mode"],

            frame["relative_wall_time"],

            color="#EA580C",
        )

        axis.axvline(

            1.0,

            color="black",

            linestyle="--",

            label="Asynchronous baseline",
        )

        axis.set_title(
            "Relative Execution Time",
            fontweight="bold",
        )

        axis.set_xlabel(
            "Wall time / asynchronous wall time"
        )

        axis.legend()

        axis.invert_yaxis()

        axis.grid(
            axis="x",
            alpha=0.25,
        )

    def draw_submission_time(self, axis):

        frame = self.benchmark_metrics

        axis.barh(

            frame["mode"],

            frame["median_submission_ms"],

            color="#9333EA",
        )

        axis.set_title(
            "Host Loop Completion Time",
            fontweight="bold",
        )

        axis.set_xlabel("Time (ms)")

        axis.invert_yaxis()

        axis.grid(
            axis="x",
            alpha=0.25,
        )

    def draw_throughput(self, axis):

        frame = self.benchmark_metrics

        axis.barh(

            frame["mode"],

            frame["median_iterations_per_second"],

            color="#16A34A",
        )

        axis.set_title(
            "Workload Throughput",
            fontweight="bold",
        )

        axis.set_xlabel(
            "Iterations per second"
        )

        axis.invert_yaxis()

        axis.grid(
            axis="x",
            alpha=0.25,
        )

    def draw_trace_events(self, axis):

        if self.sync_metrics.empty:

            axis.text(

                0.5,

                0.5,

                "No matching synchronization events",

                transform=axis.transAxes,

                ha="center",

                va="center",
            )

            axis.set_axis_off()

            return

        axis.barh(

            self.sync_metrics["event_type"],

            self.sync_metrics[
                "total_duration_us"
            ],

            color="#0891B2",
        )

        axis.set_title(

            "Trace Event Durations "
            "(Inclusive, May Overlap)",

            fontweight="bold",
        )

        axis.set_xlabel("Summed duration (µs)")

        axis.invert_yaxis()

        axis.grid(
            axis="x",
            alpha=0.25,
        )

    def draw_variability(self, axis):

        values = [

            self.benchmark_results.loc[

                self.benchmark_results["mode"]
                == mode,

                "wall_elapsed_ms",
            ].tolist()

            for mode in self.MODES
        ]

        axis.boxplot(values)

        axis.set_xticks(
            range(1, len(self.MODES) + 1)
        )

        axis.set_xticklabels(

            self.MODES,

            rotation=20,

            ha="right",
        )

        axis.set_title(

            "Execution Time Variability",

            fontweight="bold",
        )

        axis.set_ylabel("Wall time (ms)")

        axis.grid(
            axis="y",
            alpha=0.25,
        )

    def generate_plots(self):

        specifications = [

            (
                self.draw_wall_time,
                "01_wall_execution_time.png",
            ),

            (
                self.draw_relative_performance,
                "02_relative_execution_time.png",
            ),

            (
                self.draw_submission_time,
                "03_host_submission_time.png",
            ),

            (
                self.draw_throughput,
                "04_workload_throughput.png",
            ),

            (
                self.draw_trace_events,
                "05_synchronization_events.png",
            ),

            (
                self.draw_variability,
                "06_execution_variability.png",
            ),
        ]

        for draw_function, filename in specifications:

            figure, axis = plt.subplots(
                figsize=(12, 6)
            )

            draw_function(axis)

            figure.tight_layout()

            self.save_figure(
                figure,
                filename,
            )

        figure, axes = plt.subplots(

            3,

            2,

            figsize=(22, 16),
        )

        figure.suptitle(

            "TITAN - CPU-GPU Synchronization Analysis",

            fontsize=20,

            fontweight="bold",
        )

        for axis, specification in zip(

            axes.flat,

            specifications,
        ):

            draw_function, _ = specification

            draw_function(axis)

        figure.tight_layout(
            rect=(0, 0, 1, 0.96)
        )

        self.save_figure(

            figure,

            "synchronization_dashboard.png",
        )

    # -----------------------------------------
    # Summary and diagnostics
    # -----------------------------------------

    @staticmethod
    def records(frame):

        return json.loads(
            frame.to_json(
                orient="records"
            )
        )

    def generate_summary(self):

        if self.sync_events.empty:

            self.warnings.append(

                "No recognized synchronization "
                "events found in the source trace."
            )

        for _, row in (
            self.benchmark_metrics.iterrows()
        ):

            if (
                row["coefficient_of_variation_pct"]
                > 10
            ):

                self.warnings.append(

                    f"High timing variability in "
                    f"{row['mode']}. Consider "
                    "repeating the experiment."
                )

        properties = (
            torch.cuda.get_device_properties(
                self.device
            )
        )

        summary_path = (

            self.output_dir

            / "synchronization_summary.json"
        )

        summary = {

            "status": "completed",

            "trace_path":
                str(self.trace_path),

            "configuration": {

                "device": str(self.device),

                "gpu_name": properties.name,

                "precision": "float32",

                "matrix_size": self.matrix_size,

                "iterations": self.iterations,

                "repeats": self.repeats,

                "warmup": self.warmup,
            },

            "trace_synchronization_event_count":
                len(self.sync_events),

            "benchmark_trial_count":
                len(self.benchmark_results),

            "trace_event_metrics":

                self.records(
                    self.sync_metrics
                ),

            "benchmark_metrics":

                self.records(
                    self.benchmark_metrics
                ),

            "warnings":
                list(self.warnings),

            "generated_files":

                self.generated_files
                + [str(summary_path)],

            "notes": [

                "All benchmark modes perform the "
                "same matrix multiplication, ReLU "
                "and scalar reduction operations.",

                "The asynchronous baseline includes "
                "a final synchronization so completed "
                "GPU work is measured fairly.",

                "Host loop time includes any blocking "
                "operations inside the loop.",

                "CUDA event span includes possible "
                "GPU idle gaps and is not equivalent "
                "to summed kernel execution time.",

                "Scalar extraction includes a small "
                "device-to-host transfer.",

                "Tensor CPU copy includes host "
                "allocation and a larger transfer.",

                "Measured differences therefore "
                "cannot be attributed exclusively "
                "to synchronization overhead.",

                "Trace event durations are inclusive "
                "and may overlap or be nested.",

                "Stream dependency events do not "
                "necessarily block the CPU.",

                "Tensor copy candidates do not "
                "necessarily involve CUDA.",

                "Existing trace analysis and the "
                "controlled benchmark are separate "
                "sources of evidence.",

                "Benchmark results apply to this "
                "specific workload and hardware.",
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
            "TITAN - CPU-GPU SYNCHRONIZATION ANALYSIS"
        )

        print("=" * 70)

        print(
            f"Device      : {self.device}"
        )

        print(
            f"Matrix size : {self.matrix_size}"
        )

        print(
            f"Iterations  : {self.iterations}"
        )

        print(
            f"Repeats     : {self.repeats}"
        )

        print(
            f"Source trace: {self.trace_path.name}"
        )

        self.sync_events = (
            self.extract_synchronization_events()
        )

        self.sync_metrics = (
            self.aggregate_synchronization_events()
        )

        self.benchmark_results = (
            self.run_benchmarks()
        )

        self.benchmark_metrics = (
            self.aggregate_benchmarks()
        )

        self.export_csv(

            self.sync_events,

            "synchronization_events.csv",
        )

        self.export_csv(

            self.sync_metrics,

            "synchronization_event_metrics.csv",
        )

        self.export_csv(

            self.benchmark_results,

            "synchronization_benchmark_trials.csv",
        )

        self.export_csv(

            self.benchmark_metrics,

            "synchronization_benchmark_metrics.csv",
        )

        self.generate_plots()

        summary = self.generate_summary()

        print("\n" + "=" * 70)

        print("SYNCHRONIZATION BENCHMARK SUMMARY")

        print("=" * 70)

        print(

            self.benchmark_metrics[

                [

                    "mode",

                    "median_wall_ms",

                    "relative_wall_time",

                    "wall_time_change_pct",
                ]

            ].to_string(

                index=False,

                float_format=lambda value: (
                    f"{value:.4f}"
                ),
            )
        )

        for warning in self.warnings:

            print(
                f"[WARNING] {warning}"
            )

        print("\nStatus: completed")

        print(

            f"Benchmark trials: "

            f"{len(self.benchmark_results)}"
        )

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
            "TITAN CPU-GPU Synchronization Analysis"
        )
    )

    parser.add_argument(
        "--trace",
        type=Path,
        default=None,
    )

    parser.add_argument(
        "--device",
        default="cuda:0",
    )

    parser.add_argument(
        "--matrix-size",
        type=int,
        default=512,
    )

    parser.add_argument(
        "--iterations",
        type=int,
        default=30,
    )

    parser.add_argument(
        "--repeats",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--warmup",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--dpi",
        type=int,
        default=150,
    )

    args = parser.parse_args()

    trace_path = (

        args.trace

        if args.trace is not None

        else discover_latest_trace(
            PROFILING_ROOT
        )
    )

    analyzer = SynchronizationAnalyzer(

        trace_path=trace_path,

        device=args.device,

        matrix_size=args.matrix_size,

        iterations=args.iterations,

        repeats=args.repeats,

        warmup=args.warmup,

        dpi=args.dpi,
    )

    analyzer.run()


if __name__ == "__main__":

    main()
