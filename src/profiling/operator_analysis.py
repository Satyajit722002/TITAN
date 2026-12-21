
from __future__ import annotations

import argparse
import json
import math
import sys

from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

PROFILING_ROOT = (
    PROJECT_ROOT / "outputs" / "profiling"
)


class OperatorAnalyzer:

    REQUIRED_COLUMNS = [
        "operator",
        "calls",
        "total_cpu_time_us",
        "self_cpu_time_us",
        "mean_cpu_time_us",
        "maximum_cpu_time_us",
        "self_cpu_share_pct",
    ]

    def __init__(
        self,
        trace_path,
        output_dir=None,
        top_n=20,
        dpi=150,
    ):

        self.trace_path = Path(
            trace_path
        ).resolve()

        if not self.trace_path.is_file():

            raise FileNotFoundError(
                f"Trace not found: {self.trace_path}"
            )

        if top_n < 1:

            raise ValueError(
                "top_n must be positive."
            )

        if dpi < 1:

            raise ValueError(
                "dpi must be positive."
            )

        self.top_n = top_n

        self.dpi = dpi

        self.output_dir = (
            Path(output_dir).resolve()
            if output_dir is not None
            else (
                self.trace_path.parent
                / "operator_analysis"
                / self.trace_path.stem
            )
        )

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.generated_files = []

        self.warnings = []

        self.trace = self.load_trace()

        self.events = self.trace["traceEvents"]

        self.cpu_events = self.extract_cpu_events()

        self.kernel_events = self.extract_kernel_events()

        self.operator_metrics = None

        self.kernel_metrics = None

    # -----------------------------------------
    # Trace loading
    # -----------------------------------------

    def load_trace(self):

        with self.trace_path.open(
            "r",
            encoding="utf-8-sig",
        ) as file:

            payload = json.load(file)

        if not isinstance(payload, dict):

            raise ValueError(
                "Trace must contain a JSON object."
            )

        events = payload.get("traceEvents")

        if not isinstance(events, list):

            raise ValueError(
                "Trace does not contain traceEvents."
            )

        return payload

    @staticmethod
    def valid_duration_event(event):

        if not isinstance(event, dict):

            return False

        if event.get("ph") != "X":

            return False

        timestamp = event.get("ts")

        duration = event.get("dur")

        if not isinstance(
            timestamp,
            (int, float),
        ):

            return False

        if not isinstance(
            duration,
            (int, float),
        ):

            return False

        return (
            math.isfinite(timestamp)
            and math.isfinite(duration)
            and duration >= 0
        )

    # -----------------------------------------
    # Event extraction
    # -----------------------------------------

    def extract_cpu_events(self):

        operators = []

        for event in self.events:

            if not self.valid_duration_event(event):

                continue

            if event.get("cat") != "cpu_op":

                continue

            name = str(
                event.get("name", "unknown")
            )

            start = float(event["ts"])

            duration = float(event["dur"])

            operators.append({

                "name": name,

                "pid": event.get("pid", 0),

                "tid": event.get("tid", 0),

                "start": start,

                "end": start + duration,

                "duration": duration,

                "children": [],
            })

        if not operators:

            raise ValueError(
                "No CPU operator events found "
                "in the trace."
            )

        return operators

    def extract_kernel_events(self):

        kernels = []

        for event in self.events:

            if not self.valid_duration_event(event):

                continue

            category = str(
                event.get("cat", "")
            ).lower()

            if category != "kernel":

                continue

            arguments = event.get("args", {})

            if not isinstance(arguments, dict):

                arguments = {}

            kernels.append({

                "name": str(
                    event.get("name", "unknown")
                ),

                "duration": float(
                    event["dur"]
                ),

                "start": float(
                    event["ts"]
                ),

                "device": arguments.get(
                    "device"
                ),

                "stream": arguments.get(
                    "stream"
                ),
            })

        if not kernels:

            self.warnings.append(
                "No CUDA kernel events were found. "
                "The trace may be CPU-only or CUDA "
                "activity collection may be unavailable."
            )

        return kernels

    # -----------------------------------------
    # Nested CPU operator analysis
    # -----------------------------------------

    @staticmethod
    def interval_union_duration(intervals):

        if not intervals:

            return 0.0

        ordered = sorted(intervals)

        current_start, current_end = ordered[0]

        total = 0.0

        for start, end in ordered[1:]:

            if start <= current_end:

                current_end = max(
                    current_end,
                    end,
                )

            else:

                total += (
                    current_end - current_start
                )

                current_start = start

                current_end = end

        total += current_end - current_start

        return total

    def calculate_self_cpu_times(self):

        thread_groups = defaultdict(list)

        for event in self.cpu_events:

            event["children"] = []

            key = (
                event["pid"],
                event["tid"],
            )

            thread_groups[key].append(event)

        overlapping_events = 0

        for events in thread_groups.values():

            events.sort(
                key=lambda event: (
                    event["start"],
                    -event["end"],
                )
            )

            stack = []

            for event in events:

                while (
                    stack
                    and event["start"]
                    >= stack[-1]["end"]
                ):

                    stack.pop()

                while (
                    stack
                    and event["end"]
                    > stack[-1]["end"]
                ):

                    overlapping_events += 1

                    stack.pop()

                if stack:

                    parent = stack[-1]

                    parent["children"].append(
                        (
                            event["start"],
                            event["end"],
                        )
                    )

                stack.append(event)

        for event in self.cpu_events:

            child_time = (
                self.interval_union_duration(
                    event["children"]
                )
            )

            event["self_duration"] = max(
                0.0,
                event["duration"] - child_time,
            )

        if overlapping_events:

            warning = (
                f"Detected {overlapping_events} "
                "partially overlapping CPU events. "
                "Reconstructed self times may differ "
                "from native PyTorch profiler values."
            )

            if warning not in self.warnings:

                self.warnings.append(warning)

    # -----------------------------------------
    # CPU operator aggregation
    # -----------------------------------------

    def aggregate_cpu_operators(self):

        self.calculate_self_cpu_times()

        grouped = defaultdict(
            lambda: {
                "calls": 0,
                "total_cpu_time_us": 0.0,
                "self_cpu_time_us": 0.0,
                "maximum_cpu_time_us": 0.0,
            }
        )

        for event in self.cpu_events:

            item = grouped[event["name"]]

            item["calls"] += 1

            item["total_cpu_time_us"] += (
                event["duration"]
            )

            item["self_cpu_time_us"] += (
                event["self_duration"]
            )

            item["maximum_cpu_time_us"] = max(

                item["maximum_cpu_time_us"],

                event["duration"],
            )

        rows = []

        total_self_time = sum(
            item["self_cpu_time_us"]
            for item in grouped.values()
        )

        for name, item in grouped.items():

            calls = item["calls"]

            self_time = item[
                "self_cpu_time_us"
            ]

            rows.append({

                "operator": name,

                "calls": calls,

                "total_cpu_time_us":
                    item["total_cpu_time_us"],

                "self_cpu_time_us":
                    self_time,

                "mean_cpu_time_us":
                    item["total_cpu_time_us"]
                    / calls,

                "maximum_cpu_time_us":
                    item["maximum_cpu_time_us"],

                "self_cpu_share_pct":
                    (
                        self_time
                        / total_self_time
                        * 100
                    )
                    if total_self_time > 0
                    else 0.0,
            })

        frame = pd.DataFrame(
            rows,
            columns=self.REQUIRED_COLUMNS,
        )

        return frame.sort_values(

            "self_cpu_time_us",

            ascending=False,

        ).reset_index(drop=True)

    # -----------------------------------------
    # CUDA kernel aggregation
    # -----------------------------------------

    def aggregate_cuda_kernels(self):

        columns = [

            "kernel",

            "calls",

            "total_kernel_time_us",

            "mean_kernel_time_us",

            "maximum_kernel_time_us",

            "kernel_time_share_pct",
        ]

        if not self.kernel_events:

            return pd.DataFrame(
                columns=columns
            )

        grouped = defaultdict(
            lambda: {
                "calls": 0,
                "total": 0.0,
                "maximum": 0.0,
            }
        )

        for event in self.kernel_events:

            item = grouped[event["name"]]

            duration = event["duration"]

            item["calls"] += 1

            item["total"] += duration

            item["maximum"] = max(
                item["maximum"],
                duration,
            )

        total_kernel_time = sum(
            item["total"]
            for item in grouped.values()
        )

        rows = []

        for name, item in grouped.items():

            rows.append({

                "kernel": name,

                "calls": item["calls"],

                "total_kernel_time_us":
                    item["total"],

                "mean_kernel_time_us":
                    item["total"] / item["calls"],

                "maximum_kernel_time_us":
                    item["maximum"],

                "kernel_time_share_pct":
                    (
                        item["total"]
                        / total_kernel_time
                        * 100
                    )
                    if total_kernel_time > 0
                    else 0.0,
            })

        frame = pd.DataFrame(
            rows,
            columns=columns,
        )

        return frame.sort_values(

            "total_kernel_time_us",

            ascending=False,

        ).reset_index(drop=True)

    # -----------------------------------------
    # Operator categorization
    # -----------------------------------------

    @staticmethod
    def categorize_operator(name):

        name = name.lower()

        categories = [

            (
                "Convolution",
                (
                    "conv",
                    "cudnn",
                ),
            ),

            (
                "Matrix multiplication",
                (
                    "matmul",
                    "addmm",
                    "bmm",
                    "aten::mm",
                    "linear",
                ),
            ),

            (
                "Normalization",
                (
                    "norm",
                ),
            ),

            (
                "Activation",
                (
                    "relu",
                    "gelu",
                    "sigmoid",
                    "silu",
                    "clamp",
                    "tanh",
                    "softmax",
                ),
            ),

            (
                "Reduction",
                (
                    "mean",
                    "sum",
                    "amax",
                    "amin",
                    "argmax",
                ),
            ),

            (
                "Memory and tensor movement",
                (
                    "copy",
                    "clone",
                    "aten::to",
                    "_to_copy",
                    "contiguous",
                    "empty",
                    "resize",
                ),
            ),

            (
                "Tensor transformation",
                (
                    "view",
                    "reshape",
                    "permute",
                    "transpose",
                    "flatten",
                    "squeeze",
                ),
            ),

            (
                "Element-wise arithmetic",
                (
                    "aten::add",
                    "aten::sub",
                    "aten::mul",
                    "aten::div",
                    "aten::pow",
                ),
            ),
        ]

        for category, patterns in categories:

            if any(
                pattern in name
                for pattern in patterns
            ):

                return category

        return "Other"

    def aggregate_categories(self):

        frame = self.operator_metrics.copy()

        frame["category"] = frame[
            "operator"
        ].map(
            self.categorize_operator
        )

        result = frame.groupby(

            "category",

            as_index=False,

        ).agg({

            "calls": "sum",

            "self_cpu_time_us": "sum",

            "self_cpu_share_pct": "sum",
        })

        return result.sort_values(

            "self_cpu_time_us",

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

        return path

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

        return path

    # -----------------------------------------
    # Visualization
    # -----------------------------------------

    @staticmethod
    def shorten_label(name, limit=65):

        name = str(name)

        if len(name) <= limit:

            return name

        return name[:limit - 3] + "..."

    def draw_horizontal_chart(
        self,
        axis,
        frame,
        label_column,
        value_column,
        title,
        xlabel,
        color,
    ):

        if frame.empty:

            axis.text(

                0.5,
                0.5,

                "Data unavailable",

                ha="center",

                va="center",

                transform=axis.transAxes,
            )

            axis.set_title(title)

            axis.set_axis_off()

            return

        selected = frame.nlargest(

            self.top_n,

            value_column,

        ).sort_values(
            value_column
        )

        labels = [

            self.shorten_label(name)

            for name in selected[label_column]
        ]

        axis.barh(

            range(len(selected)),

            selected[value_column],

            color=color,

            alpha=0.85,
        )

        axis.set_yticks(
            range(len(selected))
        )

        axis.set_yticklabels(

            labels,

            fontsize=8,
        )

        axis.set_title(
            title,
            fontweight="bold",
        )

        axis.set_xlabel(xlabel)

        axis.grid(

            axis="x",

            alpha=0.25,
        )

        axis.set_axisbelow(True)

    def generate_individual_plots(self, categories):

        specifications = [

            (
                self.operator_metrics,
                "operator",
                "self_cpu_time_us",
                "Top CPU Operators by Self Time",
                "Self CPU time (µs)",
                "#2563EB",
                "01_cpu_self_time.png",
            ),

            (
                self.operator_metrics,
                "operator",
                "calls",
                "Most Frequently Called Operators",
                "Operator calls",
                "#9333EA",
                "02_operator_frequency.png",
            ),

            (
                self.operator_metrics,
                "operator",
                "mean_cpu_time_us",
                "Average Inclusive CPU Time",
                "Mean CPU time per call (µs)",
                "#EA580C",
                "03_operator_mean_time.png",
            ),

            (
                self.kernel_metrics,
                "kernel",
                "total_kernel_time_us",
                "Top CUDA Kernels by Summed Duration",
                "Kernel duration (µs)",
                "#16A34A",
                "04_cuda_kernel_time.png",
            ),

            (
                categories,
                "category",
                "self_cpu_time_us",
                "CPU Operator Categories",
                "Self CPU time (µs)",
                "#0891B2",
                "05_operator_categories.png",
            ),
        ]

        for specification in specifications:

            (
                frame,
                label_column,
                value_column,
                title,
                xlabel,
                color,
                filename,
            ) = specification

            if frame.empty:

                continue

            figure, axis = plt.subplots(
                figsize=(13, 8)
            )

            self.draw_horizontal_chart(

                axis,

                frame,

                label_column,

                value_column,

                title,

                xlabel,

                color,
            )

            figure.tight_layout()

            self.save_figure(
                figure,
                filename,
            )

    def generate_dashboard(self, categories):

        figure, axes = plt.subplots(

            2,

            2,

            figsize=(22, 15),
        )

        figure.suptitle(

            "TITAN - Operator-Level "
            "Performance Analysis",

            fontsize=20,

            fontweight="bold",
        )

        self.draw_horizontal_chart(

            axes[0, 0],

            self.operator_metrics,

            "operator",

            "self_cpu_time_us",

            "CPU Operator Self Time",

            "Time (µs)",

            "#2563EB",
        )

        self.draw_horizontal_chart(

            axes[0, 1],

            self.operator_metrics,

            "operator",

            "calls",

            "Operator Call Frequency",

            "Calls",

            "#9333EA",
        )

        self.draw_horizontal_chart(

            axes[1, 0],

            self.kernel_metrics,

            "kernel",

            "total_kernel_time_us",

            "CUDA Kernel Duration",

            "Summed duration (µs)",

            "#16A34A",
        )

        self.draw_horizontal_chart(

            axes[1, 1],

            categories,

            "category",

            "self_cpu_time_us",

            "CPU Computational Categories",

            "Self time (µs)",

            "#EA580C",
        )

        figure.tight_layout(
            rect=(0, 0, 1, 0.96)
        )

        return self.save_figure(

            figure,

            "operator_analysis_dashboard.png",
        )

    # -----------------------------------------
    # Performance summary
    # -----------------------------------------

    def generate_summary(self, categories):

        total_cpu_time = float(

            self.operator_metrics[
                "self_cpu_time_us"
            ].sum()
        )

        total_kernel_time = float(

            self.kernel_metrics[
                "total_kernel_time_us"
            ].sum()
        )

        summary_path = (

            self.output_dir

            / "operator_analysis_summary.json"
        )

        summary = {

            "status": "completed",

            "trace_path":
                str(self.trace_path),

            "total_trace_events":
                len(self.events),

            "cpu_operator_events":
                len(self.cpu_events),

            "unique_cpu_operators":
                len(self.operator_metrics),

            "cuda_kernel_events":
                len(self.kernel_events),

            "unique_cuda_kernels":
                len(self.kernel_metrics),

            "cuda_kernel_data_available":
                bool(self.kernel_events),

            "summed_cpu_self_time_us":
                total_cpu_time,

            "summed_cuda_kernel_time_us":
                total_kernel_time,

            "top_cpu_operators":

                self.operator_metrics.head(
                    self.top_n
                ).to_dict(
                    orient="records"
                ),

            "top_cuda_kernels":

                self.kernel_metrics.head(
                    self.top_n
                ).to_dict(
                    orient="records"
                ),

            "operator_categories":

                categories.to_dict(
                    orient="records"
                ),

            "warnings":
                list(self.warnings),

            "generated_files":

                self.generated_files
                + [str(summary_path)],

            "notes": [

                "CPU self times are reconstructed "
                "from nested cpu_op trace events.",

                "Native profiler operator tables "
                "remain the reference for exact "
                "PyTorch operator attribution.",

                "Summed CPU times across threads "
                "are not wall-clock execution time.",

                "CUDA kernels may execute concurrently.",

                "Summed kernel duration is not "
                "GPU busy time or GPU utilization.",

                "CUDA kernels are not yet correlated "
                "with their parent PyTorch operators.",

                "Operator categorization is heuristic.",

                "Profiler instrumentation can alter "
                "normal execution performance.",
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
            "TITAN - OPERATOR LEVEL PROFILING"
        )

        print("=" * 70)

        print(
            f"Trace: {self.trace_path.name}"
        )

        self.generated_files.clear()

        self.operator_metrics = (
            self.aggregate_cpu_operators()
        )

        self.kernel_metrics = (
            self.aggregate_cuda_kernels()
        )

        categories = (
            self.aggregate_categories()
        )

        self.export_csv(

            self.operator_metrics,

            "cpu_operator_metrics.csv",
        )

        self.export_csv(

            self.kernel_metrics,

            "cuda_kernel_metrics.csv",
        )

        self.export_csv(

            categories,

            "operator_categories.csv",
        )

        self.generate_individual_plots(
            categories
        )

        self.generate_dashboard(
            categories
        )

        summary = self.generate_summary(
            categories
        )

        print("\nTOP CPU OPERATORS")

        print("-" * 70)

        print(

            self.operator_metrics[

                [
                    "operator",
                    "calls",
                    "self_cpu_time_us",
                ]

            ].head(10).to_string(
                index=False
            )
        )

        if not self.kernel_metrics.empty:

            print("\nTOP CUDA KERNELS")

            print("-" * 70)

            for _, row in (
                self.kernel_metrics.head(5).iterrows()
            ):

                name = self.shorten_label(
                    row["kernel"]
                )

                duration = row[
                    "total_kernel_time_us"
                ]

                print(
                    f"{name}: {duration:.3f} µs"
                )

        print("\n" + "=" * 70)

        print("OPERATOR ANALYSIS SUMMARY")

        print("=" * 70)

        print(

            "CPU operator events : "

            f"{summary['cpu_operator_events']}"
        )

        print(

            "Unique operators    : "

            f"{summary['unique_cpu_operators']}"
        )

        print(

            "CUDA kernel events  : "

            f"{summary['cuda_kernel_events']}"
        )

        print(

            "Unique CUDA kernels : "

            f"{summary['unique_cuda_kernels']}"
        )

        print(

            "Generated files     : "

            f"{len(self.generated_files)}"
        )

        for warning in self.warnings:

            print(
                f"[WARNING] {warning}"
            )

        print("Status              : completed")

        print(
            f"Output directory:\n{self.output_dir}"
        )

        return summary


def discover_latest_trace(
    root=PROFILING_ROOT,
):

    root = Path(root)

    if not root.is_dir():

        raise FileNotFoundError(
            f"Profiling directory not found: {root}"
        )

    candidates = []

    for path in root.rglob("trace_*.json"):

        if not path.is_file():

            continue

        summary_path = (

            path.parent

            / "profiler_summary.json"
        )

        if not summary_path.is_file():

            continue

        try:

            metadata = json.loads(

                summary_path.read_text(
                    encoding="utf-8-sig"
                )
            )

        except (
            OSError,
            ValueError,
        ):

            continue

        if not isinstance(metadata, dict):

            continue

        if metadata.get("status") != "completed":

            continue

        candidates.append(path)

    if not candidates:

        raise FileNotFoundError(
            "No completed profiling traces found."
        )

    return max(

        candidates,

        key=lambda path: (
            path.stat().st_mtime_ns,
            str(path),
        ),
    )


def main():

    parser = argparse.ArgumentParser(

        description=(
            "TITAN CPU and CUDA "
            "Operator Analysis"
        )
    )

    parser.add_argument(

        "--trace",

        type=Path,

        default=None,
    )

    parser.add_argument(

        "--root",

        type=Path,

        default=PROFILING_ROOT,
    )

    parser.add_argument(

        "--output",

        type=Path,

        default=None,
    )

    parser.add_argument(

        "--top-n",

        type=int,

        default=20,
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
            args.root
        )
    )

    analyzer = OperatorAnalyzer(

        trace_path=trace_path,

        output_dir=args.output,

        top_n=args.top_n,

        dpi=args.dpi,
    )

    analyzer.run()


if __name__ == "__main__":

    main()
