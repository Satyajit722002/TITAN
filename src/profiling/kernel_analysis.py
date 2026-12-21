
from __future__ import annotations

import argparse
import json
import math

from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

if __package__:
    from .operator_analysis import discover_latest_trace
else:
    from operator_analysis import discover_latest_trace


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROFILING_ROOT = PROJECT_ROOT / "outputs" / "profiling"


class KernelAnalyzer:

    def __init__(
        self,
        trace_path,
        output_dir=None,
        top_n=20,
        dpi=150,
    ):

        self.trace_path = Path(trace_path).resolve()

        if not self.trace_path.is_file():
            raise FileNotFoundError(self.trace_path)

        if top_n < 1 or dpi < 1:
            raise ValueError(
                "top_n and dpi must be positive."
            )

        self.top_n = top_n
        self.dpi = dpi

        self.output_dir = (
            Path(output_dir).resolve()
            if output_dir is not None
            else (
                self.trace_path.parent
                / "kernel_analysis"
                / self.trace_path.stem
            )
        )

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.generated_files = []
        self.warnings = []

        self.events = self.load_trace()

        self.cpu_events = self.extract_events(
            {"cpu_op"}
        )

        self.runtime_events = self.extract_events(
            {"cuda_runtime", "cuda_driver"}
        )

        self.kernel_events = self.extract_events(
            {"kernel"}
        )

        self.kernels = None
        self.kernel_metrics = None
        self.operator_metrics = None
        self.stream_metrics = None
        self.device_metrics = None

    # -----------------------------------------
    # Trace loading
    # -----------------------------------------

    def load_trace(self):

        payload = json.loads(
            self.trace_path.read_text(
                encoding="utf-8-sig"
            )
        )

        if not isinstance(payload, dict):
            raise ValueError(
                "Invalid trace JSON object."
            )

        events = payload.get("traceEvents")

        if not isinstance(events, list):
            raise ValueError(
                "Missing traceEvents."
            )

        return events

    @staticmethod
    def normalize_identifier(value):

        if value is None:
            return None

        if isinstance(value, bool):
            return None

        value = str(value).strip()

        if value in ("", "-1"):
            return None

        return value

    @staticmethod
    def numeric_value(value):

        try:
            value = float(value)
        except (TypeError, ValueError):
            return None

        return value if math.isfinite(value) else None

    @staticmethod
    def get_argument(arguments, *names):

        normalized = {
            str(key).lower().replace("_", " "):
                value
            for key, value in arguments.items()
        }

        for name in names:

            key = name.lower().replace("_", " ")

            if key in normalized:
                return normalized[key]

        return None

    def extract_events(self, categories):

        extracted = []

        for index, event in enumerate(self.events):

            if not isinstance(event, dict):
                continue

            if event.get("ph") != "X":
                continue

            category = str(
                event.get("cat", "")
            ).lower()

            if category not in categories:
                continue

            start = self.numeric_value(
                event.get("ts")
            )

            duration = self.numeric_value(
                event.get("dur")
            )

            if (
                start is None
                or duration is None
                or duration < 0
            ):
                continue

            arguments = event.get("args", {})

            if not isinstance(arguments, dict):
                arguments = {}

            extracted.append({

                "event_index": index,

                "name": str(
                    event.get("name", "unknown")
                ),

                "category": category,

                "pid": event.get("pid"),

                "tid": event.get("tid"),

                "start": start,

                "end": start + duration,

                "duration": duration,

                "correlation":
                    self.normalize_identifier(
                        self.get_argument(
                            arguments,
                            "correlation",
                            "correlation id",
                        )
                    ),

                "external_id":
                    self.normalize_identifier(
                        self.get_argument(
                            arguments,
                            "external id",
                        )
                    ),

                "device":
                    self.normalize_identifier(
                        self.get_argument(
                            arguments,
                            "device",
                            "device id",
                        )
                    ),

                "stream":
                    self.normalize_identifier(
                        self.get_argument(
                            arguments,
                            "stream",
                            "stream id",
                        )
                    ),

                "registers_per_thread":
                    self.numeric_value(
                        self.get_argument(
                            arguments,
                            "registers per thread",
                        )
                    ),

                "shared_memory_bytes":
                    self.numeric_value(
                        self.get_argument(
                            arguments,
                            "shared memory",
                        )
                    ),

                "grid":
                    self.get_argument(
                        arguments,
                        "grid",
                    ),

                "block":
                    self.get_argument(
                        arguments,
                        "block",
                    ),
            })

        return extracted

    # -----------------------------------------
    # CUDA launch correlation
    # -----------------------------------------

    @staticmethod
    def is_kernel_launch(event):

        name = event["name"].lower()

        return (
            "launchkernel" in name
            or "launchcooperativekernel" in name
            or "launchgrid" in name
        )

    def build_correlation_index(self):

        index = defaultdict(list)

        for event in self.runtime_events:

            if not self.is_kernel_launch(event):
                continue

            correlation = event["correlation"]

            if correlation is not None:
                index[correlation].append(event)

        return index

    def build_external_id_index(self):

        index = defaultdict(list)

        for event in self.cpu_events:

            external_id = event["external_id"]

            if external_id is not None:
                index[external_id].append(event)

        return index

    def build_thread_index(self):

        index = defaultdict(list)

        for event in self.cpu_events:

            key = (
                event["pid"],
                event["tid"],
            )

            index[key].append(event)

        return index

    @staticmethod
    def contains_event(parent, child):

        tolerance = 0.001

        return (
            parent["start"]
            <= child["start"] + tolerance

            and parent["end"]
            >= child["end"] - tolerance
        )

    def find_launch(self, kernel, correlation_index):

        correlation = kernel["correlation"]

        if correlation is None:
            return None, "missing_correlation"

        candidates = correlation_index.get(
            correlation,
            [],
        )

        candidates = [
            event
            for event in candidates
            if event["start"]
            <= kernel["start"] + 0.001
        ]

        if not candidates:
            return None, "launch_not_found"

        if len(candidates) != 1:
            return None, "ambiguous_launch"

        return candidates[0], "matched"

    def find_operator(
        self,
        kernel,
        launch,
        external_index,
        thread_index,
    ):

        # Prefer external-ID attribution.
        # Use launch containment to disambiguate.

        identifiers = []

        if launch is not None:
            identifiers.append(
                launch["external_id"]
            )

        identifiers.append(
            kernel["external_id"]
        )

        identifiers = list(
            dict.fromkeys(
                identifier
                for identifier in identifiers
                if identifier is not None
            )
        )

        for identifier in identifiers:

            candidates = external_index.get(
                identifier,
                [],
            )

            if launch is not None:

                candidates = [
                    event
                    for event in candidates
                    if (
                        event["pid"] == launch["pid"]
                        and event["tid"] == launch["tid"]
                        and self.contains_event(
                            event,
                            launch,
                        )
                    )
                ]

            if len(candidates) == 1:

                return (
                    candidates[0],
                    "external_id",
                )

        # Fallback: smallest enclosing CPU operator
        # on the same host process and thread.

        if launch is not None:

            key = (
                launch["pid"],
                launch["tid"],
            )

            candidates = [

                event

                for event in thread_index.get(
                    key,
                    [],
                )

                if self.contains_event(
                    event,
                    launch,
                )
            ]

            candidates.sort(
                key=lambda event: event["duration"]
            )

            if candidates:

                if (
                    len(candidates) > 1
                    and abs(
                        candidates[0]["duration"]
                        - candidates[1]["duration"]
                    ) < 0.001
                ):

                    return None, "ambiguous_operator"

                return (
                    candidates[0],
                    "thread_containment",
                )

        return None, "unmatched"

    def correlate_kernels(self):

        correlation_index = (
            self.build_correlation_index()
        )

        external_index = (
            self.build_external_id_index()
        )

        thread_index = (
            self.build_thread_index()
        )

        rows = []

        origin = min(
            (
                event["start"]
                for event in self.kernel_events
            ),
            default=0.0,
        )

        for kernel in self.kernel_events:

            launch, launch_status = self.find_launch(
                kernel,
                correlation_index,
            )

            operator, attribution = self.find_operator(
                kernel,
                launch,
                external_index,
                thread_index,
            )

            launch_latency = None
            launch_duration = None
            launch_end_to_start = None

            if launch is not None:

                launch_latency = (
                    kernel["start"]
                    - launch["start"]
                )

                launch_duration = (
                    launch["duration"]
                )

                launch_end_to_start = (
                    kernel["start"]
                    - launch["end"]
                )

            rows.append({

                "kernel": kernel["name"],

                "operator":
                    operator["name"]
                    if operator is not None
                    else "unattributed",

                "attribution_method": attribution,

                "launch_status": launch_status,

                "correlation_id":
                    kernel["correlation"],

                "external_id":
                    kernel["external_id"],

                "device":
                    kernel["device"] or "unknown",

                "stream":
                    kernel["stream"] or "unknown",

                "start_us":
                    kernel["start"] - origin,

                "end_us":
                    kernel["end"] - origin,

                "duration_us":
                    kernel["duration"],

                "launch_api_duration_us":
                    launch_duration,

                "launch_to_start_us":
                    launch_latency,

                "launch_end_to_start_us":
                    launch_end_to_start,

                "registers_per_thread":
                    kernel["registers_per_thread"],

                "shared_memory_bytes":
                    kernel["shared_memory_bytes"],

                "grid":
                    json.dumps(kernel["grid"]),

                "block":
                    json.dumps(kernel["block"]),
            })

        columns = [

            "kernel",
            "operator",
            "attribution_method",
            "launch_status",
            "correlation_id",
            "external_id",
            "device",
            "stream",
            "start_us",
            "end_us",
            "duration_us",
            "launch_api_duration_us",
            "launch_to_start_us",
            "launch_end_to_start_us",
            "registers_per_thread",
            "shared_memory_bytes",
            "grid",
            "block",
        ]

        return pd.DataFrame(
            rows,
            columns=columns,
        )

    # -----------------------------------------
    # Kernel execution intervals
    # -----------------------------------------

    @staticmethod
    def merge_intervals(intervals):

        intervals = sorted(
            (start, end)
            for start, end in intervals
            if end > start
        )

        merged = []

        for start, end in intervals:

            if not merged or start > merged[-1][1]:

                merged.append([start, end])

            else:

                merged[-1][1] = max(
                    merged[-1][1],
                    end,
                )

        return merged

    @classmethod
    def calculate_busy_time(cls, intervals):

        merged = cls.merge_intervals(
            intervals
        )

        return sum(
            end - start
            for start, end in merged
        )

    @staticmethod
    def calculate_concurrency(intervals):

        boundaries = defaultdict(int)

        for start, end in intervals:

            if end <= start:
                continue

            boundaries[start] += 1
            boundaries[end] -= 1

        active = 0
        maximum = 0
        concurrent_time = 0.0
        previous = None

        for timestamp in sorted(boundaries):

            if previous is not None and active >= 2:

                concurrent_time += (
                    timestamp - previous
                )

            active += boundaries[timestamp]

            maximum = max(
                maximum,
                active,
            )

            previous = timestamp

        return {
            "maximum_concurrent_kernels": maximum,
            "concurrent_execution_us": concurrent_time,
        }

    def calculate_device_metrics(self):

        rows = []

        for device, frame in self.kernels.groupby(
            "device",
            sort=False,
        ):

            intervals = list(
                zip(
                    frame["start_us"],
                    frame["end_us"],
                )
            )

            span = float(
                frame["end_us"].max()
                - frame["start_us"].min()
            )

            summed = float(
                frame["duration_us"].sum()
            )

            busy = float(
                self.calculate_busy_time(
                    intervals
                )
            )

            concurrency = (
                self.calculate_concurrency(
                    intervals
                )
            )

            rows.append({

                "device": device,

                "kernel_count": len(frame),

                "observed_span_us": span,

                "summed_kernel_duration_us": summed,

                "kernel_busy_time_us": busy,

                "kernel_gap_time_us":
                    max(0.0, span - busy),

                "kernel_timeline_coverage_pct":
                    busy / span * 100
                    if span > 0
                    else None,

                "overlapping_duration_excess_us":
                    max(0.0, summed - busy),

                **concurrency,
            })

        return pd.DataFrame(rows)

    # -----------------------------------------
    # Statistical aggregation
    # -----------------------------------------

    @staticmethod
    def aggregate(frame, group_columns):

        columns = group_columns + [

            "calls",
            "total_duration_us",
            "mean_duration_us",
            "median_duration_us",
            "p95_duration_us",
            "maximum_duration_us",
            "duration_share_pct",
        ]

        if frame.empty:

            return pd.DataFrame(
                columns=columns
            )

        result = frame.groupby(

            group_columns,

            dropna=False,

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

            median_duration_us=(
                "duration_us",
                "median",
            ),

            p95_duration_us=(
                "duration_us",
                lambda values: values.quantile(0.95),
            ),

            maximum_duration_us=(
                "duration_us",
                "max",
            ),
        )

        total = result[
            "total_duration_us"
        ].sum()

        result["duration_share_pct"] = (
            result["total_duration_us"]
            / total * 100
            if total > 0
            else 0.0
        )

        return result.sort_values(

            "total_duration_us",

            ascending=False,

        ).reset_index(drop=True)

    @staticmethod
    def latency_statistics(values):

        values = pd.to_numeric(
            values,
            errors="coerce",
        ).dropna()

        if values.empty:
            return None

        return {

            "samples": int(len(values)),

            "minimum_us": float(values.min()),

            "maximum_us": float(values.max()),

            "mean_us": float(values.mean()),

            "median_us": float(values.median()),

            "p95_us": float(values.quantile(0.95)),
        }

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

    @staticmethod
    def shorten(name, limit=60):

        name = str(name)

        return (
            name
            if len(name) <= limit
            else name[:limit - 3] + "..."
        )

    # -----------------------------------------
    # Visualization
    # -----------------------------------------

    def draw_ranking(
        self,
        axis,
        frame,
        label,
        metric,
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
            metric,
        ).sort_values(metric)

        labels = [
            self.shorten(name)
            for name in selected[label]
        ]

        axis.barh(
            range(len(selected)),
            selected[metric],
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

    def draw_timeline(self, axis):

        if self.kernels.empty:

            axis.set_title("CUDA kernel timeline")
            axis.set_axis_off()

            return

        # Limit visualization size only.
        # Statistics still use every kernel.

        frame = self.kernels.sort_values(
            "start_us"
        ).head(5000)

        groups = list(
            frame.groupby(
                ["device", "stream"],
                sort=False,
            )
        )

        colors = plt.get_cmap("tab10")

        labels = []

        for index, ((device, stream), group) in enumerate(
            groups
        ):

            intervals = list(
                zip(
                    group["start_us"] / 1000,
                    group["duration_us"] / 1000,
                )
            )

            axis.broken_barh(

                intervals,

                (index - 0.35, 0.7),

                facecolors=colors(index % 10),
            )

            labels.append(
                f"GPU {device} / Stream {stream}"
            )

        axis.set_yticks(
            range(len(labels))
        )

        axis.set_yticklabels(
            labels,
            fontsize=8,
        )

        axis.set_xlabel(
            "Relative trace time (ms)"
        )

        axis.set_title(
            "CUDA Kernel Execution Timeline",
            fontweight="bold",
        )

        axis.grid(
            axis="x",
            alpha=0.25,
        )

        if len(self.kernels) > 5000:

            axis.text(
                0.99,
                0.98,
                "First 5,000 kernels shown",
                transform=axis.transAxes,
                ha="right",
                va="top",
                fontsize=8,
            )

    def draw_latency_distribution(self, axis):

        values = pd.to_numeric(

            self.kernels["launch_to_start_us"],

            errors="coerce",

        ).dropna()

        values = values[values >= 0]

        if values.empty:

            axis.text(
                0.5,
                0.5,
                "Launch correlation unavailable",
                ha="center",
                va="center",
                transform=axis.transAxes,
            )

            axis.set_title(
                "Launch-to-start latency"
            )

            axis.set_axis_off()

            return

        axis.hist(
            values,
            bins=min(30, max(1, len(values))),
            color="#9333EA",
            edgecolor="white",
            alpha=0.85,
        )

        axis.set_title(
            "Launch-to-Start Latency Distribution",
            fontweight="bold",
        )

        axis.set_xlabel("Latency (µs)")
        axis.set_ylabel("Kernel count")

        axis.grid(
            axis="y",
            alpha=0.25,
        )

    def draw_attribution(self, axis):

        counts = self.kernels[
            "attribution_method"
        ].value_counts()

        if counts.empty:

            axis.set_axis_off()
            return

        axis.barh(

            counts.index,

            counts.values,

            color="#0891B2",
        )

        axis.set_title(
            "Kernel Attribution Methods",
            fontweight="bold",
        )

        axis.set_xlabel("Kernel count")

        axis.grid(
            axis="x",
            alpha=0.25,
        )

    def draw_device_coverage(self, axis):

        if self.device_metrics.empty:

            axis.set_axis_off()
            return

        frame = self.device_metrics

        labels = [
            f"GPU {device}"
            for device in frame["device"]
        ]

        busy = frame[
            "kernel_timeline_coverage_pct"
        ].fillna(0)

        axis.barh(
            labels,
            busy,
            color="#16A34A",
            label="Kernel busy",
        )

        axis.barh(
            labels,
            100 - busy,
            left=busy,
            color="#CBD5E1",
            label="Kernel gaps",
        )

        axis.set_xlim(0, 100)

        axis.set_xlabel(
            "Observed kernel span (%)"
        )

        axis.set_title(
            "Kernel Timeline Coverage",
            fontweight="bold",
        )

        axis.legend()

    def generate_plots(self):

        figure, axis = plt.subplots(
            figsize=(16, 6)
        )

        self.draw_timeline(axis)

        figure.tight_layout()

        self.save_figure(
            figure,
            "01_kernel_timeline.png",
        )

        figure, axis = plt.subplots(
            figsize=(13, 8)
        )

        self.draw_ranking(

            axis,

            self.kernel_metrics,

            "kernel",

            "total_duration_us",

            "Most Expensive CUDA Kernels",

            "Summed duration (µs)",

            "#2563EB",
        )

        figure.tight_layout()

        self.save_figure(
            figure,
            "02_kernel_duration.png",
        )

        figure, axis = plt.subplots(
            figsize=(13, 8)
        )

        self.draw_ranking(

            axis,

            self.operator_metrics,

            "operator",

            "total_duration_us",

            "CUDA Duration by Attributed Operator",

            "Summed duration (µs)",

            "#EA580C",
        )

        figure.tight_layout()

        self.save_figure(
            figure,
            "03_operator_cuda_attribution.png",
        )

        figure, axis = plt.subplots(
            figsize=(12, 6)
        )

        self.draw_latency_distribution(axis)

        figure.tight_layout()

        self.save_figure(
            figure,
            "04_launch_latency.png",
        )

        figure, axis = plt.subplots(
            figsize=(12, 6)
        )

        self.draw_device_coverage(axis)

        figure.tight_layout()

        self.save_figure(
            figure,
            "05_kernel_timeline_coverage.png",
        )

    def generate_dashboard(self):

        figure, axes = plt.subplots(
            3,
            2,
            figsize=(24, 19),
        )

        figure.suptitle(

            "TITAN - CUDA Kernel Execution Analysis",

            fontsize=22,

            fontweight="bold",
        )

        self.draw_timeline(
            axes[0, 0]
        )

        self.draw_ranking(

            axes[0, 1],

            self.kernel_metrics,

            "kernel",

            "total_duration_us",

            "CUDA Kernel Duration",

            "Summed duration (µs)",

            "#2563EB",
        )

        self.draw_ranking(

            axes[1, 0],

            self.operator_metrics,

            "operator",

            "total_duration_us",

            "Operator CUDA Attribution",

            "Summed duration (µs)",

            "#EA580C",
        )

        self.draw_latency_distribution(
            axes[1, 1]
        )

        self.draw_attribution(
            axes[2, 0]
        )

        self.draw_device_coverage(
            axes[2, 1]
        )

        figure.tight_layout(
            rect=(0, 0, 1, 0.96)
        )

        self.save_figure(
            figure,
            "kernel_analysis_dashboard.png",
        )

    # -----------------------------------------
    # Diagnostics and summary
    # -----------------------------------------

    @staticmethod
    def records(frame):

        return json.loads(
            frame.to_json(
                orient="records"
            )
        )

    def generate_summary(self):

        total = len(self.kernels)

        attributed = int(
            self.kernels["attribution_method"].isin(
                [
                    "external_id",
                    "thread_containment",
                ]
            ).sum()
        )

        matched_launches = int(
            (
                self.kernels["launch_status"]
                == "matched"
            ).sum()
        )

        if total == 0:

            self.warnings.append(
                "No CUDA kernel events were recorded."
            )

        elif attributed < total:

            self.warnings.append(
                f"{total - attributed} kernels could "
                "not be attributed to a CPU operator."
            )

        if matched_launches < total:

            self.warnings.append(
                "Some kernel launches could not "
                "be uniquely correlated."
            )

        if (
            not self.kernels.empty
            and (
                self.kernels["device"] == "unknown"
            ).any()
        ):

            self.warnings.append(
                "Some kernels lack device identifiers. "
                "Their timeline statistics may combine "
                "events from unidentified devices."
            )

        summary_path = (
            self.output_dir
            / "kernel_analysis_summary.json"
        )

        summary = {

            "status":
                "completed"
                if total > 0
                else "no_cuda_data",

            "trace_path":
                str(self.trace_path),

            "cpu_operator_events":
                len(self.cpu_events),

            "cuda_runtime_events":
                len(self.runtime_events),

            "kernel_count":
                total,

            "unique_kernels":
                int(self.kernels["kernel"].nunique()),

            "attributed_kernels":
                attributed,

            "unattributed_kernels":
                total - attributed,

            "operator_attribution_pct":
                attributed / total * 100
                if total > 0
                else None,

            "matched_launches":
                matched_launches,

            "launch_correlation_pct":
                matched_launches / total * 100
                if total > 0
                else None,

            "launch_to_start_latency":
                self.latency_statistics(
                    self.kernels["launch_to_start_us"]
                ),

            "launch_api_duration":
                self.latency_statistics(
                    self.kernels[
                        "launch_api_duration_us"
                    ]
                ),

            "launch_end_to_start_offset":
                self.latency_statistics(
                    self.kernels[
                        "launch_end_to_start_us"
                    ]
                ),

            "device_metrics":
                self.records(
                    self.device_metrics
                ),

            "stream_metrics":
                self.records(
                    self.stream_metrics
                ),

            "top_kernels":
                self.records(
                    self.kernel_metrics.head(
                        self.top_n
                    )
                ),

            "top_attributed_operators":
                self.records(
                    self.operator_metrics.head(
                        self.top_n
                    )
                ),

            "warnings":
                list(self.warnings),

            "generated_files":
                self.generated_files
                + [str(summary_path)],

            "notes": [

                "All duration measurements are "
                "expressed in microseconds.",

                "External-ID attribution is preferred. "
                "Host thread containment is a "
                "heuristic fallback.",

                "Ambiguous launch correlations "
                "are not force-matched.",

                "Kernel busy time is the union "
                "of recorded kernel intervals.",

                "Timeline coverage is measured "
                "from the first kernel start "
                "to the last kernel end.",

                "Timeline coverage is not SM "
                "occupancy or hardware utilization.",

                "Memory transfers are not included "
                "in kernel busy-time calculations.",

                "Launch-to-start latency includes "
                "host dispatch and GPU scheduling.",

                "Negative launch-end-to-start "
                "offsets are possible because GPU "
                "execution can begin before the "
                "host launch API returns.",

                "Profiler overhead can affect "
                "measured execution timing.",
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

        self.generated_files.clear()
        self.warnings.clear()

        print("\n" + "=" * 70)
        print("TITAN - CUDA KERNEL EXECUTION ANALYSIS")
        print("=" * 70)

        print(
            f"Trace: {self.trace_path.name}"
        )

        self.kernels = (
            self.correlate_kernels()
        )

        self.kernel_metrics = self.aggregate(

            self.kernels,

            ["kernel"],
        )

        self.operator_metrics = self.aggregate(

            self.kernels,

            ["operator"],
        )

        self.stream_metrics = self.aggregate(

            self.kernels,

            ["device", "stream"],
        )

        self.device_metrics = (
            self.calculate_device_metrics()
        )

        self.export_csv(
            self.kernels,
            "kernel_events.csv",
        )

        self.export_csv(
            self.kernel_metrics,
            "kernel_metrics.csv",
        )

        self.export_csv(
            self.operator_metrics,
            "operator_cuda_metrics.csv",
        )

        self.export_csv(
            self.stream_metrics,
            "cuda_stream_metrics.csv",
        )

        self.export_csv(
            self.device_metrics,
            "device_timeline_metrics.csv",
        )

        if not self.kernels.empty:

            self.generate_plots()
            self.generate_dashboard()

        summary = self.generate_summary()

        print("\nKERNEL CORRELATION SUMMARY")
        print("-" * 70)

        print(
            f"Kernel events       : "
            f"{summary['kernel_count']}"
        )

        print(
            f"Unique kernels      : "
            f"{summary['unique_kernels']}"
        )

        print(
            f"Matched launches    : "
            f"{summary['matched_launches']}"
        )

        print(
            f"Attributed kernels  : "
            f"{summary['attributed_kernels']}"
        )

        percentage = summary[
            "operator_attribution_pct"
        ]

        if percentage is not None:

            print(
                f"Attribution rate    : "
                f"{percentage:.2f}%"
            )

        for device in summary["device_metrics"]:

            print("\nDEVICE TIMELINE")

            print(
                f"Device              : "
                f"{device['device']}"
            )

            print(
                f"Kernel busy time    : "
                f"{device['kernel_busy_time_us']:.3f} us"
            )

            print(
                f"Kernel gap time     : "
                f"{device['kernel_gap_time_us']:.3f} us"
            )

            coverage = device[
                "kernel_timeline_coverage_pct"
            ]

            if coverage is not None:

                print(
                    f"Timeline coverage   : "
                    f"{coverage:.2f}%"
                )

            print(
                f"Maximum concurrency : "
                f"{device['maximum_concurrent_kernels']}"
            )

        for warning in self.warnings:

            print(
                f"[WARNING] {warning}"
            )

        print("\n" + "=" * 70)

        print(
            f"Status              : "
            f"{summary['status']}"
        )

        print(
            f"Generated files     : "
            f"{len(self.generated_files)}"
        )

        print(
            f"Output directory:\n{self.output_dir}"
        )

        return summary


def main():

    parser = argparse.ArgumentParser(

        description=(
            "TITAN CUDA Kernel Execution "
            "and Correlation Analysis"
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

    analyzer = KernelAnalyzer(

        trace_path=trace_path,

        output_dir=args.output,

        top_n=args.top_n,

        dpi=args.dpi,
    )

    summary = analyzer.run()

    if summary["status"] != "completed":

        raise SystemExit(1)


if __name__ == "__main__":

    main()
