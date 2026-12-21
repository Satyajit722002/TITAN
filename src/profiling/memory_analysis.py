
from __future__ import annotations

import argparse
import gc
import json
import math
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

MEMORY_ROOT = PROFILING_ROOT / "memory_analysis"

MIB = 1024 ** 2


class MemoryAnalyzer:

    def __init__(
        self,
        trace_path,
        device="cuda:0",
        output_root=MEMORY_ROOT,
        dpi=150,
        min_free_vram_mib=512,
    ):

        self.trace_path = Path(trace_path).resolve()

        self.device = torch.device(device)

        self.dpi = dpi

        self.min_free_vram_mib = min_free_vram_mib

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
        self.snapshots = []

        self.start_time = None

        self.trace_events = self.load_trace()

        self.memory_events = None
        self.trace_metrics = None
        self.snapshot_metrics = None

        self.allocator_backend = (
            torch.cuda.get_allocator_backend()
        )

    # -----------------------------------------
    # Configuration validation
    # -----------------------------------------

    def validate_configuration(self):

        if not self.trace_path.is_file():

            raise FileNotFoundError(
                self.trace_path
            )

        if self.device.type != "cuda":

            raise ValueError(
                "CUDA device required."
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

        if self.dpi < 1:

            raise ValueError(
                "DPI must be positive."
            )

        if self.min_free_vram_mib < 256:

            raise ValueError(
                "Minimum free VRAM must be "
                "at least 256 MiB."
            )

    # -----------------------------------------
    # Existing profiler trace analysis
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

    @staticmethod
    def numeric_value(value):

        try:

            value = float(value)

        except (TypeError, ValueError):

            return None

        return (
            value
            if math.isfinite(value)
            else None
        )

    def extract_memory_events(self):

        rows = []

        for event in self.trace_events:

            if not isinstance(event, dict):

                continue

            if event.get("name") != "[memory]":

                continue

            arguments = event.get("args", {})

            if not isinstance(arguments, dict):

                continue

            timestamp = self.numeric_value(
                event.get("ts")
            )

            size_bytes = self.numeric_value(
                self.get_argument(
                    arguments,
                    "bytes",
                )
            )

            if (
                timestamp is None
                or size_bytes is None
            ):

                continue

            device_type = self.get_argument(

                arguments,

                "device type",
            )

            device_id = self.get_argument(

                arguments,

                "device id",
            )

            device_type = str(device_type).lower()

            if device_type in ("1", "cuda"):

                device_type = "cuda"

            elif device_type in ("0", "cpu"):

                device_type = "cpu"

            else:

                device_type = "unknown"

            total_allocated = self.numeric_value(

                self.get_argument(
                    arguments,
                    "total allocated",
                )
            )

            total_reserved = self.numeric_value(

                self.get_argument(
                    arguments,
                    "total reserved",
                )
            )

            rows.append({

                "timestamp_us": timestamp,

                "device_type": device_type,

                "device_id": str(device_id),

                "event_type":

                    "allocation"
                    if size_bytes > 0
                    else (
                        "deallocation"
                        if size_bytes < 0
                        else "zero_size"
                    ),

                "size_bytes": size_bytes,

                "size_mib":
                    size_bytes / MIB,

                "total_allocated_mib":

                    total_allocated / MIB
                    if total_allocated is not None
                    else None,

                "total_reserved_mib":

                    total_reserved / MIB
                    if total_reserved is not None
                    else None,

                "address":

                    self.get_argument(
                        arguments,
                        "addr",
                        "address",
                    ),
            })

        columns = [

            "timestamp_us",
            "device_type",
            "device_id",
            "event_type",
            "size_bytes",
            "size_mib",
            "total_allocated_mib",
            "total_reserved_mib",
            "address",
        ]

        frame = pd.DataFrame(
            rows,
            columns=columns,
        )

        frame = frame.sort_values(
            "timestamp_us",
            kind="stable",
        ).reset_index(drop=True)

        frame["relative_time_ms"] = (

            (
                frame["timestamp_us"]
                - frame["timestamp_us"].min()
            ) / 1000

            if not frame.empty
            else pd.Series(dtype=float)
        )

        return frame

    def aggregate_trace_memory(self):

        rows = []

        for (device_type, device_id), frame in (
            self.memory_events.groupby(
                ["device_type", "device_id"],
                dropna=False,
            )
        ):

            allocations = frame[
                frame["size_bytes"] > 0
            ]

            deallocations = frame[
                frame["size_bytes"] < 0
            ]

            allocated = frame[
                "total_allocated_mib"
            ].dropna()

            reserved = frame[
                "total_reserved_mib"
            ].dropna()

            rows.append({

                "device_type": device_type,

                "device_id": device_id,

                "allocation_events":
                    len(allocations),

                "deallocation_events":
                    len(deallocations),

                "total_allocation_volume_mib":

                    float(
                        allocations["size_mib"].sum()
                    ),

                "total_deallocation_volume_mib":

                    float(
                        -deallocations["size_mib"].sum()
                    ),

                "net_recorded_change_mib":

                    float(
                        frame["size_mib"].sum()
                    ),

                "largest_allocation_mib":

                    float(
                        allocations["size_mib"].max()
                    )
                    if not allocations.empty
                    else None,

                "maximum_reported_allocated_mib":

                    float(allocated.max())
                    if not allocated.empty
                    else None,

                "maximum_reported_reserved_mib":

                    float(reserved.max())
                    if not reserved.empty
                    else None,
            })

        return pd.DataFrame(
            rows,
            columns=[
                "device_type",
                "device_id",
                "allocation_events",
                "deallocation_events",
                "total_allocation_volume_mib",
                "total_deallocation_volume_mib",
                "net_recorded_change_mib",
                "largest_allocation_mib",
                "maximum_reported_allocated_mib",
                "maximum_reported_reserved_mib",
            ],
        )

    # -----------------------------------------
    # GPU memory safety
    # -----------------------------------------

    def check_memory_budget(self, requested_bytes=0):

        free_memory, total_memory = (
            torch.cuda.mem_get_info(
                self.device
            )
        )

        required = (

            requested_bytes

            + self.min_free_vram_mib * MIB
        )

        if free_memory < required:

            raise RuntimeError(

                "Insufficient safe GPU memory. "

                f"Free: {free_memory / MIB:.2f} MiB. "

                f"Required: {required / MIB:.2f} MiB."
            )

        return free_memory, total_memory

    def allocate_tensor(self, size_mib):

        requested_bytes = int(
            size_mib * MIB
        )

        self.check_memory_budget(
            requested_bytes
        )

        elements = requested_bytes // 4

        tensor = torch.empty(

            elements,

            device=self.device,

            dtype=torch.float32,
        )

        # Touch allocated memory so the workload
        # performs a real device operation.

        tensor.fill_(1.0)

        return tensor

    # -----------------------------------------
    # Allocator snapshots
    # -----------------------------------------

    def capture_snapshot(self, stage):

        torch.cuda.synchronize(
            self.device
        )

        stats = torch.cuda.memory_stats(
            self.device
        )

        free_memory, total_memory = (
            torch.cuda.mem_get_info(
                self.device
            )
        )

        allocated = torch.cuda.memory_allocated(
            self.device
        )

        reserved = torch.cuda.memory_reserved(
            self.device
        )

        inactive_split = stats.get(
            "inactive_split_bytes.all.current"
        )

        reserved_gap = max(
            0,
            reserved - allocated,
        )

        snapshot = {

            "step": len(self.snapshots),

            "stage": stage,

            "elapsed_seconds":

                time.perf_counter()
                - self.start_time,

            "allocated_mib":
                allocated / MIB,

            "reserved_mib":
                reserved / MIB,

            "reserved_unallocated_mib":
                reserved_gap / MIB,

            "peak_allocated_mib":

                torch.cuda.max_memory_allocated(
                    self.device
                ) / MIB,

            "peak_reserved_mib":

                torch.cuda.max_memory_reserved(
                    self.device
                ) / MIB,

            "inactive_split_mib":

                inactive_split / MIB
                if inactive_split is not None
                else None,

            "inactive_split_share_pct":

                inactive_split / reserved * 100

                if (
                    inactive_split is not None
                    and reserved > 0
                )

                else None,

            "active_blocks":

                stats.get(
                    "active.all.current"
                ),

            "allocator_segments":

                stats.get(
                    "segment.all.current"
                ),

            "allocation_retries":

                stats.get(
                    "num_alloc_retries"
                ),

            "oom_count":

                stats.get(
                    "num_ooms"
                ),

            "device_free_mib":
                free_memory / MIB,

            "device_total_mib":
                total_memory / MIB,

            "device_used_mib":

                (
                    total_memory
                    - free_memory
                ) / MIB,
        }

        self.snapshots.append(snapshot)

        print(

            f"[MEMORY] {stage:<30} "

            f"| Allocated: "

            f"{snapshot['allocated_mib']:8.2f} MiB "

            f"| Reserved: "

            f"{snapshot['reserved_mib']:8.2f} MiB"
        )

        return snapshot

    # -----------------------------------------
    # Controlled allocation experiment
    # -----------------------------------------

    def run_allocation_experiment(self):

        tensors = {}

        self.snapshots.clear()

        with torch.cuda.device(
            self.device
        ), torch.no_grad():

            gc.collect()

            torch.cuda.empty_cache()

            torch.cuda.synchronize(
                self.device
            )

            self.check_memory_budget()

            torch.cuda.reset_peak_memory_stats(
                self.device
            )

            self.start_time = time.perf_counter()

            try:

                self.capture_snapshot(
                    "baseline"
                )

                tensors["a"] = self.allocate_tensor(
                    32
                )

                self.capture_snapshot(
                    "allocate_a_32_mib"
                )

                tensors["b"] = self.allocate_tensor(
                    64
                )

                self.capture_snapshot(
                    "allocate_b_64_mib"
                )

                tensors["c"] = self.allocate_tensor(
                    96
                )

                self.capture_snapshot(
                    "allocate_c_96_mib"
                )

                tensors["d"] = self.allocate_tensor(
                    128
                )

                self.capture_snapshot(
                    "allocate_d_128_mib"
                )

                # Release selected allocations
                # while retaining others.

                del tensors["b"]

                gc.collect()

                self.capture_snapshot(
                    "release_b_64_mib"
                )

                del tensors["d"]

                gc.collect()

                self.capture_snapshot(
                    "release_d_128_mib"
                )

                # Request differently sized blocks
                # to investigate allocator reuse.

                tensors["e"] = self.allocate_tensor(
                    48
                )

                self.capture_snapshot(
                    "allocate_e_48_mib"
                )

                tensors["f"] = self.allocate_tensor(
                    80
                )

                self.capture_snapshot(
                    "allocate_f_80_mib"
                )

                tensors["g"] = self.allocate_tensor(
                    24
                )

                self.capture_snapshot(
                    "allocate_g_24_mib"
                )

                # Empty the unused allocator cache
                # while some tensors remain alive.

                torch.cuda.empty_cache()

                self.capture_snapshot(
                    "empty_cache_live_tensors"
                )

                # Release every live tensor.

                tensors.clear()

                gc.collect()

                self.capture_snapshot(
                    "release_all_tensors"
                )

                torch.cuda.empty_cache()

                self.capture_snapshot(
                    "final_empty_cache"
                )

            finally:

                tensors.clear()

                gc.collect()

                torch.cuda.synchronize(
                    self.device
                )

                torch.cuda.empty_cache()

        return pd.DataFrame(
            self.snapshots
        )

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
    # Visualization utilities
    # -----------------------------------------

    def configure_stage_axis(self, axis):

        frame = self.snapshot_metrics

        axis.set_xticks(
            frame["step"]
        )

        axis.set_xticklabels(

            frame["stage"],

            rotation=45,

            ha="right",

            fontsize=8,
        )

        axis.grid(
            axis="y",
            alpha=0.25,
        )

    @staticmethod
    def draw_unavailable(axis, title):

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

    def draw_allocation_lifecycle(self, axis):

        frame = self.snapshot_metrics

        axis.plot(

            frame["step"],

            frame["allocated_mib"],

            marker="o",

            label="Allocated",

            color="#2563EB",
        )

        axis.plot(

            frame["step"],

            frame["reserved_mib"],

            marker="s",

            label="Reserved",

            color="#EA580C",
        )

        axis.fill_between(

            frame["step"],

            frame["allocated_mib"],

            frame["reserved_mib"],

            color="#EA580C",

            alpha=0.12,

            label="Reserved-unallocated gap",
        )

        axis.set_title(

            "GPU Memory Allocation Lifecycle",

            fontweight="bold",
        )

        axis.set_ylabel("Memory (MiB)")

        axis.legend()

        self.configure_stage_axis(axis)

    def draw_peak_memory(self, axis):

        frame = self.snapshot_metrics

        axis.plot(

            frame["step"],

            frame["peak_allocated_mib"],

            marker="o",

            label="Peak allocated",

            color="#2563EB",
        )

        axis.plot(

            frame["step"],

            frame["peak_reserved_mib"],

            marker="s",

            label="Peak reserved",

            color="#9333EA",
        )

        axis.set_title(

            "Peak GPU Memory Consumption",

            fontweight="bold",
        )

        axis.set_ylabel("Memory (MiB)")

        axis.legend()

        self.configure_stage_axis(axis)

    def draw_reserved_gap(self, axis):

        frame = self.snapshot_metrics

        axis.bar(

            frame["step"],

            frame["reserved_unallocated_mib"],

            color="#0891B2",
        )

        axis.set_title(

            "Reserved but Unallocated Memory",

            fontweight="bold",
        )

        axis.set_ylabel("Memory (MiB)")

        self.configure_stage_axis(axis)

    def draw_inactive_splits(self, axis):

        frame = self.snapshot_metrics

        values = pd.to_numeric(

            frame["inactive_split_mib"],

            errors="coerce",
        )

        if (
            self.allocator_backend != "native"
            or values.dropna().empty
        ):

            self.draw_unavailable(

                axis,

                "Inactive Split Memory",
            )

            return

        axis.bar(

            frame["step"],

            values,

            color="#DC2626",

            alpha=0.75,
        )

        axis.set_title(

            "Inactive Split Memory Indicator",

            fontweight="bold",
        )

        axis.set_ylabel("Memory (MiB)")

        self.configure_stage_axis(axis)

    def draw_device_memory(self, axis):

        frame = self.snapshot_metrics

        axis.plot(

            frame["step"],

            frame["device_free_mib"],

            marker="o",

            color="#16A34A",

            label="Free device memory",
        )

        axis.axhline(

            self.min_free_vram_mib,

            color="#DC2626",

            linestyle="--",

            label="Safety threshold",
        )

        axis.set_title(

            "Available Device VRAM",

            fontweight="bold",
        )

        axis.set_ylabel("Memory (MiB)")

        axis.legend()

        self.configure_stage_axis(axis)

    def draw_trace_memory(self, axis):

        frame = self.memory_events[

            self.memory_events["device_type"]
            == "cuda"
        ]

        plotted = False

        for device_id, group in frame.groupby(
            "device_id"
        ):

            allocated = group.dropna(
                subset=["total_allocated_mib"]
            )

            reserved = group.dropna(
                subset=["total_reserved_mib"]
            )

            if not allocated.empty:

                axis.step(

                    allocated["relative_time_ms"],

                    allocated["total_allocated_mib"],

                    where="post",

                    label=f"GPU {device_id} allocated",
                )

                plotted = True

            if not reserved.empty:

                axis.step(

                    reserved["relative_time_ms"],

                    reserved["total_reserved_mib"],

                    where="post",

                    linestyle="--",

                    label=f"GPU {device_id} reserved",
                )

                plotted = True

        if not plotted:

            self.draw_unavailable(

                axis,

                "Profiler Trace Memory Timeline",
            )

            return

        axis.set_title(

            "Profiler Trace Memory Timeline",

            fontweight="bold",
        )

        axis.set_xlabel("Relative trace time (ms)")

        axis.set_ylabel("Memory (MiB)")

        axis.legend()

        axis.grid(alpha=0.25)

    def draw_allocation_sizes(self, axis):

        frame = self.memory_events[

            (
                self.memory_events["device_type"]
                == "cuda"
            )

            & (
                self.memory_events["size_bytes"]
                > 0
            )
        ]

        if frame.empty:

            self.draw_unavailable(

                axis,

                "CUDA Allocation Size Distribution",
            )

            return

        axis.hist(

            frame["size_mib"],

            bins=min(30, max(1, len(frame))),

            color="#9333EA",

            edgecolor="white",
        )

        axis.set_title(

            "CUDA Allocation Size Distribution",

            fontweight="bold",
        )

        axis.set_xlabel("Allocation size (MiB)")

        axis.set_ylabel("Event count")

        axis.grid(
            axis="y",
            alpha=0.25,
        )

    def generate_plots(self):

        specifications = [

            (
                self.draw_allocation_lifecycle,
                "01_allocation_lifecycle.png",
            ),

            (
                self.draw_peak_memory,
                "02_peak_memory.png",
            ),

            (
                self.draw_reserved_gap,
                "03_reserved_unallocated.png",
            ),

            (
                self.draw_inactive_splits,
                "04_inactive_split_memory.png",
            ),

            (
                self.draw_device_memory,
                "05_available_vram.png",
            ),

            (
                self.draw_trace_memory,
                "06_trace_memory_timeline.png",
            ),

            (
                self.draw_allocation_sizes,
                "07_allocation_size_distribution.png",
            ),
        ]

        for draw_function, filename in specifications:

            figure, axis = plt.subplots(
                figsize=(14, 7)
            )

            draw_function(axis)

            figure.tight_layout()

            self.save_figure(
                figure,
                filename,
            )

        figure, axes = plt.subplots(

            4,

            2,

            figsize=(24, 23),
        )

        figure.suptitle(

            "TITAN - Advanced GPU Memory Profiling",

            fontsize=22,

            fontweight="bold",
        )

        for axis, specification in zip(

            axes.flat,

            specifications,
        ):

            draw_function, _ = specification

            draw_function(axis)

        axes.flat[-1].set_axis_off()

        figure.tight_layout(
            rect=(0, 0, 1, 0.96)
        )

        self.save_figure(

            figure,

            "memory_analysis_dashboard.png",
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

        frame = self.snapshot_metrics

        baseline = frame.iloc[0]

        final = frame.iloc[-1]

        before_cache_clear = frame.loc[

            frame["stage"]
            == "release_all_tensors"

        ].iloc[0]

        if self.memory_events.empty:

            self.warnings.append(

                "No memory events were found "
                "in the existing profiler trace."
            )

        elif not (
            self.memory_events["device_type"]
            == "cuda"
        ).any():

            self.warnings.append(

                "No CUDA memory events were "
                "found in the source trace."
            )

        if self.allocator_backend != "native":

            self.warnings.append(

                "Non-native CUDA allocator detected. "
                "Inactive split and other allocator "
                "statistics may not be meaningful."
            )

        allocation_retries = None

        if (
            pd.notna(baseline["allocation_retries"])
            and pd.notna(final["allocation_retries"])
        ):

            allocation_retries = int(

                final["allocation_retries"]

                - baseline["allocation_retries"]
            )

        oom_count = None

        if (
            pd.notna(baseline["oom_count"])
            and pd.notna(final["oom_count"])
        ):

            oom_count = int(

                final["oom_count"]

                - baseline["oom_count"]
            )

        if allocation_retries:

            self.warnings.append(

                "Allocator retries occurred "
                "during the experiment."
            )

        if oom_count:

            self.warnings.append(

                "Out-of-memory events were "
                "recorded during the experiment."
            )

        remaining_allocation = float(

            final["allocated_mib"]

            - baseline["allocated_mib"]
        )

        if abs(remaining_allocation) > 1:

            self.warnings.append(

                "Final allocated memory differs "
                "from the initial baseline. "
                "Further investigation is required."
            )

        minimum_free = float(

            frame["device_free_mib"].min()
        )

        if minimum_free < self.min_free_vram_mib:

            self.warnings.append(

                "Available VRAM fell below "
                "the configured safety threshold."
            )

        inactive_values = pd.to_numeric(

            frame["inactive_split_mib"],

            errors="coerce",
        ).dropna()

        peak_inactive_split = (

            float(inactive_values.max())

            if (
                self.allocator_backend == "native"
                and not inactive_values.empty
            )

            else None
        )

        properties = (
            torch.cuda.get_device_properties(
                self.device
            )
        )

        summary_path = (

            self.output_dir

            / "memory_analysis_summary.json"
        )

        summary = {

            "status": "completed",

            "trace_path":
                str(self.trace_path),

            "device_information": {

                "device": str(self.device),

                "gpu_name": properties.name,

                "total_vram_mib":

                    properties.total_memory / MIB,

                "allocator_backend":
                    self.allocator_backend,
            },

            "configuration": {

                "precision": "float32",

                "min_free_vram_mib":
                    self.min_free_vram_mib,
            },

            "trace_memory_event_count":
                len(self.memory_events),

            "trace_memory_metrics":

                self.records(
                    self.trace_metrics
                ),

            "allocation_experiment": {

                "snapshot_count":
                    len(frame),

                "baseline_allocated_mib":

                    float(
                        baseline["allocated_mib"]
                    ),

                "baseline_reserved_mib":

                    float(
                        baseline["reserved_mib"]
                    ),

                "peak_allocated_mib":

                    float(
                        frame["peak_allocated_mib"].max()
                    ),

                "peak_reserved_mib":

                    float(
                        frame["peak_reserved_mib"].max()
                    ),

                "maximum_reserved_gap_mib":

                    float(
                        frame[
                            "reserved_unallocated_mib"
                        ].max()
                    ),

                "peak_inactive_split_mib":
                    peak_inactive_split,

                "minimum_free_vram_mib":
                    minimum_free,

                "allocation_retries":
                    allocation_retries,

                "oom_count":
                    oom_count,

                "final_allocated_mib":

                    float(
                        final["allocated_mib"]
                    ),

                "final_reserved_mib":

                    float(
                        final["reserved_mib"]
                    ),

                "final_allocated_change_mib":
                    remaining_allocation,

                "reserved_memory_released_mib":

                    float(

                        before_cache_clear["reserved_mib"]

                        - final["reserved_mib"]
                    ),
            },

            "warnings":
                list(self.warnings),

            "generated_files":

                self.generated_files

                + [str(summary_path)],

            "notes": [

                "PyTorch allocated and reserved "
                "memory are different metrics.",

                "Reserved but unallocated memory "
                "is not necessarily fragmentation.",

                "Inactive split memory is a limited "
                "allocator fragmentation indicator.",

                "Allocation volume is cumulative "
                "and is not peak memory consumption.",

                "Trace memory events may represent "
                "only part of the allocation lifecycle.",

                "Device-wide memory usage includes "
                "non-PyTorch allocations and other "
                "processes.",

                "empty_cache releases unused cached "
                "blocks, not live tensor allocations.",

                "Peak statistics are reset before "
                "the controlled experiment.",

                "Snapshots synchronize CUDA for "
                "consistent observation boundaries.",

                "The experiment is diagnostic and "
                "not an unbiased performance benchmark.",

                "VRAM safety checks are preallocation "
                "checks, not guarantees against OOM.",

                "The experiment does not intentionally "
                "exhaust GPU memory.",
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

        print(
            "TITAN - ADVANCED GPU MEMORY PROFILING"
        )

        print("=" * 70)

        print(
            f"Device: {self.device}"
        )

        print(
            f"Allocator: {self.allocator_backend}"
        )

        print(
            f"Source trace: {self.trace_path.name}"
        )

        self.memory_events = (
            self.extract_memory_events()
        )

        self.trace_metrics = (
            self.aggregate_trace_memory()
        )

        self.snapshot_metrics = (
            self.run_allocation_experiment()
        )

        self.export_csv(

            self.memory_events,

            "trace_memory_events.csv",
        )

        self.export_csv(

            self.trace_metrics,

            "trace_memory_metrics.csv",
        )

        self.export_csv(

            self.snapshot_metrics,

            "allocator_snapshots.csv",
        )

        self.generate_plots()

        summary = self.generate_summary()

        metrics = summary[
            "allocation_experiment"
        ]

        print("\n" + "=" * 70)

        print("GPU MEMORY PROFILING SUMMARY")

        print("=" * 70)

        print(

            f"Snapshots           : "

            f"{metrics['snapshot_count']}"
        )

        print(

            f"Peak allocated      : "

            f"{metrics['peak_allocated_mib']:.2f} MiB"
        )

        print(

            f"Peak reserved       : "

            f"{metrics['peak_reserved_mib']:.2f} MiB"
        )

        print(

            f"Maximum reserved gap: "

            f"{metrics['maximum_reserved_gap_mib']:.2f} MiB"
        )

        print(

            f"Peak inactive split : "

            f"{metrics['peak_inactive_split_mib']}"
        )

        print(

            f"Minimum free VRAM   : "

            f"{metrics['minimum_free_vram_mib']:.2f} MiB"
        )

        print(

            f"Allocation retries  : "

            f"{metrics['allocation_retries']}"
        )

        print(

            f"OOM count           : "

            f"{metrics['oom_count']}"
        )

        print(

            f"Final allocated     : "

            f"{metrics['final_allocated_mib']:.2f} MiB"
        )

        print(

            f"Final reserved      : "

            f"{metrics['final_reserved_mib']:.2f} MiB"
        )

        for warning in self.warnings:

            print(
                f"[WARNING] {warning}"
            )

        print("\nStatus: completed")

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
            "TITAN Advanced GPU Memory Profiling"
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

        "--dpi",

        type=int,

        default=150,
    )

    parser.add_argument(

        "--min-free-vram",

        type=int,

        default=512,
    )

    args = parser.parse_args()

    trace_path = (

        args.trace

        if args.trace is not None

        else discover_latest_trace(
            PROFILING_ROOT
        )
    )

    analyzer = MemoryAnalyzer(

        trace_path=trace_path,

        device=args.device,

        dpi=args.dpi,

        min_free_vram_mib=args.min_free_vram,
    )

    analyzer.run()


if __name__ == "__main__":

    main()
