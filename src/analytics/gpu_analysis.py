
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from matplotlib.ticker import MaxNLocator

if __package__:
    from .experiment_reader import (
        ExperimentReader,
        discover_experiments,
        EXPERIMENT_ROOT,
    )
else:
    from experiment_reader import (
        ExperimentReader,
        discover_experiments,
        EXPERIMENT_ROOT,
    )


PROJECT_ROOT = Path(__file__).resolve().parents[2]

ANALYTICS_ROOT = (
    PROJECT_ROOT / "outputs" / "analytics"
)

TELEMETRY_COLUMNS = (
    "elapsed_seconds",
    "temperature_c",
    "gpu_utilization_pct",
    "memory_utilization_pct",
    "total_vram_mib",
    "used_vram_mib",
    "free_vram_mib",
    "power_w",
    "power_limit_w",
    "graphics_clock_mhz",
    "memory_clock_mhz",
)

COLORS = {
    "temperature": "#EA580C",
    "utilization": "#9333EA",
    "memory": "#2563EB",
    "free_memory": "#16A34A",
    "power": "#D97706",
    "graphics_clock": "#0891B2",
    "memory_clock": "#7C3AED",
    "training": "#2563EB",
    "validation": "#F97316",
    "threshold": "#DC2626",
}


class GPUAnalyzer:

    def __init__(
        self,
        experiment_dir,
        output_root=ANALYTICS_ROOT,
        dpi=200,
    ):

        self.reader = ExperimentReader(
            experiment_dir
        )

        self.experiment_id = (
            self.reader.experiment_id
        )

        self.config = self.reader.load_config()
        self.metadata = self.reader.load_metadata()
        self.metrics = self.reader.load_metrics()

        self.telemetry = (
            self.reader.load_gpu_telemetry()
        )

        self.model_name = self.config.get(
            "model_name",
            "unknown",
        )

        self.thermal_limit = float(
            self.config.get(
                "thermal_limit_c",
                80,
            )
        )

        self.min_free_vram = float(
            self.config.get(
                "min_free_vram_mib",
                512,
            )
        )

        self.output_dir = (
            Path(output_root)
            / self.experiment_id
            / "gpu_performance"
        )

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.dpi = dpi
        self.generated_files = []
        self.data_warnings = []

        self.epochs = self.metrics[
            "epoch"
        ].to_numpy(dtype=int)

        self.prepare_telemetry()

    def prepare_telemetry(self):

        if self.telemetry.empty:

            self.data_warnings.append(
                "No GPU telemetry samples found."
            )

            return

        if "source_file" not in self.telemetry:

            self.telemetry["source_file"] = (
                "session_1"
            )

        for column in TELEMETRY_COLUMNS:

            if column not in self.telemetry:

                self.telemetry[column] = np.nan

                continue

            self.telemetry[column] = (
                pd.to_numeric(
                    self.telemetry[column],
                    errors="coerce",
                )
            )

            self.telemetry[column] = (
                self.telemetry[column].replace(
                    [np.inf, -np.inf],
                    np.nan,
                )
            )

        nonnegative_columns = (
            "elapsed_seconds",
            "total_vram_mib",
            "used_vram_mib",
            "free_vram_mib",
            "power_w",
            "power_limit_w",
            "graphics_clock_mhz",
            "memory_clock_mhz",
        )

        for column in nonnegative_columns:

            invalid = self.telemetry[column] < 0

            if invalid.any():

                self.data_warnings.append(
                    f"Invalid negative values "
                    f"excluded: {column}"
                )

                self.telemetry.loc[
                    invalid,
                    column,
                ] = np.nan

        for column in (
            "gpu_utilization_pct",
            "memory_utilization_pct",
        ):

            invalid = (
                (self.telemetry[column] < 0)
                | (self.telemetry[column] > 100)
            )

            self.telemetry.loc[
                invalid,
                column,
            ] = np.nan

        self.telemetry = (
            self.telemetry.dropna(
                subset=["elapsed_seconds"]
            )
        )

        self.telemetry = (
            self.telemetry.sort_values(
                [
                    "source_file",
                    "elapsed_seconds",
                ]
            ).drop_duplicates(
                subset=[
                    "source_file",
                    "elapsed_seconds",
                ],
                keep="last",
            ).reset_index(drop=True)
        )

        # Construct a compressed timeline.
        # Time between separate training sessions
        # is intentionally excluded.

        frames = []
        offset = 0.0

        for session_id, (_, frame) in enumerate(
            self.telemetry.groupby(
                "source_file",
                sort=True,
            ),
            start=1,
        ):

            frame = frame.copy()

            elapsed = frame[
                "elapsed_seconds"
            ].to_numpy(dtype=float)

            relative = elapsed - elapsed[0]

            frame["session_id"] = session_id

            frame["analysis_seconds"] = (
                relative + offset
            )

            frames.append(frame)

            offset += float(relative[-1])

        if frames:

            self.telemetry = pd.concat(
                frames,
                ignore_index=True,
            )

        else:

            self.telemetry = pd.DataFrame()

    def telemetry_available(self, column):

        return (
            not self.telemetry.empty
            and column in self.telemetry.columns
            and self.telemetry[column].notna().any()
        )

    def statistics(self, column):

        if not self.telemetry_available(column):
            return None

        values = self.telemetry[
            column
        ].dropna().to_numpy(dtype=float)

        return {
            "samples": int(len(values)),
            "minimum": float(values.min()),
            "maximum": float(values.max()),
            "mean": float(values.mean()),
            "median": float(np.median(values)),
            "p95": float(
                np.percentile(values, 95)
            ),
        }

    def configure_axis(
        self,
        ax,
        title,
        xlabel,
        ylabel,
    ):

        ax.set_title(
            title,
            fontsize=12,
            fontweight="bold",
            pad=12,
        )

        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)

        ax.grid(
            True,
            linestyle="--",
            alpha=0.25,
        )

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    @staticmethod
    def show_unavailable(ax, title):

        ax.set_title(title)

        ax.text(
            0.5,
            0.5,
            "Data not available",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )

        ax.set_axis_off()

        return False

    def plot_telemetry(
        self,
        ax,
        column,
        label,
        color,
    ):

        if not self.telemetry_available(column):
            return False

        first = True

        for _, frame in self.telemetry.groupby(
            "session_id",
            sort=True,
        ):

            ax.plot(
                frame["analysis_seconds"] / 60,
                frame[column],
                color=color,
                linewidth=1.3,
                marker=(
                    "o"
                    if len(frame) == 1
                    else None
                ),
                label=label if first else None,
            )

            first = False

        return True

    def save_figure(self, fig, filename):

        path = self.output_dir / filename

        try:

            fig.savefig(
                path,
                dpi=self.dpi,
                bbox_inches="tight",
                facecolor="white",
            )

        finally:

            plt.close(fig)

        self.generated_files.append(str(path))

        print(f"[SAVED] {filename}")

        return path

    def draw_temperature(self, ax):

        available = self.plot_telemetry(
            ax,
            "temperature_c",
            "GPU temperature",
            COLORS["temperature"],
        )

        if not available:

            return self.show_unavailable(
                ax,
                "GPU Temperature",
            )

        ax.axhline(
            self.thermal_limit,
            color=COLORS["threshold"],
            linestyle="--",
            label=(
                f"Safety limit: "
                f"{self.thermal_limit:g} C"
            ),
        )

        self.configure_axis(
            ax,
            "GPU Temperature",
            "Recorded Session Time (min)",
            "Temperature (C)",
        )

        ax.legend(fontsize=8)

        return True

    def draw_utilization(self, ax):

        gpu = self.plot_telemetry(
            ax,
            "gpu_utilization_pct",
            "GPU utilization",
            COLORS["utilization"],
        )

        memory = self.plot_telemetry(
            ax,
            "memory_utilization_pct",
            "Memory activity",
            COLORS["memory"],
        )

        if not (gpu or memory):

            return self.show_unavailable(
                ax,
                "GPU Utilization",
            )

        self.configure_axis(
            ax,
            "GPU and Memory Utilization",
            "Recorded Session Time (min)",
            "Utilization (%)",
        )

        ax.set_ylim(0, 105)
        ax.legend(fontsize=8)

        return True

    def draw_vram(self, ax):

        used = self.plot_telemetry(
            ax,
            "used_vram_mib",
            "Device VRAM used",
            COLORS["memory"],
        )

        free = self.plot_telemetry(
            ax,
            "free_vram_mib",
            "Device VRAM free",
            COLORS["free_memory"],
        )

        if not (used or free):

            return self.show_unavailable(
                ax,
                "VRAM Consumption",
            )

        self.plot_telemetry(
            ax,
            "total_vram_mib",
            "Total device VRAM",
            "#64748B",
        )

        ax.axhline(
            self.min_free_vram,
            color=COLORS["threshold"],
            linestyle="--",
            label=(
                f"Minimum free VRAM: "
                f"{self.min_free_vram:g} MiB"
            ),
        )

        self.configure_axis(
            ax,
            "Device VRAM Consumption",
            "Recorded Session Time (min)",
            "Memory (MiB)",
        )

        ax.set_ylim(bottom=0)
        ax.legend(fontsize=8)

        return True

    def draw_power(self, ax):

        available = self.plot_telemetry(
            ax,
            "power_w",
            "GPU power",
            COLORS["power"],
        )

        if not available:

            return self.show_unavailable(
                ax,
                "GPU Power Consumption",
            )

        self.plot_telemetry(
            ax,
            "power_limit_w",
            "Reported power limit",
            COLORS["threshold"],
        )

        self.configure_axis(
            ax,
            "GPU Power Consumption",
            "Recorded Session Time (min)",
            "Power (W)",
        )

        ax.set_ylim(bottom=0)
        ax.legend(fontsize=8)

        return True

    def draw_clocks(self, ax):

        graphics = self.plot_telemetry(
            ax,
            "graphics_clock_mhz",
            "Graphics clock",
            COLORS["graphics_clock"],
        )

        memory = self.plot_telemetry(
            ax,
            "memory_clock_mhz",
            "Memory clock",
            COLORS["memory_clock"],
        )

        if not (graphics or memory):

            return self.show_unavailable(
                ax,
                "GPU Clock Frequencies",
            )

        self.configure_axis(
            ax,
            "GPU Clock Frequencies",
            "Recorded Session Time (min)",
            "Frequency (MHz)",
        )

        ax.set_ylim(bottom=0)
        ax.legend(fontsize=8)

        return True

    def draw_throughput(self, ax):

        available = False

        columns = (
            (
                "train_images_per_second",
                "Training",
                COLORS["training"],
            ),
            (
                "val_images_per_second",
                "Validation",
                COLORS["validation"],
            ),
        )

        for column, label, color in columns:

            if column not in self.metrics:
                continue

            values = pd.to_numeric(
                self.metrics[column],
                errors="coerce",
            ).replace(
                [np.inf, -np.inf],
                np.nan,
            )

            values = values.where(values >= 0)

            if not values.notna().any():
                continue

            ax.plot(
                self.epochs,
                values,
                marker="o",
                linewidth=2,
                color=color,
                label=label,
            )

            available = True

        if not available:

            return self.show_unavailable(
                ax,
                "Training Throughput",
            )

        self.configure_axis(
            ax,
            "Training and Validation Throughput",
            "Epoch",
            "Images / Second",
        )

        ax.xaxis.set_major_locator(
            MaxNLocator(integer=True)
        )

        ax.set_xlim(
            self.epochs[0] - 0.5,
            self.epochs[-1] + 0.5,
        )

        ax.set_ylim(bottom=0)
        ax.legend(fontsize=8)

        return True

    def draw_pytorch_memory(self, ax):

        available = False

        columns = (
            (
                "train_peak_vram_mib",
                "Training peak",
                COLORS["training"],
            ),
            (
                "val_peak_vram_mib",
                "Validation peak",
                COLORS["validation"],
            ),
        )

        for column, label, color in columns:

            if column not in self.metrics:
                continue

            values = pd.to_numeric(
                self.metrics[column],
                errors="coerce",
            ).replace(
                [np.inf, -np.inf],
                np.nan,
            )

            values = values.where(values >= 0)

            if not values.notna().any():
                continue

            ax.plot(
                self.epochs,
                values,
                marker="o",
                linewidth=2,
                color=color,
                label=label,
            )

            available = True

        if not available:

            return self.show_unavailable(
                ax,
                "PyTorch Peak Memory",
            )

        self.configure_axis(
            ax,
            "PyTorch Peak Allocated Memory",
            "Epoch",
            "Memory (MiB)",
        )

        ax.xaxis.set_major_locator(
            MaxNLocator(integer=True)
        )

        ax.set_xlim(
            self.epochs[0] - 0.5,
            self.epochs[-1] + 0.5,
        )

        ax.set_ylim(bottom=0)
        ax.legend(fontsize=8)

        return True

    def draw_epoch_duration(self, ax):

        available = False

        columns = (
            (
                "train_seconds",
                "Training",
                COLORS["training"],
            ),
            (
                "val_seconds",
                "Validation",
                COLORS["validation"],
            ),
        )

        for column, label, color in columns:

            if column not in self.metrics:
                continue

            values = pd.to_numeric(
                self.metrics[column],
                errors="coerce",
            ).replace(
                [np.inf, -np.inf],
                np.nan,
            )

            values = values.where(values >= 0)

            if not values.notna().any():
                continue

            ax.plot(
                self.epochs,
                values / 60,
                marker="o",
                linewidth=2,
                color=color,
                label=label,
            )

            available = True

        if not available:

            return self.show_unavailable(
                ax,
                "Epoch Duration",
            )

        self.configure_axis(
            ax,
            "Training and Validation Duration",
            "Epoch",
            "Duration (min)",
        )

        ax.xaxis.set_major_locator(
            MaxNLocator(integer=True)
        )

        ax.set_xlim(
            self.epochs[0] - 0.5,
            self.epochs[-1] + 0.5,
        )

        ax.set_ylim(bottom=0)
        ax.legend(fontsize=8)

        return True

    def estimate_energy(self):

        if not self.telemetry_available(
            "power_w"
        ):
            return None

        total_joules = 0.0
        covered_seconds = 0.0
        excluded_intervals = 0

        for _, frame in self.telemetry.groupby(
            "session_id",
            sort=True,
        ):

            times = frame[
                "elapsed_seconds"
            ].to_numpy(dtype=float)

            power = frame[
                "power_w"
            ].to_numpy(dtype=float)

            if len(times) < 2:
                continue

            intervals = np.diff(times)

            positive = intervals[intervals > 0]

            if not len(positive):
                continue

            # Exclude unusually large sampling gaps.

            typical_interval = float(
                np.median(positive)
            )

            maximum_gap = max(
                typical_interval * 5,
                5.0,
            )

            valid = (
                (intervals > 0)
                & (intervals <= maximum_gap)
                & np.isfinite(power[:-1])
                & np.isfinite(power[1:])
            )

            average_power = (
                power[:-1] + power[1:]
            ) / 2

            total_joules += float(
                np.sum(
                    average_power[valid]
                    * intervals[valid]
                )
            )

            covered_seconds += float(
                intervals[valid].sum()
            )

            excluded_intervals += int(
                np.sum(~valid)
            )

        if covered_seconds <= 0:
            return None

        return {
            "estimated_energy_joules":
                total_joules,

            "estimated_energy_wh":
                total_joules / 3600,

            "estimated_energy_kwh":
                total_joules / 3_600_000,

            "covered_seconds":
                covered_seconds,

            "excluded_intervals":
                excluded_intervals,

            "time_weighted_mean_power_w":
                total_joules / covered_seconds,
        }

    def epoch_performance(self):

        result = {}

        for phase, sample_column, time_column in (
            (
                "training",
                "train_samples",
                "train_seconds",
            ),
            (
                "validation",
                "val_samples",
                "val_seconds",
            ),
        ):

            if not {
                sample_column,
                time_column,
            }.issubset(self.metrics.columns):
                continue

            samples = pd.to_numeric(
                self.metrics[sample_column],
                errors="coerce",
            ).to_numpy(dtype=float)

            seconds = pd.to_numeric(
                self.metrics[time_column],
                errors="coerce",
            ).to_numpy(dtype=float)

            valid = (
                np.isfinite(samples)
                & np.isfinite(seconds)
                & (samples >= 0)
                & (seconds > 0)
            )

            if not valid.any():
                continue

            total_samples = float(
                samples[valid].sum()
            )

            total_seconds = float(
                seconds[valid].sum()
            )

            result[phase] = {
                "processed_samples":
                    int(total_samples),

                "total_seconds":
                    total_seconds,

                "weighted_images_per_second":
                    total_samples / total_seconds,

                "mean_epoch_seconds":
                    float(seconds[valid].mean()),
            }

        return result

    def build_diagnostics(self):

        diagnostics = []

        if self.telemetry.empty:

            diagnostics.append({
                "severity": "warning",
                "message": (
                    "GPU telemetry is unavailable. "
                    "Only epoch metrics can be analyzed."
                ),
            })

            return diagnostics

        temperature = self.statistics(
            "temperature_c"
        )

        if temperature is not None:

            peak = temperature["maximum"]

            diagnostics.append({
                "severity": (
                    "warning"
                    if peak >= self.thermal_limit
                    else "info"
                ),
                "message": (
                    f"Peak sampled temperature: "
                    f"{peak:.2f} C. "
                    f"Configured limit: "
                    f"{self.thermal_limit:g} C."
                ),
            })

        memory = self.statistics(
            "free_vram_mib"
        )

        if memory is not None:

            minimum = memory["minimum"]

            diagnostics.append({
                "severity": (
                    "warning"
                    if minimum < self.min_free_vram
                    else "info"
                ),
                "message": (
                    f"Minimum sampled free VRAM: "
                    f"{minimum:.2f} MiB. "
                    f"Configured minimum: "
                    f"{self.min_free_vram:g} MiB."
                ),
            })

        if self.telemetry_available(
            "gpu_utilization_pct"
        ):

            utilization = self.telemetry[
                "gpu_utilization_pct"
            ].dropna()

            low_utilization = float(
                (utilization < 50).mean() * 100
            )

            diagnostics.append({
                "severity": "info",
                "message": (
                    f"{low_utilization:.2f}% of "
                    "recorded utilization samples "
                    "were below 50%. This may include "
                    "startup, validation, checkpointing "
                    "and idle periods."
                ),
            })

        diagnostics.append({
            "severity": "info",
            "message": (
                "Telemetry alone cannot establish "
                "the exact cause of GPU bottlenecks "
                "or thermal throttling."
            ),
        })

        return diagnostics

    def generate_individual_plots(self):

        plots = (
            (
                self.draw_temperature,
                "01_gpu_temperature.png",
            ),
            (
                self.draw_utilization,
                "02_gpu_utilization.png",
            ),
            (
                self.draw_vram,
                "03_vram_consumption.png",
            ),
            (
                self.draw_power,
                "04_power_consumption.png",
            ),
            (
                self.draw_clocks,
                "05_gpu_clocks.png",
            ),
            (
                self.draw_throughput,
                "06_training_throughput.png",
            ),
            (
                self.draw_pytorch_memory,
                "07_pytorch_peak_memory.png",
            ),
            (
                self.draw_epoch_duration,
                "08_epoch_duration.png",
            ),
        )

        for draw_function, filename in plots:

            fig, ax = plt.subplots(
                figsize=(11, 5),
            )

            try:

                available = draw_function(ax)

                if not available:

                    print(
                        f"[SKIPPED] {filename}: "
                        "data unavailable"
                    )

                    continue

                fig.suptitle(
                    self.model_name,
                    fontsize=14,
                    fontweight="bold",
                )

                fig.tight_layout()

                self.save_figure(
                    fig,
                    filename,
                )

            finally:

                plt.close(fig)

    def generate_dashboard(self):

        fig, axes = plt.subplots(
            nrows=4,
            ncols=2,
            figsize=(17, 20),
        )

        try:

            self.draw_temperature(axes[0, 0])
            self.draw_utilization(axes[0, 1])

            self.draw_vram(axes[1, 0])
            self.draw_power(axes[1, 1])

            self.draw_clocks(axes[2, 0])
            self.draw_throughput(axes[2, 1])

            self.draw_pytorch_memory(axes[3, 0])
            self.draw_epoch_duration(axes[3, 1])

            status = self.metadata.get(
                "status",
                "unknown",
            )

            fig.suptitle(
                "TITAN - GPU Performance Dashboard\n"
                f"{self.model_name} | "
                f"{len(self.epochs)} completed epochs | "
                f"Status: {status}",
                fontsize=18,
                fontweight="bold",
            )

            fig.text(
                0.5,
                0.015,
                f"Experiment: {self.experiment_id}",
                ha="center",
                fontsize=9,
            )

            fig.tight_layout(
                rect=(0, 0.035, 1, 0.95)
            )

            return self.save_figure(
                fig,
                "gpu_performance_dashboard.png",
            )

        finally:

            plt.close(fig)

    def generate_summary(self):

        session_count = (
            int(
                self.telemetry[
                    "session_id"
                ].nunique()
            )
            if not self.telemetry.empty
            else 0
        )

        recorded_seconds = 0.0

        if not self.telemetry.empty:

            for _, frame in self.telemetry.groupby(
                "session_id"
            ):

                elapsed = frame[
                    "elapsed_seconds"
                ]

                recorded_seconds += float(
                    elapsed.max() - elapsed.min()
                )

        summary = {
            "experiment_id": self.experiment_id,
            "model_name": self.model_name,

            "status": self.metadata.get(
                "status",
                "unknown",
            ),

            "completed_epochs": len(self.epochs),

            "telemetry_samples":
                len(self.telemetry),

            "telemetry_sessions":
                session_count,

            "recorded_session_span_seconds":
                recorded_seconds,

            "safety_thresholds": {
                "thermal_limit_c":
                    self.thermal_limit,

                "min_free_vram_mib":
                    self.min_free_vram,
            },

            "hardware_statistics": {
                column: self.statistics(column)
                for column in TELEMETRY_COLUMNS
                if column != "elapsed_seconds"
            },

            "energy_analysis":
                self.estimate_energy(),

            "epoch_performance":
                self.epoch_performance(),

            "diagnostics":
                self.build_diagnostics(),

            "data_warnings":
                self.data_warnings,

            "generated_plots":
                len(self.generated_files),

            "generated_files":
                self.generated_files,

            "notes": [
                "Device VRAM usage includes memory "
                "outside PyTorch allocations.",

                "Memory utilization percentage "
                "represents memory activity, not "
                "percentage of VRAM capacity used.",

                "Telemetry statistics describe "
                "recorded samples, not every instant.",

                "Energy is estimated from sampled "
                "GPU power using trapezoidal "
                "integration within each session.",

                "Energy does not include total "
                "system electricity consumption.",

                "Telemetry may include incomplete "
                "epochs and non-training activity.",

                "Epoch performance includes only "
                "completed and recorded epochs.",

                "Time between separate sessions "
                "is excluded from the timeline.",
            ],
        }

        path = (
            self.output_dir
            / "gpu_performance_summary.json"
        )

        with path.open(
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                summary,
                file,
                indent=4,
                allow_nan=False,
            )

        print(f"[SAVED] {path.name}")

        return summary

    def run(self):

        self.generated_files.clear()

        print("\n" + "=" * 65)
        print("TITAN - GPU PERFORMANCE ANALYTICS")
        print("=" * 65)

        print(
            f"Experiment : {self.experiment_id}"
        )

        print(
            f"Model      : {self.model_name}"
        )

        print(
            f"Epochs     : {len(self.epochs)}"
        )

        print(
            f"GPU samples: {len(self.telemetry)}"
        )

        print("\nGenerating GPU performance plots...\n")

        self.generate_individual_plots()
        self.generate_dashboard()

        summary = self.generate_summary()

        print("\n" + "=" * 65)
        print("GPU PERFORMANCE SUMMARY")
        print("=" * 65)

        print(
            f"Telemetry sessions: "
            f"{summary['telemetry_sessions']}"
        )

        for column, stats in (
            summary["hardware_statistics"].items()
        ):

            if stats is None:
                continue

            print(
                f"{column:<25} "
                f"Mean: {stats['mean']:.2f} | "
                f"Peak: {stats['maximum']:.2f}"
            )

        energy = summary["energy_analysis"]

        if energy is not None:

            print(
                "\nEstimated GPU energy: "
                f"{energy['estimated_energy_wh']:.4f} Wh"
            )

        print("\nDiagnostics:")

        for item in summary["diagnostics"]:

            print(
                f"[{item['severity'].upper()}] "
                f"{item['message']}"
            )

        for warning in self.data_warnings:

            print(f"[DATA WARNING] {warning}")

        print("\n" + "=" * 65)
        print("GPU PERFORMANCE ANALYSIS COMPLETED")
        print("=" * 65)

        print(
            f"Generated plots: "
            f"{summary['generated_plots']}"
        )

        print(
            f"Output directory:\n"
            f"{self.output_dir}"
        )

        return summary


def main():

    parser = argparse.ArgumentParser(
        description=(
            "TITAN GPU Performance Analysis"
        )
    )

    parser.add_argument(
        "--experiment",
        type=str,
        default=None,
    )

    parser.add_argument(
        "--root",
        type=Path,
        default=EXPERIMENT_ROOT,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=ANALYTICS_ROOT,
    )

    parser.add_argument(
        "--dpi",
        type=int,
        default=200,
    )

    args = parser.parse_args()

    if args.dpi <= 0:

        parser.error(
            "--dpi must be positive."
        )

    if args.experiment:

        if (
            Path(args.experiment).name
            != args.experiment
            or args.experiment in (".", "..")
        ):

            parser.error(
                "Invalid experiment ID."
            )

        experiment_dir = (
            args.root / args.experiment
        )

    else:

        experiments = discover_experiments(
            args.root
        )

        if not experiments:

            print(
                "No experiments with completed "
                "epoch metrics found."
            )

            return

        experiment_dir = experiments[0]

    analyzer = GPUAnalyzer(
        experiment_dir=experiment_dir,
        output_root=args.output,
        dpi=args.dpi,
    )

    analyzer.run()


if __name__ == "__main__":
    main()
