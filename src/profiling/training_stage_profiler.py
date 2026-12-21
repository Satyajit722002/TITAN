
from __future__ import annotations

import argparse
import gc
import json
import subprocess
import sys
import time

from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import torch
import torch.nn as nn

from torch.profiler import record_function


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODELS_ROOT = PROJECT_ROOT / "src" / "models"

for directory in (PROJECT_ROOT, MODELS_ROOT):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))


from src.models.model_registry import build_model

from src.profiling.profiler import (
    TitanProfiler,
    ProfilerConfig,
)


PROFILING_ROOT = PROJECT_ROOT / "outputs" / "profiling"

STAGE_ROOT = PROFILING_ROOT / "training_stage_analysis"

MIB = 1024 ** 2

SUPPORTED_MODELS = (
    "convnext_tiny",
    "convnext_small",
    "swin_tiny",
    "swin_small",
)

STAGES = (
    "gradient_reset",
    "forward",
    "loss",
    "backward",
    "optimizer",
)


class TrainingStageProfiler:

    def __init__(
        self,
        model_name="convnext_tiny",
        batch_size=4,
        device="cuda:0",
        warmup=3,
        iterations=5,
        thermal_limit=80,
        min_free_vram=512,
        dpi=150,
    ):

        self.model_name = model_name
        self.batch_size = batch_size
        self.device = torch.device(device)

        self.warmup = warmup
        self.iterations = iterations

        self.thermal_limit = thermal_limit
        self.min_free_vram = min_free_vram

        self.dpi = dpi

        self.validate_configuration()

        timestamp = datetime.now(
            timezone.utc
        ).strftime("%Y%m%dT%H%M%S_%fZ")

        self.output_dir = (
            STAGE_ROOT
            / model_name
            / timestamp
        )

        self.output_dir.mkdir(
            parents=True,
            exist_ok=False,
        )

        self.model = None
        self.optimizer = None
        self.criterion = None

        self.images = None
        self.labels = None

        self.stage_records = []
        self.iteration_records = []
        self.telemetry_records = []

        self.generated_files = []
        self.warnings = []

        self.trace_directory = None
        self.parameter_count = 0

        self.stage_metrics = None
        self.iteration_metrics = None

    # -----------------------------------------
    # Configuration validation
    # -----------------------------------------

    def validate_configuration(self):

        if self.model_name not in SUPPORTED_MODELS:
            raise ValueError(
                f"Unsupported model: {self.model_name}"
            )

        if self.device.type != "cuda":
            raise ValueError(
                "CUDA device required."
            )

        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is unavailable."
            )

        if self.device.index is None:
            self.device = torch.device(
                f"cuda:{torch.cuda.current_device()}"
            )

        if self.device.index >= torch.cuda.device_count():
            raise ValueError(
                "Invalid CUDA device index."
            )

        if not 1 <= self.batch_size <= 8:
            raise ValueError(
                "Batch size must be between 1 and 8."
            )

        if not 1 <= self.warmup <= 5:
            raise ValueError(
                "Warmup must be between 1 and 5."
            )

        if not 3 <= self.iterations <= 10:
            raise ValueError(
                "Iterations must be between 3 and 10."
            )

        if not 50 <= self.thermal_limit <= 85:
            raise ValueError(
                "Invalid thermal limit."
            )

        if self.min_free_vram < 512:
            raise ValueError(
                "Minimum free VRAM must be "
                "at least 512 MiB."
            )

        if self.dpi < 1:
            raise ValueError(
                "DPI must be positive."
            )

    # -----------------------------------------
    # GPU safety and telemetry
    # -----------------------------------------

    def synchronize(self):

        torch.cuda.synchronize(
            self.device
        )

    def check_gpu_safety(self, stage):

        free_bytes, total_bytes = (
            torch.cuda.mem_get_info(
                self.device
            )
        )

        free_mib = free_bytes / MIB

        if free_mib < self.min_free_vram:

            raise RuntimeError(

                f"GPU memory safety threshold "
                f"reached during {stage}. "

                f"Free VRAM: {free_mib:.2f} MiB"
            )

        properties = torch.cuda.get_device_properties(
            self.device
        )

        gpu_uuid = getattr(properties, "uuid", None)

        if gpu_uuid:
            selector = str(gpu_uuid)

            if not selector.startswith("GPU-"):
                selector = f"GPU-{selector}"
        else:
            selector = str(self.device.index)

        command = [

            "nvidia-smi",

            f"--id={selector}",

            "--query-gpu="
            "temperature.gpu,"
            "utilization.gpu,"
            "power.draw",

            "--format=csv,noheader,nounits",
        ]

        try:

            result = subprocess.run(

                command,

                capture_output=True,

                text=True,

                timeout=5,

                check=True,
            )

            values = [
                value.strip()
                for value in
                result.stdout.strip().split(",")
            ]

            if len(values) != 3:
                raise ValueError(
                    "Unexpected telemetry format."
                )

            temperature = float(values[0])

            def optional_float(value):

                try:
                    return float(value)
                except ValueError:
                    return None

            utilization = optional_float(
                values[1]
            )

            power = optional_float(
                values[2]
            )

        except (
            OSError,
            subprocess.SubprocessError,
            ValueError,
        ) as error:

            raise RuntimeError(
                "Unable to verify GPU temperature. "
                "Profiling stopped for safety."
            ) from error

        self.telemetry_records.append({

            "stage": stage,

            "timestamp": datetime.now(
                timezone.utc
            ).isoformat(),

            "temperature_c": temperature,

            "gpu_utilization_pct": utilization,

            "power_w": power,

            "free_vram_mib": free_mib,

            "total_vram_mib":
                total_bytes / MIB,
        })

        if temperature >= self.thermal_limit:

            raise RuntimeError(

                f"Thermal safety threshold reached: "

                f"{temperature:.1f} C"
            )

    # -----------------------------------------
    # Model and workload initialization
    # -----------------------------------------

    def prepare_workload(self):

        torch.manual_seed(42)

        torch.cuda.manual_seed_all(42)

        self.check_gpu_safety(
            "preflight"
        )

        self.model = build_model(

            model_name=self.model_name,

            num_classes=100,

            image_size=32,

            drop_path_rate=0.1,

            device=str(self.device),
        )

        self.model.train()

        self.parameter_count = sum(

            parameter.numel()

            for parameter in
            self.model.parameters()
        )

        self.optimizer = torch.optim.AdamW(

            self.model.parameters(),

            lr=0.0001,

            weight_decay=0.05,

            foreach=False,

            fused=False,
        )

        self.criterion = nn.CrossEntropyLoss(

            label_smoothing=0.1
        )

        self.images = torch.randn(

            self.batch_size,

            3,

            32,

            32,

            device=self.device,

            dtype=torch.float32,
        )

        self.labels = torch.randint(

            low=0,

            high=100,

            size=(self.batch_size,),

            device=self.device,

            dtype=torch.long,
        )

        self.synchronize()

        self.check_gpu_safety(
            "model_initialized"
        )

        print(
            f"Model parameters: "
            f"{self.parameter_count:,}"
        )

    # -----------------------------------------
    # Memory measurement
    # -----------------------------------------

    def memory_snapshot(self):

        return {

            "allocated_mib":

                torch.cuda.memory_allocated(
                    self.device
                ) / MIB,

            "reserved_mib":

                torch.cuda.memory_reserved(
                    self.device
                ) / MIB,

            "peak_allocated_mib":

                torch.cuda.max_memory_allocated(
                    self.device
                ) / MIB,

            "peak_reserved_mib":

                torch.cuda.max_memory_reserved(
                    self.device
                ) / MIB,
        }

    @staticmethod
    def tensor_bytes(tensor):

        return (
            tensor.numel()
            * tensor.element_size()
        )

    def persistent_memory(self):

        parameter_bytes = sum(

            self.tensor_bytes(parameter)

            for parameter in
            self.model.parameters()
        )

        gradient_bytes = sum(

            self.tensor_bytes(parameter.grad)

            for parameter in
            self.model.parameters()

            if parameter.grad is not None
        )

        buffer_bytes = sum(

            self.tensor_bytes(buffer)

            for buffer in
            self.model.buffers()
        )

        optimizer_gpu_bytes = 0
        optimizer_cpu_bytes = 0

        for state in self.optimizer.state.values():

            for value in state.values():

                if not torch.is_tensor(value):
                    continue

                if value.is_cuda:

                    optimizer_gpu_bytes += (
                        self.tensor_bytes(value)
                    )

                else:

                    optimizer_cpu_bytes += (
                        self.tensor_bytes(value)
                    )

        return {

            "parameters_mib":
                parameter_bytes / MIB,

            "gradients_mib":
                gradient_bytes / MIB,

            "model_buffers_mib":
                buffer_bytes / MIB,

            "optimizer_gpu_state_mib":
                optimizer_gpu_bytes / MIB,

            "optimizer_cpu_state_mib":
                optimizer_cpu_bytes / MIB,

            "persistent_gpu_tensor_payload_mib":

                (
                    parameter_bytes
                    + gradient_bytes
                    + buffer_bytes
                    + optimizer_gpu_bytes
                ) / MIB,
        }

    # -----------------------------------------
    # Uninstrumented training iteration
    # -----------------------------------------

    def training_iteration(self):

        with record_function(
            "TITAN::gradient_reset"
        ):

            self.optimizer.zero_grad(
                set_to_none=True
            )

        with record_function(
            "TITAN::forward"
        ):

            logits = self.model(
                self.images
            )

        with record_function(
            "TITAN::loss"
        ):

            loss = self.criterion(

                logits,

                self.labels,
            )

        with record_function(
            "TITAN::backward"
        ):

            loss.backward()

        with record_function(
            "TITAN::optimizer"
        ):

            self.optimizer.step()

        return loss.detach()

    # -----------------------------------------
    # Warmup
    # -----------------------------------------

    def run_warmup(self):

        for index in range(self.warmup):

            loss = self.training_iteration()

            self.synchronize()

            if not torch.isfinite(loss).item():

                raise RuntimeError(
                    "Non-finite warmup loss."
                )

            self.check_gpu_safety(
                f"warmup_{index + 1}"
            )

            print(

                f"[WARMUP] "

                f"{index + 1}/{self.warmup} "

                f"| Loss: {loss.item():.6f}"
            )

    # -----------------------------------------
    # End-to-end training measurements
    # -----------------------------------------

    def benchmark_iterations(self):

        start_event = torch.cuda.Event(
            enable_timing=True
        )

        end_event = torch.cuda.Event(
            enable_timing=True
        )

        start_event.record()
        end_event.record()

        self.synchronize()

        for iteration in range(
            1,
            self.iterations + 1,
        ):

            self.optimizer.zero_grad(
                set_to_none=True
            )

            self.synchronize()

            torch.cuda.reset_peak_memory_stats(
                self.device
            )

            start_event.record()

            wall_start = time.perf_counter()

            loss = self.training_iteration()

            end_event.record()

            self.synchronize()

            wall_ms = (

                time.perf_counter()
                - wall_start

            ) * 1000

            event_ms = (
                start_event.elapsed_time(
                    end_event
                )
            )

            loss_value = float(
                loss.item()
            )

            if not torch.isfinite(loss).item():

                raise RuntimeError(
                    "Non-finite training loss."
                )

            memory = self.memory_snapshot()

            self.iteration_records.append({

                "iteration": iteration,

                "wall_time_ms": wall_ms,

                "cuda_event_span_ms": event_ms,

                "images_per_second":

                    self.batch_size
                    / (wall_ms / 1000),

                "loss": loss_value,

                **memory,
            })

            self.check_gpu_safety(
                f"benchmark_{iteration}"
            )

            print(

                f"[BENCHMARK] "

                f"{iteration}/{self.iterations} "

                f"| Wall: {wall_ms:.3f} ms "

                f"| Peak: "

                f"{memory['peak_allocated_mib']:.2f} MiB"
            )

    # -----------------------------------------
    # Individual stage measurement
    # -----------------------------------------

    def measure_stage(
        self,
        stage,
        operation,
        iteration,
    ):

        self.synchronize()

        start_event = torch.cuda.Event(
            enable_timing=True
        )

        end_event = torch.cuda.Event(
            enable_timing=True
        )

        start_event.record()
        end_event.record()

        self.synchronize()

        before = self.memory_snapshot()

        torch.cuda.reset_peak_memory_stats(
            self.device
        )

        start_event.record()

        wall_start = time.perf_counter()

        with record_function(
            f"TITAN::{stage}"
        ):

            result = operation()

        end_event.record()

        self.synchronize()

        wall_ms = (

            time.perf_counter()
            - wall_start

        ) * 1000

        event_ms = (
            start_event.elapsed_time(
                end_event
            )
        )

        after = self.memory_snapshot()

        self.stage_records.append({

            "iteration": iteration,

            "stage": stage,

            "wall_time_ms": wall_ms,

            "cuda_event_span_ms": event_ms,

            "allocated_before_mib":
                before["allocated_mib"],

            "allocated_after_mib":
                after["allocated_mib"],

            "reserved_before_mib":
                before["reserved_mib"],

            "reserved_after_mib":
                after["reserved_mib"],

            "allocated_change_mib":

                after["allocated_mib"]
                - before["allocated_mib"],

            "peak_allocated_mib":
                after["peak_allocated_mib"],

            "peak_reserved_mib":
                after["peak_reserved_mib"],

            "incremental_peak_mib":

                max(

                    0.0,

                    after["peak_allocated_mib"]
                    - before["allocated_mib"],
                ),
        })

        return result

    def profile_training_stages(self):

        for iteration in range(
            1,
            self.iterations + 1,
        ):

            self.measure_stage(

                "gradient_reset",

                lambda: self.optimizer.zero_grad(
                    set_to_none=True
                ),

                iteration,
            )

            logits = self.measure_stage(

                "forward",

                lambda: self.model(
                    self.images
                ),

                iteration,
            )

            loss = self.measure_stage(

                "loss",

                lambda: self.criterion(

                    logits,

                    self.labels,
                ),

                iteration,
            )

            self.measure_stage(

                "backward",

                loss.backward,

                iteration,
            )

            self.measure_stage(

                "optimizer",

                self.optimizer.step,

                iteration,
            )

            if not torch.isfinite(loss).item():

                raise RuntimeError(
                    "Non-finite stage profiling loss."
                )

            del logits
            del loss

            self.check_gpu_safety(
                f"stage_profile_{iteration}"
            )

            print(

                f"[STAGE PROFILE] "

                f"{iteration}/{self.iterations} "
                "completed"
            )

    # -----------------------------------------
    # Native PyTorch trace collection
    # -----------------------------------------

    def collect_native_trace(self):

        config = ProfilerConfig(

            device=str(self.device),

            wait_steps=1,

            warmup_steps=1,

            active_steps=2,

            repeat=1,

            record_shapes=True,

            profile_memory=True,

            with_stack=False,

            with_flops=True,

            row_limit=40,
        )

        profiler = TitanProfiler(

            config=config,

            output_root=(
                self.output_dir
                / "native_traces"
            ),

            experiment_name=self.model_name,
        )

        with profiler:

            for index in range(
                config.total_steps
            ):

                loss = self.training_iteration()

                profiler.step()

                print(

                    f"[NATIVE TRACE] "

                    f"{index + 1}/"
                    f"{config.total_steps}"
                )

        self.synchronize()

        if profiler.status != "completed":

            raise RuntimeError(
                "Native trace did not complete."
            )

        self.trace_directory = (
            profiler.output_dir
        )

        self.check_gpu_safety(
            "native_trace_completed"
        )

    # -----------------------------------------
    # Statistical aggregation
    # -----------------------------------------

    def aggregate_stages(self):

        frame = pd.DataFrame(
            self.stage_records
        )

        result = frame.groupby(

            "stage",

            as_index=False,

        ).agg(

            samples=(
                "wall_time_ms",
                "count",
            ),

            median_wall_ms=(
                "wall_time_ms",
                "median",
            ),

            mean_wall_ms=(
                "wall_time_ms",
                "mean",
            ),

            std_wall_ms=(
                "wall_time_ms",
                "std",
            ),

            median_cuda_event_span_ms=(
                "cuda_event_span_ms",
                "median",
            ),

            maximum_peak_allocated_mib=(
                "peak_allocated_mib",
                "max",
            ),

            maximum_peak_reserved_mib=(
                "peak_reserved_mib",
                "max",
            ),

            median_allocated_change_mib=(
                "allocated_change_mib",
                "median",
            ),

            maximum_incremental_peak_mib=(
                "incremental_peak_mib",
                "max",
            ),
        )

        order = {

            stage: index

            for index, stage in
            enumerate(STAGES)
        }

        result["stage_order"] = (
            result["stage"].map(order)
        )

        result = result.sort_values(

            "stage_order"

        ).drop(

            columns=["stage_order"]

        ).reset_index(drop=True)

        total = result[
            "median_wall_ms"
        ].sum()

        result["isolated_time_share_pct"] = (

            result["median_wall_ms"]
            / total * 100

            if total > 0

            else 0.0
        )

        return result

    def aggregate_iterations(self):

        frame = pd.DataFrame(
            self.iteration_records
        )

        return {

            "iterations": len(frame),

            "median_wall_ms":

                float(
                    frame["wall_time_ms"].median()
                ),

            "mean_wall_ms":

                float(
                    frame["wall_time_ms"].mean()
                ),

            "median_cuda_event_span_ms":

                float(

                    frame[
                        "cuda_event_span_ms"
                    ].median()
                ),

            "median_images_per_second":

                float(

                    frame[
                        "images_per_second"
                    ].median()
                ),

            "peak_allocated_mib":

                float(

                    frame[
                        "peak_allocated_mib"
                    ].max()
                ),

            "peak_reserved_mib":

                float(

                    frame[
                        "peak_reserved_mib"
                    ].max()
                ),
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

    # -----------------------------------------
    # Visualization
    # -----------------------------------------

    def draw_stage_time(self, axis):

        frame = self.stage_metrics

        axis.barh(

            frame["stage"],

            frame["median_wall_ms"],
        )

        axis.set_title(
            "Median Isolated Stage Time"
        )

        axis.set_xlabel("Time (ms)")

        axis.invert_yaxis()

        axis.grid(
            axis="x",
            alpha=0.25,
        )

    def draw_stage_memory(self, axis):

        frame = self.stage_metrics

        axis.barh(

            frame["stage"],

            frame[
                "maximum_peak_allocated_mib"
            ],
        )

        axis.set_title(
            "Peak Allocated Memory by Stage"
        )

        axis.set_xlabel("Memory (MiB)")

        axis.invert_yaxis()

        axis.grid(
            axis="x",
            alpha=0.25,
        )

    def draw_incremental_memory(self, axis):

        frame = self.stage_metrics

        axis.barh(

            frame["stage"],

            frame[
                "maximum_incremental_peak_mib"
            ],
        )

        axis.set_title(
            "Incremental Peak Memory by Stage"
        )

        axis.set_xlabel("Additional memory (MiB)")

        axis.invert_yaxis()

        axis.grid(
            axis="x",
            alpha=0.25,
        )

    def draw_iteration_throughput(self, axis):

        frame = pd.DataFrame(
            self.iteration_records
        )

        axis.plot(

            frame["iteration"],

            frame["images_per_second"],

            marker="o",
        )

        axis.set_title(
            "Synthetic Training Throughput"
        )

        axis.set_xlabel("Iteration")

        axis.set_ylabel("Images per second")

        axis.grid(alpha=0.25)

    def draw_memory_lifecycle(self, axis):

        frame = pd.DataFrame(
            self.stage_records
        )

        frame = frame[
            frame["iteration"] == 1
        ]

        axis.plot(

            frame["stage"],

            frame["allocated_before_mib"],

            marker="o",

            label="Before stage",
        )

        axis.plot(

            frame["stage"],

            frame["allocated_after_mib"],

            marker="s",

            label="After stage",
        )

        axis.plot(

            frame["stage"],

            frame["peak_allocated_mib"],

            marker="^",

            label="Peak during stage",
        )

        axis.set_title(
            "Training Memory Lifecycle"
        )

        axis.set_ylabel("Memory (MiB)")

        axis.tick_params(
            axis="x",
            rotation=25,
        )

        axis.legend()

        axis.grid(alpha=0.25)

    def draw_temperature(self, axis):

        frame = pd.DataFrame(
            self.telemetry_records
        )

        axis.plot(

            range(len(frame)),

            frame["temperature_c"],

            marker="o",
        )

        axis.axhline(

            self.thermal_limit,

            linestyle="--",

            label="Thermal threshold",
        )

        axis.set_title(
            "GPU Temperature at Safety Checks"
        )

        axis.set_xlabel("Telemetry sample")

        axis.set_ylabel("Temperature (C)")

        axis.legend()

        axis.grid(alpha=0.25)

    def generate_plots(self):

        specifications = [

            (
                self.draw_stage_time,
                "01_stage_execution_time.png",
            ),

            (
                self.draw_stage_memory,
                "02_stage_peak_memory.png",
            ),

            (
                self.draw_incremental_memory,
                "03_incremental_memory.png",
            ),

            (
                self.draw_iteration_throughput,
                "04_training_throughput.png",
            ),

            (
                self.draw_memory_lifecycle,
                "05_training_memory_lifecycle.png",
            ),

            (
                self.draw_temperature,
                "06_gpu_temperature.png",
            ),
        ]

        for draw, filename in specifications:

            figure, axis = plt.subplots(
                figsize=(12, 6)
            )

            draw(axis)

            figure.tight_layout()

            self.save_figure(
                figure,
                filename,
            )

        figure, axes = plt.subplots(

            3,

            2,

            figsize=(20, 16),
        )

        figure.suptitle(

            f"TITAN - {self.model_name} "
            "Training Stage Analysis",

            fontsize=20,

            fontweight="bold",
        )

        for axis, specification in zip(

            axes.flat,

            specifications,
        ):

            draw, _ = specification

            draw(axis)

        figure.tight_layout(
            rect=(0, 0, 1, 0.96)
        )

        self.save_figure(

            figure,

            "training_stage_dashboard.png",
        )

    # -----------------------------------------
    # Summary generation
    # -----------------------------------------

    def generate_summary(self, persistent_memory):

        properties = (
            torch.cuda.get_device_properties(
                self.device
            )
        )

        stages = json.loads(

            self.stage_metrics.to_json(
                orient="records"
            )
        )

        slowest = max(

            stages,

            key=lambda row:
                row["median_wall_ms"],
        )

        highest_memory = max(

            stages,

            key=lambda row:
                row["maximum_peak_allocated_mib"],
        )

        summary_path = (

            self.output_dir

            / "training_stage_summary.json"
        )

        summary = {

            "status": "completed",

            "model_name": self.model_name,

            "parameter_count":
                self.parameter_count,

            "configuration": {

                "device": str(self.device),

                "gpu_name": properties.name,

                "batch_size": self.batch_size,

                "image_size": 32,

                "num_classes": 100,

                "precision": "float32",

                "optimizer": "AdamW",

                "warmup": self.warmup,

                "iterations": self.iterations,

                "thermal_limit_c":
                    self.thermal_limit,

                "min_free_vram_mib":
                    self.min_free_vram,
            },

            "persistent_memory":
                persistent_memory,

            "end_to_end_metrics":
                self.iteration_metrics,

            "stage_metrics": stages,

            "slowest_isolated_stage":
                slowest["stage"],

            "highest_peak_memory_stage":
                highest_memory["stage"],

            "maximum_sampled_temperature_c":

                max(

                    row["temperature_c"]

                    for row in
                    self.telemetry_records
                ),

            "minimum_sampled_free_vram_mib":

                min(

                    row["free_vram_mib"]

                    for row in
                    self.telemetry_records
                ),

            "native_trace_directory":
                str(self.trace_directory),

            "warnings": self.warnings,

            "generated_files":

                self.generated_files

                + [str(summary_path)],

            "notes": [

                "Synthetic inputs are used. "
                "No CIFAR-100 samples are loaded.",

                "Model weights are initialized "
                "for this diagnostic experiment.",

                "Existing training checkpoints "
                "are not loaded or modified.",

                "Warmup initializes AdamW states "
                "before measured iterations.",

                "End-to-end timing excludes "
                "data loading and host transfers.",

                "Stage measurements deliberately "
                "synchronize CUDA at boundaries.",

                "Isolated stage times are not "
                "additive estimates of normal "
                "asynchronous training time.",

                "CUDA event spans can include "
                "idle gaps and dispatch overhead.",

                "Persistent memory is logical "
                "tensor payload, not allocator "
                "or total device memory usage.",

                "Native profiler collection is "
                "separate from timing measurements.",

                "Thermal and VRAM checks are "
                "periodic, not continuous guarantees.",

                "Synthetic loss is not a measure "
                "of classification quality.",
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
    # Resource cleanup
    # -----------------------------------------

    def cleanup(self):

        self.optimizer = None
        self.model = None
        self.criterion = None

        self.images = None
        self.labels = None

        gc.collect()

        self.synchronize()

        torch.cuda.empty_cache()

    # -----------------------------------------
    # Central execution
    # -----------------------------------------

    def run(self):

        print("\n" + "=" * 70)

        print(
            "TITAN - TRAINING STAGE PROFILING"
        )

        print("=" * 70)

        print(
            f"Model: {self.model_name}"
        )

        print(
            f"Batch size: {self.batch_size}"
        )

        print(
            f"Device: {self.device}"
        )

        with torch.cuda.device(self.device):

            try:

                self.prepare_workload()

                self.run_warmup()

                self.benchmark_iterations()

                self.profile_training_stages()

                persistent = (
                    self.persistent_memory()
                )

                self.collect_native_trace()

            finally:

                self.cleanup()

        self.stage_metrics = (
            self.aggregate_stages()
        )

        self.iteration_metrics = (
            self.aggregate_iterations()
        )

        self.export_csv(

            pd.DataFrame(self.stage_records),

            "training_stage_trials.csv",
        )

        self.export_csv(

            self.stage_metrics,

            "training_stage_metrics.csv",
        )

        self.export_csv(

            pd.DataFrame(
                self.iteration_records
            ),

            "training_iteration_metrics.csv",
        )

        self.export_csv(

            pd.DataFrame(
                self.telemetry_records
            ),

            "gpu_safety_telemetry.csv",
        )

        self.generate_plots()

        summary = self.generate_summary(
            persistent
        )

        print("\n" + "=" * 70)

        print("TRAINING STAGE SUMMARY")

        print("=" * 70)

        print(

            self.stage_metrics[

                [

                    "stage",

                    "median_wall_ms",

                    "maximum_peak_allocated_mib",

                    "maximum_incremental_peak_mib",
                ]

            ].to_string(

                index=False,

                float_format=lambda value:
                    f"{value:.3f}",
            )
        )

        print(

            "\nSlowest stage: "

            f"{summary['slowest_isolated_stage']}"
        )

        print(

            "Median throughput: "

            f"{self.iteration_metrics['median_images_per_second']:.2f}"

            " images/sec"
        )

        print(

            "Peak allocated VRAM: "

            f"{self.iteration_metrics['peak_allocated_mib']:.2f}"

            " MiB"
        )

        print(

            "Maximum sampled temperature: "

            f"{summary['maximum_sampled_temperature_c']:.1f}"

            " C"
        )

        print("\nStatus: completed")

        print(

            f"Generated report files: "

            f"{len(self.generated_files)}"
        )

        print(

            f"Native trace directory:\n"

            f"{self.trace_directory}"
        )

        print(

            f"Output directory:\n"

            f"{self.output_dir}"
        )

        return summary


def main():

    parser = argparse.ArgumentParser(

        description=(
            "TITAN Forward, Backward "
            "and Optimizer Profiling"
        )
    )

    parser.add_argument(

        "--model",

        choices=SUPPORTED_MODELS,

        default="convnext_tiny",
    )

    parser.add_argument(

        "--batch-size",

        type=int,

        default=4,
    )

    parser.add_argument(

        "--device",

        default="cuda:0",
    )

    parser.add_argument(

        "--warmup",

        type=int,

        default=3,
    )

    parser.add_argument(

        "--iterations",

        type=int,

        default=5,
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

    profiler = TrainingStageProfiler(

        model_name=args.model,

        batch_size=args.batch_size,

        device=args.device,

        warmup=args.warmup,

        iterations=args.iterations,

        thermal_limit=args.thermal_limit,

        min_free_vram=args.min_free_vram,

        dpi=args.dpi,
    )

    profiler.run()


if __name__ == "__main__":

    main()
