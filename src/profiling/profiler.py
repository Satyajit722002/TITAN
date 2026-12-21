
from __future__ import annotations

import argparse
import json
import time

from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path

import torch

from torch.profiler import (
    profile,
    ProfilerActivity,
    record_function,
    schedule,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

PROFILING_ROOT = PROJECT_ROOT / "outputs" / "profiling"


@dataclass(frozen=True)
class ProfilerConfig:

    device: str = "cuda:0"

    wait_steps: int = 1
    warmup_steps: int = 2
    active_steps: int = 3
    repeat: int = 1

    record_shapes: bool = True
    profile_memory: bool = True
    with_stack: bool = False
    with_flops: bool = True

    row_limit: int = 25

    @property
    def total_steps(self):

        return (
            self.wait_steps
            + self.warmup_steps
            + self.active_steps
        ) * self.repeat

    def validate(self):

        if self.wait_steps < 0:
            raise ValueError("Invalid wait steps.")

        if self.warmup_steps < 0:
            raise ValueError("Invalid warmup steps.")

        if self.active_steps < 1:
            raise ValueError("Invalid active steps.")

        if self.repeat < 1:
            raise ValueError("Invalid repeat count.")

        if self.row_limit < 1:
            raise ValueError("Invalid row limit.")

        device = torch.device(self.device)

        if device.type not in ("cpu", "cuda"):
            raise ValueError(
                "Only CPU and CUDA are supported."
            )

        if device.type == "cuda":

            if not torch.cuda.is_available():
                raise RuntimeError(
                    "CUDA is not available."
                )

            index = (
                device.index
                if device.index is not None
                else torch.cuda.current_device()
            )

            if index >= torch.cuda.device_count():
                raise ValueError(
                    "Invalid CUDA device index."
                )


class TitanProfiler:

    def __init__(
        self,
        config=None,
        output_root=PROFILING_ROOT,
        experiment_name="profiler_baseline",
    ):

        self.config = config or ProfilerConfig()

        self.config.validate()

        self.device = torch.device(
            self.config.device
        )

        if (
            Path(experiment_name).name
            != experiment_name
            or experiment_name in ("", ".", "..")
        ):
            raise ValueError(
                "Invalid experiment name."
            )

        timestamp = datetime.now(
            timezone.utc
        ).strftime("%Y%m%dT%H%M%S_%fZ")

        self.output_dir = (
            Path(output_root)
            / experiment_name
            / timestamp
        )

        self.output_dir.mkdir(
            parents=True,
            exist_ok=False,
        )

        self.profiler = None

        self.trace_count = 0
        self.completed_steps = 0

        self.generated_files = []

        self.start_time = None
        self.elapsed_seconds = None

        self.status = "initialized"

    def get_activities(self):

        activities = [ProfilerActivity.CPU]

        if self.device.type == "cuda":

            supported = (
                torch.profiler.supported_activities()
            )

            if ProfilerActivity.CUDA not in supported:
                raise RuntimeError(
                    "CUDA profiling is not supported "
                    "by this PyTorch build."
                )

            activities.append(
                ProfilerActivity.CUDA
            )

        return activities

    def synchronize(self):

        if self.device.type == "cuda":

            torch.cuda.synchronize(
                self.device
            )

    def get_device_information(self):

        information = {

            "device": str(self.device),

            "pytorch_version":
                str(torch.__version__),

            "cuda_version":
                torch.version.cuda,

            "cuda_available":
                torch.cuda.is_available(),
        }

        if self.device.type == "cuda":

            properties = (
                torch.cuda.get_device_properties(
                    self.device
                )
            )

            information.update({

                "gpu_name":
                    properties.name,

                "total_vram_mib":
                    properties.total_memory / 1024**2,

                "compute_capability":
                    f"{properties.major}."
                    f"{properties.minor}",

                "multiprocessor_count":
                    properties.multi_processor_count,
            })

        return information

    def write_text(self, filename, content):

        path = self.output_dir / filename

        path.write_text(
            content,
            encoding="utf-8",
        )

        self.generated_files.append(
            str(path)
        )

        return path

    def handle_trace(self, profiler_instance):

        trace_number = self.trace_count + 1

        prefix = f"trace_{trace_number:03d}"

        trace_path = (
            self.output_dir
            / f"{prefix}.json"
        )

        profiler_instance.export_chrome_trace(
            str(trace_path)
        )

        self.generated_files.append(
            str(trace_path)
        )

        averages = (
            profiler_instance.key_averages(
                group_by_input_shape=(
                    self.config.record_shapes
                )
            )
        )

        cpu_table = averages.table(
            sort_by="self_cpu_time_total",
            row_limit=self.config.row_limit,
        )

        self.write_text(
            f"{prefix}_cpu_operators.txt",
            cpu_table,
        )

        if self.device.type == "cuda":

            cuda_table = averages.table(
                sort_by="self_device_time_total",
                row_limit=self.config.row_limit,
            )

            self.write_text(
                f"{prefix}_cuda_operators.txt",
                cuda_table,
            )

        if self.config.profile_memory:

            cpu_memory_table = averages.table(
                sort_by="self_cpu_memory_usage",
                row_limit=self.config.row_limit,
            )

            self.write_text(
                f"{prefix}_cpu_memory.txt",
                cpu_memory_table,
            )

            if self.device.type == "cuda":

                cuda_memory_table = averages.table(
                    sort_by="self_device_memory_usage",
                    row_limit=self.config.row_limit,
                )

                self.write_text(
                    f"{prefix}_cuda_memory.txt",
                    cuda_memory_table,
                )

        self.trace_count += 1

        print(
            f"[TRACE SAVED] {trace_path.name}"
        )

    def start(self):

        if self.status != "initialized":
            raise RuntimeError(
                "Profiler instances are single-use."
            )

        self.synchronize()

        self.profiler = profile(

            activities=self.get_activities(),

            schedule=schedule(
                wait=self.config.wait_steps,
                warmup=self.config.warmup_steps,
                active=self.config.active_steps,
                repeat=self.config.repeat,
            ),

            on_trace_ready=self.handle_trace,

            record_shapes=self.config.record_shapes,

            profile_memory=self.config.profile_memory,

            with_stack=self.config.with_stack,

            with_flops=self.config.with_flops,
        )

        self.profiler.start()

        self.start_time = time.perf_counter()

        self.status = "running"

        print("\n" + "=" * 65)
        print("TITAN - PYTORCH PROFILER")
        print("=" * 65)

        print(f"Device       : {self.device}")

        print(
            f"Wait steps   : "
            f"{self.config.wait_steps}"
        )

        print(
            f"Warmup steps : "
            f"{self.config.warmup_steps}"
        )

        print(
            f"Active steps : "
            f"{self.config.active_steps}"
        )

        print(
            f"Total steps  : "
            f"{self.config.total_steps}"
        )

        return self

    def step(self):

        if self.status != "running":
            raise RuntimeError(
                "Profiler is not running."
            )

        if (
            self.completed_steps
            >= self.config.total_steps
        ):
            raise RuntimeError(
                "Configured profiling steps exceeded."
            )

        self.profiler.step()

        self.completed_steps += 1

    def generate_summary(self):

        summary = {

            "status": self.status,

            "configuration":
                asdict(self.config),

            "device_information":
                self.get_device_information(),

            "planned_steps":
                self.config.total_steps,

            "completed_steps":
                self.completed_steps,

            "trace_count":
                self.trace_count,

            "elapsed_seconds":
                self.elapsed_seconds,

            "generated_files":
                list(self.generated_files),

            "notes": [

                "Profiler timings include "
                "instrumentation overhead.",

                "CPU and GPU execution may overlap.",

                "FLOP estimates are available only "
                "for supported operators.",

                "Profiler memory usage is not "
                "equivalent to total device VRAM.",

                "This run is intended for diagnostic "
                "analysis, not unbiased benchmarking.",
            ],
        }

        path = (
            self.output_dir
            / "profiler_summary.json"
        )

        path.write_text(
            json.dumps(
                summary,
                indent=4,
                allow_nan=False,
            ),
            encoding="utf-8",
        )

        return summary

    def stop(self, failed=False):

        if self.status != "running":
            raise RuntimeError(
                "Profiler is not running."
            )

        try:

            try:

                self.synchronize()

            finally:

                self.profiler.stop()

        except BaseException:

            self.status = "failed"

            self.elapsed_seconds = (
                time.perf_counter()
                - self.start_time
            )

            self.generate_summary()

            raise

        self.elapsed_seconds = (
            time.perf_counter()
            - self.start_time
        )

        if failed:

            self.status = "failed"

        elif (
            self.completed_steps
            == self.config.total_steps
            and self.trace_count
            == self.config.repeat
        ):

            self.status = "completed"

        else:

            self.status = "partial"

        summary = self.generate_summary()

        print("\n" + "=" * 65)
        print("PROFILING SUMMARY")
        print("=" * 65)

        print(
            f"Status          : {self.status}"
        )

        print(
            f"Completed steps : "
            f"{self.completed_steps}"
        )

        print(
            f"Recorded traces : "
            f"{self.trace_count}"
        )

        print(
            f"Elapsed seconds : "
            f"{self.elapsed_seconds:.4f}"
        )

        print(
            f"Output directory:\n"
            f"{self.output_dir}"
        )

        return summary

    def __enter__(self):

        return self.start()

    def __exit__(
        self,
        exc_type,
        exc_value,
        traceback,
    ):

        self.stop(
            failed=exc_type is not None
        )

        return False


def run_baseline(config, matrix_size=1024):

    config.validate()

    if not 1 <= matrix_size <= 2048:

        raise ValueError(
            "Matrix size must be between 1 and 2048."
        )

    device = torch.device(config.device)

    torch.manual_seed(42)

    if device.type == "cuda":

        torch.cuda.init()

        torch.cuda.manual_seed_all(42)

        free_memory, total_memory = (
            torch.cuda.mem_get_info(device)
        )

        if free_memory < 512 * 1024**2:

            raise RuntimeError(
                "Insufficient free GPU memory."
            )

    matrix_a = torch.randn(
        matrix_size,
        matrix_size,
        device=device,
        dtype=torch.float32,
    )

    matrix_b = torch.randn_like(
        matrix_a
    )

    # Initialize CUDA execution paths
    # before collecting profiling measurements.

    with torch.no_grad():

        for _ in range(3):

            result = torch.matmul(
                matrix_a,
                matrix_b,
            )

    if device.type == "cuda":

        torch.cuda.synchronize(device)

    profiler = TitanProfiler(
        config=config,
        experiment_name="matrix_baseline",
    )

    with torch.no_grad(), profiler:

        for step_index in range(
            config.total_steps
        ):

            with record_function(
                "TITAN::matrix_multiplication"
            ):

                result = torch.matmul(
                    matrix_a,
                    matrix_b,
                )

            with record_function(
                "TITAN::activation"
            ):

                activated = torch.relu(
                    result
                )

            with record_function(
                "TITAN::reduction"
            ):

                reduced = activated.mean()

            profiler.step()

            print(
                f"[STEP] {step_index + 1}/"
                f"{config.total_steps}"
            )

        if not torch.isfinite(reduced).item():

            raise RuntimeError(
                "Non-finite baseline output."
            )

    print(
        f"Baseline result: {reduced.item():.6f}"
    )

    if profiler.status != "completed":

        raise RuntimeError(
            "Baseline profiling did not complete."
        )

    return profiler.output_dir


def main():

    parser = argparse.ArgumentParser(
        description="TITAN Profiler Infrastructure"
    )

    parser.add_argument(
        "--device",
        default="cuda:0",
    )

    parser.add_argument(
        "--matrix-size",
        type=int,
        default=1024,
    )

    parser.add_argument(
        "--wait",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--warmup",
        type=int,
        default=2,
    )

    parser.add_argument(
        "--active",
        type=int,
        default=3,
    )

    parser.add_argument(
        "--repeat",
        type=int,
        default=1,
    )

    args = parser.parse_args()

    config = ProfilerConfig(
        device=args.device,
        wait_steps=args.wait,
        warmup_steps=args.warmup,
        active_steps=args.active,
        repeat=args.repeat,
    )

    run_baseline(
        config=config,
        matrix_size=args.matrix_size,
    )


if __name__ == "__main__":

    main()
