
import csv
import json
import math
import subprocess
import threading
import time

from pathlib import Path
from datetime import datetime, timezone
from dataclasses import dataclass, asdict
from statistics import mean

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]

FIELDS = (
    "temperature.gpu",
    "utilization.gpu",
    "utilization.memory",
    "memory.total",
    "memory.used",
    "memory.free",
    "power.draw",
    "power.limit",
    "clocks.current.graphics",
    "clocks.current.memory",
)


class GPUSafetyError(RuntimeError):
    pass


@dataclass(frozen=True)
class GPUSample:
    timestamp: str
    elapsed_seconds: float
    temperature_c: float
    gpu_utilization_pct: float
    memory_utilization_pct: float
    total_vram_mib: float
    used_vram_mib: float
    free_vram_mib: float
    power_w: float | None
    power_limit_w: float | None
    graphics_clock_mhz: float | None
    memory_clock_mhz: float | None


def parse_number(value):
    value = value.strip()

    try:
        number = float(value)
        return number if math.isfinite(number) else None
    except ValueError:
        return None


def read_gpu_sample(gpu_index=0, elapsed_seconds=0.0):
    command = [
        "nvidia-smi",
        "-i", str(gpu_index),
        "--query-gpu=" + ",".join(FIELDS),
        "--format=csv,noheader,nounits",
    ]

    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        timeout=5,
        check=True,
        creationflags=getattr(
            subprocess, "CREATE_NO_WINDOW", 0
        ),
    )

    rows = list(csv.reader(result.stdout.splitlines()))

    if len(rows) != 1 or len(rows[0]) != len(FIELDS):
        raise RuntimeError("Unexpected NVIDIA-SMI response.")

    values = [parse_number(value) for value in rows[0]]

    if any(value is None for value in values[:6]):
        raise RuntimeError(
            "Required GPU telemetry is unavailable."
        )

    return GPUSample(
        timestamp=datetime.now(timezone.utc).isoformat(),
        elapsed_seconds=elapsed_seconds,
        temperature_c=values[0],
        gpu_utilization_pct=values[1],
        memory_utilization_pct=values[2],
        total_vram_mib=values[3],
        used_vram_mib=values[4],
        free_vram_mib=values[5],
        power_w=values[6],
        power_limit_w=values[7],
        graphics_clock_mhz=values[8],
        memory_clock_mhz=values[9],
    )


class GPUMonitor:
    def __init__(
        self,
        output_dir=None,
        gpu_index=0,
        sample_interval=1.0,
        thermal_limit_c=80.0,
        min_free_vram_mib=512.0,
        sample_reader=None,
    ):
        if not math.isfinite(sample_interval) or sample_interval <= 0:
            raise ValueError("Invalid sampling interval.")

        if not math.isfinite(thermal_limit_c) or not 0 < thermal_limit_c <= 80:
            raise ValueError("Invalid thermal limit.")

        if not math.isfinite(min_free_vram_mib) or min_free_vram_mib < 512:
            raise ValueError("Minimum VRAM headroom must be at least 512 MiB.")

        self.gpu_index = gpu_index
        self.sample_interval = sample_interval
        self.thermal_limit_c = thermal_limit_c
        self.min_free_vram_mib = min_free_vram_mib
        self.sample_reader = sample_reader or read_gpu_sample

        self.output_dir = Path(
            output_dir
            or PROJECT_ROOT / "outputs" / "training" / "telemetry"
        )

        self.output_dir.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now(timezone.utc).strftime(
            "%Y%m%dT%H%M%S_%fZ"
        )

        self.csv_path = self.output_dir / f"gpu_{timestamp}.csv"
        self.json_path = self.output_dir / f"gpu_{timestamp}.json"

        self.samples = []
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.violation_event = threading.Event()

        self.violation_reason = None
        self.thread = None
        self.start_time = None
        self.end_time = None
        self.started = False

    def register_violation(self, reason):
        with self.lock:
            if self.violation_reason is None:
                self.violation_reason = reason

        self.violation_event.set()
        self.stop_event.set()

    def evaluate_sample(self, sample):
        if sample.temperature_c >= self.thermal_limit_c:
            self.register_violation(
                f"Thermal threshold exceeded: "
                f"{sample.temperature_c:.1f} C"
            )

        elif sample.free_vram_mib < self.min_free_vram_mib:
            self.register_violation(
                f"Insufficient free VRAM: "
                f"{sample.free_vram_mib:.2f} MiB"
            )

    def collect_sample(self):
        sample = self.sample_reader(
            self.gpu_index,
            time.perf_counter() - self.start_time,
        )

        with self.lock:
            self.samples.append(sample)

        return sample

    def write_sample(self, sample):
        exists = self.csv_path.exists()

        with self.csv_path.open(
            "a", newline="", encoding="utf-8"
        ) as file:
            row = asdict(sample)

            writer = csv.DictWriter(
                file, fieldnames=list(row.keys())
            )

            if not exists:
                writer.writeheader()

            writer.writerow(row)
            file.flush()

    def monitor_loop(self):
        while not self.stop_event.wait(self.sample_interval):
            try:
                sample = self.collect_sample()
                self.evaluate_sample(sample)
                self.write_sample(sample)

            except Exception as error:
                self.register_violation(
                    f"GPU monitoring failure: {error}"
                )

    def start(self):
        if self.started:
            raise RuntimeError(
                "Create a new monitor for each session."
            )

        self.started = True
        self.start_time = time.perf_counter()

        try:
            sample = self.collect_sample()
            self.evaluate_sample(sample)
            self.write_sample(sample)
            self.check_safety()

        except Exception as error:
            self.register_violation(str(error))
            self.stop()
            raise GPUSafetyError(
                self.violation_reason
            ) from error

        self.thread = threading.Thread(
            target=self.monitor_loop,
            name="TITAN-GPU-Monitor",
            daemon=True,
        )

        self.thread.start()

        print(
            "[GPU MONITOR] Started | "
            f"Temperature: {sample.temperature_c:.1f} C | "
            f"Free VRAM: {sample.free_vram_mib:.2f} MiB",
            flush=True,
        )

        return self

    def check_safety(self):
        if self.violation_event.is_set():
            raise GPUSafetyError(self.violation_reason)

    def batch_callback(self, **kwargs):
        self.check_safety()

    def latest_sample(self):
        with self.lock:
            return self.samples[-1] if self.samples else None

    def summary(self):
        with self.lock:
            samples = list(self.samples)
            violation = self.violation_reason

        def statistics(field):
            values = [
                getattr(sample, field)
                for sample in samples
                if getattr(sample, field) is not None
            ]

            if not values:
                return None

            return {
                "minimum": min(values),
                "maximum": max(values),
                "average": mean(values),
            }

        duration = (
            (self.end_time or time.perf_counter())
            - self.start_time
            if self.start_time is not None
            else 0.0
        )

        return {
            "gpu_index": self.gpu_index,
            "sample_count": len(samples),
            "duration_seconds": duration,
            "sample_interval_seconds": self.sample_interval,
            "thermal_limit_c": self.thermal_limit_c,
            "min_free_vram_mib": self.min_free_vram_mib,
            "temperature_c": statistics("temperature_c"),
            "gpu_utilization_pct": statistics("gpu_utilization_pct"),
            "memory_utilization_pct": statistics("memory_utilization_pct"),
            "used_vram_mib": statistics("used_vram_mib"),
            "free_vram_mib": statistics("free_vram_mib"),
            "power_w": statistics("power_w"),
            "graphics_clock_mhz": statistics("graphics_clock_mhz"),
            "memory_clock_mhz": statistics("memory_clock_mhz"),
            "safety_violation": violation is not None,
            "violation_reason": violation,
            "telemetry_csv": str(self.csv_path),
        }

    def stop(self):
        if not self.started:
            return None

        if self.end_time is not None:
            return self.summary()

        self.stop_event.set()

        if self.thread is not None:
            self.thread.join()

        self.end_time = time.perf_counter()
        report = self.summary()

        with self.json_path.open(
            "w", encoding="utf-8"
        ) as file:
            json.dump(
                report, file,
                indent=4, allow_nan=False
            )

        print(
            "[GPU MONITOR] Stopped | "
            f"Samples: {report['sample_count']} | "
            f"Violation: {report['safety_violation']}",
            flush=True,
        )

        return report

    def __enter__(self):
        return self.start()

    def __exit__(self, exc_type, exc_value, traceback):
        self.stop()

        if exc_type is None:
            self.check_safety()

        return False


def get_pytorch_memory(device="cuda:0"):
    device = torch.device(device)

    if device.type != "cuda":
        return None

    mib = 1024 ** 2
    free, total = torch.cuda.mem_get_info(device)

    return {
        "allocated_mib":
            torch.cuda.memory_allocated(device) / mib,
        "reserved_mib":
            torch.cuda.memory_reserved(device) / mib,
        "peak_allocated_mib":
            torch.cuda.max_memory_allocated(device) / mib,
        "peak_reserved_mib":
            torch.cuda.max_memory_reserved(device) / mib,
        "device_free_mib": free / mib,
        "device_total_mib": total / mib,
    }


def build_gpu_monitor(config, output_dir=None):
    if torch.device(config.device).type != "cuda":
        raise ValueError("GPU monitoring requires CUDA.")

    return GPUMonitor(
        output_dir=output_dir,
        gpu_index=0,
        sample_interval=1.0,
        thermal_limit_c=config.thermal_limit_c,
        min_free_vram_mib=config.min_free_vram_mib,
    )


def print_gpu_summary(report):
    print("\n" + "=" * 70)
    print("TITAN - GPU TELEMETRY SUMMARY")
    print("=" * 70)

    print("Samples:", report["sample_count"])
    print(f"Duration: {report['duration_seconds']:.2f} seconds")

    fields = {
        "temperature_c": "Temperature (C)",
        "gpu_utilization_pct": "GPU Utilization (%)",
        "memory_utilization_pct": "Memory Utilization (%)",
        "used_vram_mib": "Used VRAM (MiB)",
        "free_vram_mib": "Free VRAM (MiB)",
        "power_w": "Power (W)",
        "graphics_clock_mhz": "Graphics Clock (MHz)",
        "memory_clock_mhz": "Memory Clock (MHz)",
    }

    for key, label in fields.items():
        stats = report[key]

        if stats is None:
            print(f"{label}: N/A")
            continue

        print(
            f"{label}: "
            f"Min={stats['minimum']:.2f} | "
            f"Avg={stats['average']:.2f} | "
            f"Max={stats['maximum']:.2f}"
        )

    print("Safety Violation:", report["safety_violation"])
    print("Violation Reason:", report["violation_reason"])
