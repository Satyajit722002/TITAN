import torch
import platform
import os
import time
import statistics
import csv
import json
import subprocess
from pathlib import Path
from datetime import datetime, timezone


def collect_system_info():

    print("=" * 60)
    print("TITAN - SYSTEM INFORMATION")
    print("=" * 60)

    print("Operating System:", platform.system())
    print("OS Version:", platform.release())
    print("Processor:", platform.processor())
    print("Logical CPU Cores:", os.cpu_count())
    print("Python Version:", platform.python_version())
    print("PyTorch Version:", torch.__version__)
    print("CUDA Version:", torch.version.cuda)
    print("CUDA Available:", torch.cuda.is_available())

    return dict(os=platform.system(), os_version=platform.release(), processor=platform.processor(), logical_cpu_cores=os.cpu_count(), python=platform.python_version(), pytorch=str(torch.__version__), cuda_version=torch.version.cuda, cuda_available=torch.cuda.is_available())

def collect_gpu_info():

    print("\n" + "=" * 60)
    print("TITAN - GPU HARDWARE INFORMATION")
    print("=" * 60)

    if not torch.cuda.is_available():
        print("CUDA-compatible GPU not available.")
        return

    device_count = torch.cuda.device_count()
    device_id = torch.cuda.current_device()

    properties = torch.cuda.get_device_properties(device_id)

    free_memory, total_memory = torch.cuda.mem_get_info(device_id)

    print("Available GPUs:", device_count)
    print("Current Device ID:", device_id)
    print("GPU Name:", properties.name)
    print("Compute Capability:", f"{properties.major}.{properties.minor}")
    print("Streaming Multiprocessors:", properties.multi_processor_count)
    print("Total VRAM:", round(properties.total_memory / 1024**3, 2), "GiB")
    print("Free VRAM:", round(free_memory / 1024**3, 2), "GiB")
    print("Used VRAM:", round((total_memory - free_memory) / 1024**3, 2), "GiB")

    return dict(gpu=properties.name, device_id=device_id, device_count=device_count, compute_capability=f"{properties.major}.{properties.minor}", sm_count=properties.multi_processor_count, total_mib=total_memory/1024**2, free_mib=free_memory/1024**2, used_mib=(total_memory-free_memory)/1024**2)

def tensor_allocation_test():

    print("\n" + "=" * 60)
    print("TITAN - TENSOR ALLOCATION TEST")
    print("=" * 60)

    if not torch.cuda.is_available():
        print("CUDA not available.")
        return

    matrix_size = 1024

    cpu_tensor = torch.randn(
        matrix_size,
        matrix_size,
        dtype=torch.float32,
        device="cpu"
    )

    gpu_tensor = cpu_tensor.to("cuda:0")

    print("CPU Tensor Device:", cpu_tensor.device)
    print("GPU Tensor Device:", gpu_tensor.device)
    print("Tensor Shape:", gpu_tensor.shape)
    print("Tensor Dimensions:", gpu_tensor.ndim)
    print("Tensor Data Type:", gpu_tensor.dtype)
    print("Total Elements:", gpu_tensor.numel())
    print("Bytes Per Element:", gpu_tensor.element_size())

    tensor_memory = (
        gpu_tensor.numel() * gpu_tensor.element_size()
    )

    print("Tensor Memory:", tensor_memory / 1024**2, "MiB")

    allocated_memory = torch.cuda.memory_allocated()

    reserved_memory = torch.cuda.memory_reserved()

    print("GPU Allocated Memory:", allocated_memory / 1024**2, "MiB")
    print("GPU Reserved Memory:", reserved_memory / 1024**2, "MiB")

    return dict(matrix_size=matrix_size, dtype=str(gpu_tensor.dtype), elements=gpu_tensor.numel(), bytes_per_element=gpu_tensor.element_size(), tensor_mib=tensor_memory/1024**2, allocated_mib=allocated_memory/1024**2, reserved_mib=reserved_memory/1024**2)

def cpu_matmul_benchmark():

    print("\n" + "=" * 60)
    print("TITAN - CPU MATRIX MULTIPLICATION BENCHMARK")
    print("=" * 60)

    matrix_size = 1024
    warmup_iterations = 5
    benchmark_iterations = 20

    matrix_a = torch.randn(
        matrix_size,
        matrix_size,
        dtype=torch.float32,
        device="cpu"
    )

    matrix_b = torch.randn(
        matrix_size,
        matrix_size,
        dtype=torch.float32,
        device="cpu"
    )

    # Warm-up phase
    for _ in range(warmup_iterations):
        result = torch.matmul(matrix_a, matrix_b)

    execution_times = []

    # Benchmark phase
    for _ in range(benchmark_iterations):

        start_time = time.perf_counter()

        result = torch.matmul(matrix_a, matrix_b)

        end_time = time.perf_counter()

        execution_times.append(end_time - start_time)

    average_time = statistics.mean(execution_times)
    median_time = statistics.median(execution_times)

    flops = 2 * matrix_size**3

    gflops = flops / average_time / 1e9

    print("Device:", matrix_a.device)
    print("Matrix Size:", matrix_size, "x", matrix_size)
    print("Data Type:", matrix_a.dtype)
    print("CPU Threads:", torch.get_num_threads())
    print("Warm-up Iterations:", warmup_iterations)
    print("Benchmark Iterations:", benchmark_iterations)
    print("Result Shape:", result.shape)

    print(f"Average Time: {average_time * 1000:.4f} ms")
    print(f"Median Time: {median_time * 1000:.4f} ms")
    print(f"Minimum Time: {min(execution_times) * 1000:.4f} ms")
    print(f"Maximum Time: {max(execution_times) * 1000:.4f} ms")

    print(f"FLOPs: {flops:,}")
    print(f"CPU Performance: {gflops:.4f} GFLOPS")

    return timing_record(matrix_size, matrix_a.dtype, execution_times, "host", 1000, cpu_threads=torch.get_num_threads())

def gpu_matmul_benchmark():

    print("\n" + "=" * 60)
    print("TITAN - GPU MATRIX MULTIPLICATION BENCHMARK")
    print("=" * 60)

    if not torch.cuda.is_available():
        print("CUDA not available.")
        return

    matrix_size = 1024
    warmup_iterations = 5
    benchmark_iterations = 20

    device = torch.device("cuda:0")

    matrix_a = torch.randn(
        matrix_size,
        matrix_size,
        dtype=torch.float32,
        device=device
    )

    matrix_b = torch.randn(
        matrix_size,
        matrix_size,
        dtype=torch.float32,
        device=device
    )

    # Warm-up phase
    for _ in range(warmup_iterations):
        result = torch.matmul(matrix_a, matrix_b)

    torch.cuda.synchronize(device)

    execution_times = []

    # Benchmark phase
    for _ in range(benchmark_iterations):

        torch.cuda.synchronize(device)

        start_time = time.perf_counter()

        result = torch.matmul(matrix_a, matrix_b)

        torch.cuda.synchronize(device)

        end_time = time.perf_counter()

        execution_times.append(end_time - start_time)

    average_time = statistics.mean(execution_times)
    median_time = statistics.median(execution_times)

    flops = 2 * matrix_size**3

    gflops = flops / average_time / 1e9
    tflops = gflops / 1000

    print("Device:", matrix_a.device)
    print("GPU:", torch.cuda.get_device_name(device))
    print("Matrix Size:", matrix_size, "x", matrix_size)
    print("Data Type:", matrix_a.dtype)
    print("Warm-up Iterations:", warmup_iterations)
    print("Benchmark Iterations:", benchmark_iterations)
    print("Result Shape:", result.shape)

    print(f"Average Time: {average_time * 1000:.4f} ms")
    print(f"Median Time: {median_time * 1000:.4f} ms")
    print(f"Minimum Time: {min(execution_times) * 1000:.4f} ms")
    print(f"Maximum Time: {max(execution_times) * 1000:.4f} ms")

    print(f"FLOPs: {flops:,}")
    print(f"GPU Performance: {gflops:.4f} GFLOPS")
    print(f"GPU Performance: {tflops:.4f} TFLOPS")

    return timing_record(matrix_size, matrix_a.dtype, execution_times, "host_synchronized", 1000)

def cuda_event_benchmark():

    print("\n" + "=" * 60)
    print("TITAN - CUDA EVENT BENCHMARK")
    print("=" * 60)

    if not torch.cuda.is_available():
        print("CUDA not available.")
        return

    device = torch.device("cuda:0")

    matrix_size = 1024
    warmup_iterations = 5
    benchmark_iterations = 20

    matrix_a = torch.randn(
        matrix_size,
        matrix_size,
        dtype=torch.float32,
        device=device
    )

    matrix_b = torch.randn(
        matrix_size,
        matrix_size,
        dtype=torch.float32,
        device=device
    )

    # Create CUDA timing events
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)

    # Warm-up phase
    for _ in range(warmup_iterations):
        result = torch.matmul(matrix_a, matrix_b)

    torch.cuda.synchronize(device)

    execution_times = []

    # Benchmark phase
    for _ in range(benchmark_iterations):

        start_event.record()

        result = torch.matmul(matrix_a, matrix_b)

        end_event.record()

        end_event.synchronize()

        elapsed_time = start_event.elapsed_time(end_event)

        execution_times.append(elapsed_time)

    average_time = statistics.mean(execution_times)
    median_time = statistics.median(execution_times)

    flops = 2 * matrix_size**3

    gflops = flops / (average_time / 1000) / 1e9
    tflops = gflops / 1000

    print("Device:", device)
    print("GPU:", torch.cuda.get_device_name(device))
    print("Timing Method: CUDA Events")
    print("Matrix Size:", matrix_size, "x", matrix_size)
    print("Data Type:", matrix_a.dtype)
    print("Warm-up Iterations:", warmup_iterations)
    print("Benchmark Iterations:", benchmark_iterations)

    print(f"Average Time: {average_time:.4f} ms")
    print(f"Median Time: {median_time:.4f} ms")
    print(f"Minimum Time: {min(execution_times):.4f} ms")
    print(f"Maximum Time: {max(execution_times):.4f} ms")

    print(f"FLOPs: {flops:,}")
    print(f"GPU Performance: {gflops:.4f} GFLOPS")
    print(f"GPU Performance: {tflops:.4f} TFLOPS")

    return timing_record(matrix_size, matrix_a.dtype, execution_times, "cuda_event")

def precision_benchmark(dtype):

    print("\n" + "=" * 60)
    print(f"TITAN - PRECISION BENCHMARK: {dtype}")
    print("=" * 60)

    if not torch.cuda.is_available():
        print("CUDA not available.")
        return

    device = torch.device("cuda:0")

    matrix_size = 1024
    warmup_iterations = 5
    benchmark_iterations = 20

    matrix_a = torch.randn(
        matrix_size,
        matrix_size,
        dtype=dtype,
        device=device
    )

    matrix_b = torch.randn(
        matrix_size,
        matrix_size,
        dtype=dtype,
        device=device
    )

    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)

    # Warm-up phase
    for _ in range(warmup_iterations):
        result = torch.matmul(matrix_a, matrix_b)

    torch.cuda.synchronize(device)

    execution_times = []

    # Benchmark phase
    for _ in range(benchmark_iterations):

        start_event.record()

        result = torch.matmul(matrix_a, matrix_b)

        end_event.record()
        end_event.synchronize()

        elapsed_time = start_event.elapsed_time(end_event)

        execution_times.append(elapsed_time)

    average_time = statistics.mean(execution_times)
    median_time = statistics.median(execution_times)

    flops = 2 * matrix_size**3

    gflops = flops / (average_time / 1000) / 1e9
    tflops = gflops / 1000

    tensor_memory = (
        matrix_a.numel() * matrix_a.element_size()
        + matrix_b.numel() * matrix_b.element_size()
        + result.numel() * result.element_size()
    )

    print("GPU:", torch.cuda.get_device_name(device))
    print("Data Type:", dtype)
    print("Matrix Size:", matrix_size, "x", matrix_size)
    print("Bytes Per Element:", matrix_a.element_size())

    print(f"Tensor Memory: {tensor_memory / 1024**2:.2f} MiB")

    print(f"Average Time: {average_time:.4f} ms")
    print(f"Median Time: {median_time:.4f} ms")
    print(f"Minimum Time: {min(execution_times):.4f} ms")
    print(f"Maximum Time: {max(execution_times):.4f} ms")

    print(f"GPU Performance: {gflops:.4f} GFLOPS")
    print(f"GPU Performance: {tflops:.4f} TFLOPS")

    return timing_record(matrix_size, dtype, execution_times, "cuda_event", tensor_mib=tensor_memory/1024**2)

def numerical_accuracy_benchmark():

    print("\n" + "=" * 60)
    print("TITAN - NUMERICAL ACCURACY BENCHMARK")
    print("=" * 60)

    if not torch.cuda.is_available():
        print("CUDA not available.")
        return

    device = torch.device("cuda:0")
    matrix_size = 1024

    # Reproducibility
    torch.manual_seed(42)

    # Generate identical source matrices
    matrix_a = torch.randn(
        matrix_size,
        matrix_size,
        dtype=torch.float32,
        device=device
    )

    matrix_b = torch.randn(
        matrix_size,
        matrix_size,
        dtype=torch.float32,
        device=device
    )

    # FP32 reference computation
    result_fp32 = torch.matmul(
        matrix_a,
        matrix_b
    )

    # Convert inputs to FP16
    matrix_a_fp16 = matrix_a.to(torch.float16)
    matrix_b_fp16 = matrix_b.to(torch.float16)

    # FP16 computation
    result_fp16 = torch.matmul(
        matrix_a_fp16,
        matrix_b_fp16
    )

    # Convert result to FP32 for comparison
    result_fp16_converted = result_fp16.to(torch.float32)

    # Calculate numerical errors
    difference = result_fp32 - result_fp16_converted

    absolute_error = torch.abs(difference)

    mean_absolute_error = absolute_error.mean().item()

    maximum_absolute_error = absolute_error.max().item()

    rmse = torch.sqrt(
        torch.mean(difference ** 2)
    ).item()

    relative_error = (
        torch.linalg.vector_norm(difference)
        / torch.linalg.vector_norm(result_fp32)
    ).item()

    # Check numerical similarity
    close_results = torch.allclose(
        result_fp32,
        result_fp16_converted,
        rtol=1e-2,
        atol=1e-2
    )

    print("GPU:", torch.cuda.get_device_name(device))
    print("Matrix Size:", matrix_size, "x", matrix_size)
    print("Reference Precision:", result_fp32.dtype)
    print("Test Precision:", result_fp16.dtype)
    print("Random Seed:", 42)
    print("Total Output Elements:", result_fp32.numel())

    print(f"Mean Absolute Error: {mean_absolute_error:.8f}")
    print(f"Maximum Absolute Error: {maximum_absolute_error:.8f}")
    print(f"RMSE: {rmse:.8f}")
    print(f"Relative L2 Error: {relative_error:.8f}")
    print(f"Relative L2 Error (%): {relative_error * 100:.6f}")

    print("Results Within Tolerance:", close_results)

    print("FP16 Contains NaN:",
          torch.isnan(result_fp16).any().item())

    print("FP16 Contains Infinity:",
          torch.isinf(result_fp16).any().item())

    return dict(matrix_size=matrix_size, seed=42, reference_dtype="torch.float32", test_dtype="torch.float16", mae=mean_absolute_error, max_error=maximum_absolute_error, rmse=rmse, relative_l2_error=relative_error, allclose=close_results, rtol=0.01, atol=0.01, has_nan=torch.isnan(result_fp16).any().item(), has_inf=torch.isinf(result_fp16).any().item())

def multi_size_gpu_benchmark(
    matrix_sizes=None,
    warmup_iterations=5,
    benchmark_iterations=20
):

    print("\n" + "=" * 60)
    print("TITAN - MULTI-SIZE GPU BENCHMARK")
    print("=" * 60)

    if not torch.cuda.is_available():
        print("CUDA not available.")
        return

    device = torch.device("cuda:0")

    if matrix_sizes is None:
        matrix_sizes = [
            256,
            512,
            1024,
            2048,
            4096
        ]

    dtype = torch.float32


    rows = []
    for matrix_size in matrix_sizes:

        print("\n" + "-" * 60)
        print(f"Matrix Size: {matrix_size} x {matrix_size}")
        print("-" * 60)

        torch.cuda.empty_cache()

        free_memory, total_memory = torch.cuda.mem_get_info(device)

        estimated_memory = 3 * matrix_size**2 * 4

        # Conservative memory safeguard
        if estimated_memory > free_memory * 0.5:

            print("Skipped: Insufficient memory headroom.")
            rows.append(dict(matrix_size=matrix_size, status="skipped_memory"))
            continue

        torch.cuda.reset_peak_memory_stats(device)

        matrix_a = torch.randn(
            matrix_size,
            matrix_size,
            dtype=dtype,
            device=device
        )

        matrix_b = torch.randn(
            matrix_size,
            matrix_size,
            dtype=dtype,
            device=device
        )

        result = torch.empty_like(matrix_a)

        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)

        # Warm-up phase
        for _ in range(warmup_iterations):

            torch.matmul(
                matrix_a,
                matrix_b,
                out=result
            )

        torch.cuda.synchronize(device)

        execution_times = []

        # Benchmark phase
        for _ in range(benchmark_iterations):

            start_event.record()

            torch.matmul(
                matrix_a,
                matrix_b,
                out=result
            )

            end_event.record()
            end_event.synchronize()

            elapsed_time = start_event.elapsed_time(end_event)

            execution_times.append(elapsed_time)

        average_time = statistics.mean(execution_times)
        median_time = statistics.median(execution_times)

        flops = 2 * matrix_size**3

        gflops = flops / (average_time / 1000) / 1e9
        tflops = gflops / 1000

        peak_memory = torch.cuda.max_memory_allocated(device)

        print("Data Type:", dtype)
        print(f"Average Time: {average_time:.4f} ms")
        print(f"Median Time: {median_time:.4f} ms")
        print(f"Minimum Time: {min(execution_times):.4f} ms")
        print(f"Maximum Time: {max(execution_times):.4f} ms")

        print(f"FLOPs: {flops:,}")
        print(f"Performance: {gflops:.4f} GFLOPS")
        print(f"Performance: {tflops:.4f} TFLOPS")

        print(
            f"Estimated Tensor Memory: "
            f"{estimated_memory / 1024**2:.2f} MiB"
        )

        print(
            f"Peak Allocated Memory: "
            f"{peak_memory / 1024**2:.2f} MiB"
        )

        rows.append(timing_record(matrix_size, dtype, execution_times, "cuda_event_preallocated", tensor_mib=estimated_memory/1024**2, peak_allocated_mib=peak_memory/1024**2))

        # Release tensor references
        del matrix_a
        del matrix_b
        del result

        torch.cuda.empty_cache()
    return rows


def timing_record(matrix_size, dtype, times, method, scale=1, **extra):
    ms = [t * scale for t in times]
    average = statistics.mean(ms)
    flops = 2 * matrix_size**3
    return dict(matrix_size=matrix_size, dtype=str(dtype), timing_method=method,
                iterations=len(ms), average_ms=average, median_ms=statistics.median(ms),
                min_ms=min(ms), max_ms=max(ms), flops=flops,
                gflops=flops / (average / 1000) / 1e9, **extra)


def gpu_telemetry():
    fields = "temperature.gpu,utilization.gpu,memory.used,memory.total,power.draw,clocks.sm"
    keys = ["temperature_c", "utilization_pct", "device_used_mib",
            "device_total_mib", "power_w", "sm_clock_mhz"]
    try:
        output = subprocess.check_output(
            ["nvidia-smi", "-i", "0", "--query-gpu=" + fields,
             "--format=csv,noheader,nounits"], text=True, timeout=5)
        values = next(csv.reader(output.splitlines()))
        if len(values) != len(keys):
            return {}
        row = {}
        for key, value in zip(keys, values):
            try:
                row[key] = float(value.strip())
            except ValueError:
                row[key] = None
        return row
    except (OSError, subprocess.SubprocessError, StopIteration):
        return {}


def vram_thermal_benchmark(matrix_size=4096, duration_seconds=15, stop_temp=85):
    print("\nTITAN - VRAM AND THERMAL ANALYSIS")
    if not torch.cuda.is_available():
        return dict(status="skipped_no_cuda", samples=[])
    device = torch.device("cuda:0")
    initial = gpu_telemetry()
    temp = initial.get("temperature_c")
    if temp is None or temp >= 75:
        return dict(status="skipped_temperature_unavailable_or_high", initial=initial, samples=[])
    torch.cuda.empty_cache()
    free, _ = torch.cuda.mem_get_info(device)
    if 3 * matrix_size**2 * 4 > free * 0.5:
        return dict(status="skipped_memory", samples=[])
    torch.cuda.reset_peak_memory_stats(device)
    a = b = c = None
    samples = []
    iterations = 0
    status = "completed"
    start = time.perf_counter()
    try:
        a = torch.randn(matrix_size, matrix_size, device=device, dtype=torch.float32)
        b = torch.randn_like(a)
        c = torch.empty_like(a)
        torch.cuda.synchronize(device)
        start = time.perf_counter()
        while time.perf_counter() - start < duration_seconds:
            # Small batches bound the interval between temperature checks.
            for _ in range(3):
                torch.matmul(a, b, out=c)
                torch.cuda.synchronize(device)
                iterations += 1
                if time.perf_counter() - start >= duration_seconds:
                    break
            sample = gpu_telemetry()
            sample.update(elapsed_seconds=time.perf_counter()-start,
                          allocated_mib=torch.cuda.memory_allocated(device)/1024**2,
                          reserved_mib=torch.cuda.memory_reserved(device)/1024**2)
            samples.append(sample)
            print(sample)
            temp = sample.get("temperature_c")
            if temp is None or temp >= stop_temp:
                status = "stopped_temperature_unavailable_or_high"
                break
    except torch.cuda.OutOfMemoryError:
        status = "out_of_memory"
    finally:
        elapsed = time.perf_counter() - start
        peak = torch.cuda.max_memory_allocated(device)/1024**2
        peak_reserved = torch.cuda.max_memory_reserved(device)/1024**2
        del a, b, c
        torch.cuda.empty_cache()
    temperatures = [x["temperature_c"] for x in samples if x.get("temperature_c") is not None]
    result = dict(status=status, matrix_size=matrix_size, duration_seconds=elapsed,
                  iterations=iterations, initial=initial, stop_temperature_c=stop_temp,
                  peak_allocated_mib=peak, peak_reserved_mib=peak_reserved,
                  max_sampled_temperature_c=max(temperatures, default=None), samples=samples)
    print({k:v for k,v in result.items() if k != "samples"})
    return result


def export_reports(results):
    folder = Path(__file__).resolve().parents[1] / "outputs" / "benchmarks"
    folder.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    json_path = folder / f"baseline_{stamp}.json"
    csv_path = folder / f"baseline_{stamp}.csv"
    telemetry_path = folder / f"telemetry_{stamp}.csv"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(dict(run_id=stamp, results=results), f, indent=2, default=str)
    rows = []
    for name, value in results.items():
        for record in value if isinstance(value, list) else [value]:
            row = {"benchmark": name}
            row.update({k:v for k,v in (record or {"status":"skipped"}).items()
                        if not isinstance(v, (dict, list))})
            rows.append(row)
    def write_csv(path, records):
        fields = list(dict.fromkeys(k for row in records for k in row)) or ["status"]
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(records)
    write_csv(csv_path, rows)
    write_csv(telemetry_path, (results.get("thermal") or {}).get("samples", []))
    print("Reports saved:", json_path, csv_path, telemetry_path, sep="\n")


if __name__ == "__main__":
    results = {}
    tasks = [
        ("system", collect_system_info), ("gpu", collect_gpu_info),
        ("allocation", tensor_allocation_test), ("cpu_matmul", cpu_matmul_benchmark),
        ("gpu_matmul", gpu_matmul_benchmark), ("cuda_events", cuda_event_benchmark),
        ("fp32", lambda: precision_benchmark(torch.float32)),
        ("fp16", lambda: precision_benchmark(torch.float16)),
        ("accuracy", numerical_accuracy_benchmark),
        ("scaling", multi_size_gpu_benchmark),
        ("thermal", vram_thermal_benchmark),
    ]
    try:
        for name, task in tasks:
            results[name] = task()
    finally:
        export_reports(results)
