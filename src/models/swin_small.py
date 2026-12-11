
# ============================================================
# PROJECT TITAN
# Phase 8.12 - Swin Transformer Small
# ============================================================

import argparse
import json
import statistics
import subprocess
import time

from pathlib import Path
from datetime import datetime, timezone

import torch
import torch.nn as nn

from swin import SwinTransformer
from swin_blocks import expected_block_parameters


# ============================================================
# 1. CONFIGURATION
# ============================================================

SEED = 42
MIB = 1024 ** 2

SMALL_DEPTHS = (2, 2, 18, 2)
SMALL_DIMS = (96, 192, 384, 768)
SMALL_HEADS = (3, 6, 12, 24)

IMAGE_SIZE = 32
PATCH_SIZE = 2
WINDOW_SIZE = 4
NUM_CLASSES = 100

THERMAL_LIMIT = 80.0
MIN_FREE_VRAM = 512.0

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "models"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints" / "swin"


# ============================================================
# 2. SWIN SMALL MODEL
# ============================================================

class SwinSmall(SwinTransformer):

    def __init__(
        self,
        num_classes=100,
        image_size=32,
        patch_size=2,
        window_size=4,
        drop_path_rate=0.1,
        **kwargs
    ):
        super().__init__(
            num_classes=num_classes,
            image_size=image_size,
            patch_size=patch_size,
            depths=SMALL_DEPTHS,
            dims=SMALL_DIMS,
            num_heads=SMALL_HEADS,
            window_size=window_size,
            drop_path_rate=drop_path_rate,
            **kwargs
        )


def swin_small(**kwargs):
    return SwinSmall(**kwargs)


# ============================================================
# 3. GENERAL UTILITIES
# ============================================================

def print_header(title):
    print("\n" + "=" * 80)
    print(f"TITAN - {title}")
    print("=" * 80)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


def validate_finite(tensor, name):
    if not torch.isfinite(tensor).all().item():
        raise RuntimeError(f"Non-finite values: {name}")


def read_telemetry():
    result = subprocess.run(
        [
            "nvidia-smi",
            "-i", "0",
            "--query-gpu=temperature.gpu,memory.free",
            "--format=csv,noheader,nounits"
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=5
    )

    temperature, free_memory = map(
        float,
        result.stdout.strip().split(",")
    )

    return {
        "temperature_c": temperature,
        "free_vram_mib": free_memory
    }


def check_gpu_safety():
    telemetry = read_telemetry()

    if telemetry["temperature_c"] >= THERMAL_LIMIT:
        raise RuntimeError(
            f"Thermal cutoff reached: "
            f"{telemetry['temperature_c']} C"
        )

    free, _ = torch.cuda.mem_get_info(0)

    headroom = min(
        telemetry["free_vram_mib"],
        free / MIB
    )

    if headroom < MIN_FREE_VRAM:
        raise RuntimeError(
            f"Insufficient VRAM headroom: {headroom:.2f} MiB"
        )

    return telemetry


# ============================================================
# 4. PARAMETER AND COMPLEXITY ANALYSIS
# ============================================================

def analytical_model_statistics(model):
    config = model.get_config()

    grid = config["image_size"] // config["patch_size"]
    patch = config["patch_size"]
    channels = config["in_channels"]
    dims = config["dims"]
    depths = config["depths"]
    heads = config["num_heads"]
    ratio = config["mlp_ratio"]

    # Patch projection, bias and LayerNorm.
    parameters = (
        channels * patch ** 2 * dims[0]
        + 3 * dims[0]
    )

    macs = (
        grid ** 2
        * channels
        * patch ** 2
        * dims[0]
    )

    stages = []

    for index, (dim, depth, num_heads) in enumerate(
        zip(dims, depths, heads)
    ):
        window = min(config["window_size"], grid)
        tokens = grid ** 2

        padded_grid = (
            (grid + window - 1) // window
        ) * window

        padded_tokens = padded_grid ** 2
        hidden_dim = int(dim * ratio)

        block_parameters = expected_block_parameters(
            dim=dim,
            num_heads=num_heads,
            window_size=window,
            mlp_ratio=ratio,
            qkv_bias=config["qkv_bias"]
        )

        block_macs = (
            4 * padded_tokens * dim ** 2
            + 2 * padded_tokens * window ** 2 * dim
            + 2 * tokens * dim * hidden_dim
        )

        stage_parameters = depth * block_parameters
        stage_macs = depth * block_macs

        next_grid = grid

        if index < 3:
            next_grid = (grid + 1) // 2

            stage_parameters += 8 * dim ** 2 + 8 * dim

            stage_macs += (
                next_grid ** 2 * 8 * dim ** 2
            )

        stages.append({
            "stage": index + 1,
            "grid": grid,
            "dimension": dim,
            "depth": depth,
            "parameters": stage_parameters,
            "macs": stage_macs,
            "flops": 2 * stage_macs
        })

        parameters += stage_parameters
        macs += stage_macs

        grid = next_grid

    # Final LayerNorm and classification head.
    parameters += (
        2 * dims[-1]
        + dims[-1] * config["num_classes"]
        + config["num_classes"]
    )

    macs += dims[-1] * config["num_classes"]

    return {
        "parameters": parameters,
        "macs": macs,
        "flops": 2 * macs,
        "parameter_memory_mib": parameters * 4 / MIB,
        "adamw_tensor_memory_mib": parameters * 16 / MIB,
        "stages": stages
    }


def validate_architecture(model):
    print_header("SWIN SMALL ARCHITECTURE")

    assert model.backbone.depths == SMALL_DEPTHS
    assert model.backbone.dims == SMALL_DIMS
    assert model.backbone.num_heads == SMALL_HEADS

    assert len(model.backbone.stages) == 4
    assert sum(model.backbone.depths) == 24

    statistics_data = analytical_model_statistics(model)

    actual = count_parameters(model)
    expected = statistics_data["parameters"]

    assert actual == expected, (
        f"Parameter mismatch: {actual} != {expected}"
    )

    for stage, analysis in zip(
        model.backbone.stages,
        statistics_data["stages"]
    ):
        assert count_parameters(stage) == analysis["parameters"]

        print(
            f"Stage {analysis['stage']} | "
            f"Depth: {analysis['depth']:>2} | "
            f"Grid: {analysis['grid']:>2} | "
            f"Parameters: {analysis['parameters']:,}"
        )

    print(f"\nTotal Parameters: {actual:,}")

    print(
        f"FP32 Parameter Storage: "
        f"{statistics_data['parameter_memory_mib']:.4f} MiB"
    )

    print(
        f"AdamW Tensor Storage: "
        f"{statistics_data['adamw_tensor_memory_mib']:.4f} MiB"
    )

    print(f"Total MACs: {statistics_data['macs']:,}")
    print(f"Total FLOPs: {statistics_data['flops']:,}")

    print("Architecture Validation: PASSED")
    print("Parameter Validation: PASSED")

    return statistics_data


# ============================================================
# 5. FORWARD PROPAGATION VALIDATION
# ============================================================

def validate_forward(model, device, batch_size):
    print_header("FORWARD PROPAGATION")

    model.eval()

    images = torch.randn(
        batch_size, 3, 32, 32,
        device=device
    )

    with torch.inference_mode():
        tokens, resolution = model.forward_features(images)
        embedding = tokens.mean(dim=1)
        logits = model.head(embedding)
        actual = model(images)

    assert tokens.shape == (batch_size, 4, 768)
    assert resolution == (2, 2)
    assert embedding.shape == (batch_size, 768)
    assert logits.shape == (batch_size, 100)

    validate_finite(tokens, "tokens")
    validate_finite(embedding, "embedding")
    validate_finite(logits, "logits")

    torch.testing.assert_close(
        actual, logits,
        rtol=1e-5,
        atol=1e-6
    )

    print("Input Shape:", tuple(images.shape))
    print("Final Tokens:", tuple(tokens.shape))
    print("Embedding Shape:", tuple(embedding.shape))
    print("Output Shape:", tuple(logits.shape))
    print("Device:", logits.device)

    print("Forward Validation: PASSED")


# ============================================================
# 6. GRADIENT VALIDATION
# ============================================================

def validate_gradients(model):
    elements = 0
    squared_norms = []

    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue

        if parameter.grad is None:
            raise RuntimeError(f"Missing gradient: {name}")

        validate_finite(parameter.grad, name)

        elements += parameter.grad.numel()

        squared_norms.append(
            parameter.grad.detach().norm().square()
        )

    expected = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    assert elements == expected

    norm = torch.stack(
        squared_norms
    ).sum().sqrt().item()

    assert norm > 0

    return elements, norm


# ============================================================
# 7. GPU TRAINING SMOKE TEST
# ============================================================

def validate_training(
    model,
    device,
    batch_size,
    iterations
):
    print_header("SWIN SMALL TRAINING SMOKE TEST")

    model.train()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-4,
        weight_decay=0.05,
        foreach=False
    )

    criterion = nn.CrossEntropyLoss()

    images = torch.randn(
        batch_size, 3, 32, 32,
        device=device
    )

    labels = torch.randint(
        0, 100,
        (batch_size,),
        device=device
    )

    tracked = {
        "patch_embedding":
            model.backbone.patch_embedding.projection.weight,
        "stage_3_final_mlp":
            model.backbone.stages[2].blocks[-1].mlp.fc2.weight,
        "classification_head":
            model.head.weight
    }

    before = {
        name: p.detach().clone()
        for name, p in tracked.items()
    }

    def training_step():
        optimizer.zero_grad(set_to_none=True)

        logits = model(images)
        loss = criterion(logits, labels)

        loss.backward()
        optimizer.step()

        return loss.detach()

    # Warmup and AdamW state initialization.
    check_gpu_safety()

    optimizer.zero_grad(set_to_none=True)

    loss = criterion(model(images), labels)
    validate_finite(loss, "warmup loss")

    loss.backward()

    gradient_elements, gradient_norm = (
        validate_gradients(model)
    )

    optimizer.step()

    torch.cuda.synchronize(0)

    warmup_telemetry = check_gpu_safety()

    torch.cuda.reset_peak_memory_stats(0)

    latencies = []
    losses = []
    telemetry_samples = [warmup_telemetry]

    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)

    for index in range(iterations):
        check_gpu_safety()

        start_event.record()

        loss = training_step()

        end_event.record()
        end_event.synchronize()

        latency = start_event.elapsed_time(end_event)

        validate_finite(loss, "training loss")

        latencies.append(latency)
        losses.append(loss.item())

        telemetry = check_gpu_safety()
        telemetry_samples.append(telemetry)

        print(
            f"Iteration {index + 1}/{iterations} | "
            f"Loss: {loss.item():.6f} | "
            f"Time: {latency:.2f} ms | "
            f"Temperature: {telemetry['temperature_c']} C"
        )

    weight_updates = {}

    for name, parameter in tracked.items():
        difference = (
            parameter.detach() - before[name]
        ).abs().max().item()

        assert difference > 0, name

        weight_updates[name] = difference

        print(
            f"{name} Weight Update: "
            f"{difference:.10f}"
        )

    for name, parameter in model.named_parameters():
        validate_finite(parameter, name)

    total_seconds = sum(latencies) / 1000

    throughput = (
        batch_size * iterations / total_seconds
    )

    peak_allocated = (
        torch.cuda.max_memory_allocated(0) / MIB
    )

    peak_reserved = (
        torch.cuda.max_memory_reserved(0) / MIB
    )

    metrics = {
        "batch_size": batch_size,
        "precision": "fp32",
        "iterations": iterations,
        "mean_latency_ms": statistics.mean(latencies),
        "mean_synthetic_loss": statistics.mean(losses),
        "images_per_second": throughput,
        "peak_allocated_mib": peak_allocated,
        "peak_reserved_mib": peak_reserved,
        "peak_temperature_c": max(
            s["temperature_c"] for s in telemetry_samples
        ),
        "minimum_sampled_free_vram_mib": min(
            s["free_vram_mib"] for s in telemetry_samples
        ),
        "gradient_elements": gradient_elements,
        "gradient_norm": gradient_norm,
        "weight_updates": weight_updates
    }

    print(f"\nThroughput: {throughput:.2f} images/s")
    print(f"Peak Allocated VRAM: {peak_allocated:.2f} MiB")
    print(f"Peak Reserved VRAM: {peak_reserved:.2f} MiB")
    print(f"Gradient Elements: {gradient_elements:,}")
    print("Gradient Coverage: 100%")
    print("Optimizer Update Validation: PASSED")
    print("Training Smoke Test: PASSED")

    optimizer.zero_grad(set_to_none=True)

    del optimizer

    return metrics


# ============================================================
# 8. CHECKPOINT VALIDATION
# ============================================================

def validate_checkpoint(model, device):
    print_header("CHECKPOINT SAVE AND RESTORE")

    CHECKPOINT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    path = CHECKPOINT_DIR / "swin_small_smoke_test.pt"

    torch.save({
        "architecture": "swin_small",
        "config": model.get_config(),
        "model_state_dict": model.state_dict(),
        "checkpoint_type": "synthetic_smoke_test"
    }, path)

    # Restore on CPU to avoid duplicating GPU allocations.
    loaded = torch.load(
        path,
        map_location="cpu",
        weights_only=True
    )

    restored = SwinTransformer(
        **loaded["config"]
    )

    restored.load_state_dict(
        loaded["model_state_dict"],
        strict=True
    )

    original_state = model.state_dict()
    restored_state = restored.state_dict()

    assert original_state.keys() == restored_state.keys()

    for name, tensor in original_state.items():
        torch.testing.assert_close(
            tensor.detach().cpu(),
            restored_state[name],
            rtol=0,
            atol=0
        )

    model.eval()
    restored.eval()

    images = torch.randn(1, 3, 32, 32)

    with torch.inference_mode():
        original = model(images.to(device)).cpu()
        reconstructed = restored(images)

    torch.testing.assert_close(
        original,
        reconstructed,
        rtol=1e-3,
        atol=1e-4
    )

    difference = (
        original - reconstructed
    ).abs().max().item()

    print("Checkpoint:", path)
    print(f"Size: {path.stat().st_size / MIB:.4f} MiB")
    print("Exact State Restoration: PASSED")
    print("CPU/GPU Prediction Difference:", difference)
    print("Checkpoint Validation: PASSED")

    return {
        "path": str(path),
        "size_mib": path.stat().st_size / MIB,
        "prediction_difference": difference
    }


# ============================================================
# 9. REPORT EXPORT
# ============================================================

def export_report(model, analysis, training, checkpoint):
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    timestamp = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S_%fZ"
    )

    path = OUTPUT_DIR / (
        f"swin_small_validation_{timestamp}.json"
    )

    report = {
        "architecture": "Swin Transformer Small",
        "dataset_configuration": "CIFAR-100",
        "validation_type": "synthetic_smoke_test",
        "gpu": torch.cuda.get_device_name(0),
        "pytorch_version": str(torch.__version__),
        "config": model.get_config(),
        "complexity": analysis,
        "training": training,
        "checkpoint": checkpoint,
        "validation_status": "PASSED"
    }

    with path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("Validation Report:", path)


# ============================================================
# 10. MAIN EXECUTION
# ============================================================

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--batch-size",
        type=int,
        default=2
    )

    parser.add_argument(
        "--iterations",
        type=int,
        default=5
    )

    args = parser.parse_args()

    if min(args.batch_size, args.iterations) <= 0:
        parser.error("Arguments must be positive.")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required.")

    torch.manual_seed(SEED)
    torch.cuda.init()
    torch.cuda.set_device(0)
    torch.cuda.manual_seed_all(SEED)

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    device = torch.device("cuda:0")

    warmup = torch.zeros(1, device=device)
    torch.cuda.synchronize(0)
    del warmup

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(0)

    check_gpu_safety()

    print_header("COMPLETE SWIN TRANSFORMER SMALL")

    print("GPU:", torch.cuda.get_device_name(0))
    print("PyTorch:", torch.__version__)
    print("Batch Size:", args.batch_size)

    model = swin_small().to(device)

    analysis = validate_architecture(model)

    validate_forward(
        model, device, args.batch_size
    )

    training = validate_training(
        model,
        device,
        args.batch_size,
        args.iterations
    )

    torch.cuda.empty_cache()
    check_gpu_safety()

    checkpoint = validate_checkpoint(
        model, device
    )

    export_report(
        model,
        analysis,
        training,
        checkpoint
    )

    print_header("SWIN SMALL FINAL SUMMARY")

    print("Architecture: Swin Transformer Small")
    print("Stage Depths:", SMALL_DEPTHS)
    print("Transformer Blocks: 24")
    print("Patch Merging Layers: 3")
    print(f"Parameters: {analysis['parameters']:,}")
    print(f"MACs: {analysis['macs']:,}")
    print(f"FLOPs: {analysis['flops']:,}")

    print("Architecture Validation: PASSED")
    print("Parameter Validation: PASSED")
    print("Forward Validation: PASSED")
    print("Gradient Validation: PASSED")
    print("Optimizer Update Validation: PASSED")
    print("Checkpoint Validation: PASSED")
    print("Report Export: PASSED")

    print(
        "\nTITAN - SWIN SMALL IMPLEMENTATION COMPLETED"
    )


if __name__ == "__main__":
    main()
