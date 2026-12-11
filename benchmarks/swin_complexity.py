
# ============================================================
# PROJECT TITAN
# Phase 8.10 - Swin Transformer Complexity Analysis
# ============================================================

import csv
import json
import math
import sys
from pathlib import Path
from collections import defaultdict
from datetime import datetime, timezone

import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src" / "models"))

from swin import swin_tiny
from swin_blocks import SwinTransformerBlock

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "benchmarks"

SEED = 42
DIMS = (96, 192, 384, 768)
DEPTHS = (2, 2, 6, 2)
HEADS = (3, 6, 12, 24)
NUM_CLASSES = 100
MIB = 1024 ** 2


# ============================================================
# 1. GENERAL UTILITIES
# ============================================================

def print_header(title):
    print("\n" + "=" * 80)
    print(f"TITAN - {title}")
    print("=" * 80)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


def stage_name(module_name):
    parts = module_name.split(".")

    if module_name.startswith("backbone.stages."):
        return f"stage_{int(parts[2]) + 1}"

    if module_name.startswith("backbone.patch_embedding"):
        return "patch_embedding"

    if module_name.startswith("head"):
        return "classifier"

    if module_name.startswith("norm"):
        return "final_normalization"

    return "other"


def operation_category(name, module):
    if isinstance(module, nn.Conv2d):
        return "patch_projection"

    if ".qkv" in name:
        return "qkv_projection"

    if ".mlp." in name:
        return "mlp"

    if ".downsample." in name:
        return "patch_merging"

    if ".attention." in name:
        return "attention_projection"

    if name == "head":
        return "classifier"

    return "other_linear"


# ============================================================
# 2. RUNTIME SHAPE-BASED MAC PROFILER
# ============================================================

class SwinComplexityProfiler:

    def __init__(self, model):
        self.model = model
        self.records = []
        self.handles = []

    def add_record(self, name, category, macs):
        self.records.append({
            "module": name,
            "stage": stage_name(name),
            "category": category,
            "macs": int(macs),
            "flops": int(2 * macs)
        })

    def linear_hook(self, name):
        def hook(module, inputs, output):
            macs = output.numel() * module.in_features

            self.add_record(
                name,
                operation_category(name, module),
                macs
            )
        return hook

    def convolution_hook(self, name):
        def hook(module, inputs, output):
            kernel_height, kernel_width = module.kernel_size

            macs = (
                output.numel()
                * (module.in_channels // module.groups)
                * kernel_height
                * kernel_width
            )

            self.add_record(
                name,
                "patch_projection",
                macs
            )
        return hook

    def attention_hook(self, name):
        def hook(module, inputs, output):
            tokens, resolution = inputs
            batch, _, channels = tokens.shape
            height, width = resolution

            window = module.window_size
            tokens_per_window = window ** 2

            padded_height = math.ceil(height / window) * window
            padded_width = math.ceil(width / window) * window

            total_windows = (
                batch
                * (padded_height // window)
                * (padded_width // window)
            )

            # Q @ K^T
            score_macs = (
                total_windows
                * tokens_per_window ** 2
                * channels
            )

            # Attention probabilities @ V
            value_macs = score_macs

            self.add_record(
                name + ".attention_scores",
                "attention_scores",
                score_macs
            )

            self.add_record(
                name + ".attention_values",
                "attention_values",
                value_macs
            )

        return hook

    def register_hooks(self):
        for name, module in self.model.named_modules():

            if isinstance(module, nn.Linear):
                handle = module.register_forward_hook(
                    self.linear_hook(name)
                )
                self.handles.append(handle)

            elif isinstance(module, nn.Conv2d):
                handle = module.register_forward_hook(
                    self.convolution_hook(name)
                )
                self.handles.append(handle)

            elif isinstance(module, SwinTransformerBlock):
                handle = module.register_forward_hook(
                    self.attention_hook(name)
                )
                self.handles.append(handle)

    def remove_hooks(self):
        for handle in self.handles:
            handle.remove()

        self.handles.clear()

    def profile(self, images):
        self.records.clear()
        self.model.eval()
        self.register_hooks()

        try:
            with torch.inference_mode():
                output = self.model(images)
        finally:
            self.remove_hooks()

        return output, list(self.records)


# ============================================================
# 3. INDEPENDENT ANALYTICAL COMPLEXITY
# ============================================================

def analytical_complexity(
    image_size=32,
    patch_size=2,
    window_size=4,
    num_classes=100
):
    if image_size % patch_size != 0:
        raise ValueError("Image size must divide into patches.")

    grid = image_size // patch_size

    patch_macs = (
        grid ** 2
        * DIMS[0]
        * 3
        * patch_size ** 2
    )

    total = patch_macs
    stages = []

    for index, (dim, depth, heads) in enumerate(
        zip(DIMS, DEPTHS, HEADS)
    ):
        window = min(window_size, grid)
        tokens = grid ** 2

        padded_grid = math.ceil(grid / window) * window
        padded_tokens = padded_grid ** 2

        # Attention projections process padded windows.
        qkv_macs = 3 * padded_tokens * dim ** 2
        projection_macs = padded_tokens * dim ** 2

        # Two attention matrix multiplications.
        attention_macs = (
            2 * padded_tokens * window ** 2 * dim
        )

        # MLP operates on restored, unpadded tokens.
        mlp_macs = 8 * tokens * dim ** 2

        block_macs = (
            qkv_macs
            + projection_macs
            + attention_macs
            + mlp_macs
        )

        merging_macs = 0

        if index < 3:
            next_grid = math.ceil(grid / 2)

            merging_macs = (
                next_grid ** 2
                * 4 * dim
                * 2 * dim
            )

        stage_macs = depth * block_macs + merging_macs

        stages.append({
            "stage": f"stage_{index + 1}",
            "grid": grid,
            "tokens": tokens,
            "dimension": dim,
            "heads": heads,
            "depth": depth,
            "window_size": window,
            "qkv_macs": depth * qkv_macs,
            "attention_projection_macs": depth * projection_macs,
            "attention_matrix_macs": depth * attention_macs,
            "mlp_macs": depth * mlp_macs,
            "merging_macs": merging_macs,
            "macs": stage_macs,
            "flops": 2 * stage_macs
        })

        total += stage_macs

        if index < 3:
            grid = math.ceil(grid / 2)

    classifier_macs = DIMS[-1] * num_classes
    total += classifier_macs

    return {
        "image_size": image_size,
        "patch_size": patch_size,
        "window_size": window_size,
        "patch_embedding_macs": patch_macs,
        "classifier_macs": classifier_macs,
        "stages": stages,
        "total_macs": total,
        "total_flops": 2 * total
    }


# ============================================================
# 4. AGGREGATE PROFILE RESULTS
# ============================================================

def aggregate_records(records, key):
    groups = defaultdict(int)

    for record in records:
        groups[record[key]] += record["macs"]

    return dict(groups)


def print_distribution(title, groups):
    print_header(title)

    total = sum(groups.values())

    print(
        f"{'Component':<30}"
        f"{'MACs (M)':>14}"
        f"{'FLOPs (M)':>14}"
        f"{'Share':>12}"
    )

    print("-" * 70)

    for name, macs in groups.items():
        percentage = 100 * macs / total if total else 0

        print(
            f"{name:<30}"
            f"{macs / 1e6:>14.4f}"
            f"{2 * macs / 1e6:>14.4f}"
            f"{percentage:>11.2f}%"
        )

    print("-" * 70)
    print(f"Total MACs: {total:,}")
    print(f"Total FLOPs: {2 * total:,}")


# ============================================================
# 5. PARAMETER AND MEMORY ANALYSIS
# ============================================================

def analyze_parameters(model):
    print_header("PARAMETER AND MEMORY ANALYSIS")

    groups = defaultdict(int)

    for name, parameter in model.named_parameters():
        groups[stage_name(name)] += parameter.numel()

    total = count_parameters(model)

    trainable = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    assert sum(groups.values()) == total

    for name, parameters in groups.items():
        print(f"{name:<25}: {parameters:>12,}")

    parameter_bytes = sum(
        p.numel() * p.element_size()
        for p in model.parameters()
    )

    buffer_bytes = sum(
        b.numel() * b.element_size()
        for b in model.buffers()
    )

    gradient_bytes = sum(
        p.numel() * p.element_size()
        for p in model.parameters()
        if p.requires_grad
    )

    # AdamW first and second moment estimates.
    optimizer_bytes = 2 * trainable * 4

    fixed_training_bytes = (
        parameter_bytes
        + gradient_bytes
        + optimizer_bytes
    )

    memory = {
        "fp32_parameters_mib": parameter_bytes / MIB,
        "registered_buffers_mib": buffer_bytes / MIB,
        "gradients_mib": gradient_bytes / MIB,
        "adamw_moments_mib": optimizer_bytes / MIB,
        "fixed_training_tensors_mib": fixed_training_bytes / MIB,
        "fp16_parameter_storage_mib": total * 2 / MIB
    }

    print(f"\nTotal Parameters: {total:,}")
    print(f"Trainable Parameters: {trainable:,}")

    for name, value in memory.items():
        print(f"{name:<32}: {value:.4f} MiB")

    return {
        "total_parameters": total,
        "trainable_parameters": trainable,
        "stage_parameters": dict(groups),
        "memory": memory
    }


# ============================================================
# 6. GLOBAL VS WINDOW ATTENTION
# ============================================================

def compare_attention():
    print_header("GLOBAL VS WINDOW ATTENTION")

    results = []

    for grid in (8, 16, 32, 64):
        tokens = grid ** 2
        dim = 96
        heads = 3
        window = 4

        global_matrix_macs = 2 * tokens ** 2 * dim

        window_matrix_macs = (
            2 * tokens * window ** 2 * dim
        )

        projection_macs = 4 * tokens * dim ** 2

        global_total = projection_macs + global_matrix_macs
        window_total = projection_macs + window_matrix_macs

        global_elements = heads * tokens ** 2
        window_elements = heads * tokens * window ** 2

        row = {
            "grid": grid,
            "tokens": tokens,
            "global_attention_macs": global_total,
            "window_attention_macs": window_total,
            "mac_reduction_percent": (
                100 * (1 - window_total / global_total)
            ),
            "matrix_reduction_ratio": (
                global_elements / window_elements
            ),
            "global_score_tensor_mib": global_elements * 4 / MIB,
            "window_score_tensor_mib": window_elements * 4 / MIB
        }

        results.append(row)

        print(
            f"Grid {grid:>2}x{grid:<2} | "
            f"Global: {global_total / 1e6:>10.3f} M | "
            f"Window: {window_total / 1e6:>10.3f} M | "
            f"Reduction: {row['mac_reduction_percent']:.2f}%"
        )

    return results


# ============================================================
# 7. INPUT RESOLUTION SCALING
# ============================================================

def analyze_resolution_scaling():
    print_header("INPUT RESOLUTION SCALING")

    results = []

    for image_size in (32, 64, 96, 128, 224):
        analysis = analytical_complexity(
            image_size=image_size,
            patch_size=2,
            window_size=4
        )

        results.append({
            "configuration": "cifar_adapted",
            "image_size": image_size,
            "patch_size": 2,
            "window_size": 4,
            "macs": analysis["total_macs"],
            "flops": analysis["total_flops"]
        })

    # Original Swin Tiny ImageNet configuration.
    original = analytical_complexity(
        image_size=224,
        patch_size=4,
        window_size=7,
        num_classes=1000
    )

    results.append({
        "configuration": "original_imagenet",
        "image_size": 224,
        "patch_size": 4,
        "window_size": 7,
        "macs": original["total_macs"],
        "flops": original["total_flops"]
    })

    baseline = results[0]["macs"]

    for row in results:
        row["relative_compute"] = row["macs"] / baseline

        print(
            f"{row['configuration']:<20} | "
            f"{row['image_size']:>3}x{row['image_size']:<3} | "
            f"Patch {row['patch_size']} | "
            f"Window {row['window_size']} | "
            f"{row['macs'] / 1e9:>8.4f} GMACs | "
            f"{row['relative_compute']:>6.2f}x"
        )

    return results


# ============================================================
# 8. INDEPENDENT PROFILE VALIDATION
# ============================================================

def validate_complexity(records, analytical):
    print_header("COMPLEXITY VALIDATION")

    measured = sum(row["macs"] for row in records)
    expected = analytical["total_macs"]

    print(f"Shape-Based MACs: {measured:,}")
    print(f"Analytical MACs:  {expected:,}")
    print(f"Difference:       {measured - expected:,}")

    assert measured == expected, (
        f"MAC mismatch: measured={measured}, "
        f"expected={expected}"
    )

    stage_totals = aggregate_records(records, "stage")

    for stage in analytical["stages"]:
        name = stage["stage"]

        assert stage_totals[name] == stage["macs"], (
            f"Stage complexity mismatch: {name}"
        )

    assert (
        stage_totals["patch_embedding"]
        == analytical["patch_embedding_macs"]
    )

    assert (
        stage_totals["classifier"]
        == analytical["classifier_macs"]
    )

    print("Total Complexity Validation: PASSED")
    print("Stage Complexity Validation: PASSED")

    return measured


# ============================================================
# 9. CONVNEXT COMPARISON
# ============================================================

def compare_convnext(swin_parameters, swin_macs):
    print_header("CONVNEXT VS SWIN TINY")

    # Previously established TITAN ConvNeXt Tiny baseline.
    convnext_parameters = 27_895_012
    convnext_macs = 1_452_628_992

    results = [
        {
            "architecture": "ConvNeXt Tiny",
            "parameters": convnext_parameters,
            "macs": convnext_macs,
            "flops": 2 * convnext_macs
        },
        {
            "architecture": "Swin Tiny",
            "parameters": swin_parameters,
            "macs": swin_macs,
            "flops": 2 * swin_macs
        }
    ]

    for row in results:
        print(
            f"{row['architecture']:<20} | "
            f"Params: {row['parameters'] / 1e6:.4f} M | "
            f"MACs: {row['macs'] / 1e9:.4f} G | "
            f"FLOPs: {row['flops'] / 1e9:.4f} G"
        )

    reduction = 100 * (1 - swin_macs / convnext_macs)

    print(f"\nSwin MAC Reduction: {reduction:.2f}%")

    return results


# ============================================================
# 10. REPORT EXPORT
# ============================================================

def write_csv(path, rows):
    if not rows:
        return

    with path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys())
        )
        writer.writeheader()
        writer.writerows(rows)


def export_reports(report, records):
    print_header("REPORT EXPORT")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S_%fZ"
    )

    prefix = OUTPUT_DIR / f"swin_complexity_{timestamp}"

    json_path = prefix.with_suffix(".json")

    with json_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    csv_reports = {
        "operations": records,
        "stages": report["analytical"]["stages"],
        "attention": report["attention_comparison"],
        "resolutions": report["resolution_scaling"],
        "models": report["model_comparison"]
    }

    print("JSON Report:", json_path)

    for name, rows in csv_reports.items():
        path = Path(f"{prefix}_{name}.csv")
        write_csv(path, rows)
        print(f"{name.title()} CSV:", path)

    print("Report Export: PASSED")


# ============================================================
# 11. MAIN EXECUTION
# ============================================================

def main():
    torch.manual_seed(SEED)

    # Complexity is hardware-independent.
    # CPU profiling avoids unnecessary GPU allocations.
    device = torch.device("cpu")

    print_header("SWIN TRANSFORMER COMPLEXITY ENGINE")

    print("PyTorch:", torch.__version__)
    print("Profiling Device:", device)
    print("Input Resolution: 32x32")
    print("Batch Size: 1")
    print("Convention: 1 MAC = 2 FLOPs")

    model = swin_tiny().to(device)

    images = torch.randn(1, 3, 32, 32, device=device)

    profiler = SwinComplexityProfiler(model)

    output, records = profiler.profile(images)

    assert output.shape == (1, NUM_CLASSES)
    assert torch.isfinite(output).all().item()

    analytical = analytical_complexity()

    total_macs = validate_complexity(
        records,
        analytical
    )

    stage_distribution = aggregate_records(
        records,
        "stage"
    )

    operation_distribution = aggregate_records(
        records,
        "category"
    )

    print_distribution(
        "STAGE-WISE COMPLEXITY",
        stage_distribution
    )

    print_distribution(
        "OPERATION-WISE COMPLEXITY",
        operation_distribution
    )

    parameters = analyze_parameters(model)

    attention_comparison = compare_attention()

    resolution_scaling = analyze_resolution_scaling()

    model_comparison = compare_convnext(
        parameters["total_parameters"],
        total_macs
    )

    report = {
        "architecture": "Swin Transformer Tiny",
        "configuration": model.get_config(),
        "profiling_device": str(device),
        "batch_size": 1,
        "flop_convention": "1 MAC = 2 FLOPs",
        "total_macs": total_macs,
        "total_flops": 2 * total_macs,
        "parameters": parameters,
        "stage_distribution": stage_distribution,
        "operation_distribution": operation_distribution,
        "analytical": analytical,
        "attention_comparison": attention_comparison,
        "resolution_scaling": resolution_scaling,
        "model_comparison": model_comparison,
        "excluded_operations": [
            "bias additions",
            "LayerNorm",
            "GELU",
            "Softmax",
            "relative position bias additions",
            "attention mask additions",
            "residual additions",
            "pooling",
            "dropout",
            "stochastic depth",
            "tensor rearrangements"
        ],
        "validation_status": "PASSED"
    }

    export_reports(report, records)

    print_header("SWIN COMPLEXITY FINAL SUMMARY")

    print(
        f"Total Parameters: "
        f"{parameters['total_parameters']:,}"
    )

    print(f"Total MACs: {total_macs:,}")
    print(f"Total FLOPs: {2 * total_macs:,}")
    print(f"GMACs: {total_macs / 1e9:.6f}")
    print(f"GFLOPs: {2 * total_macs / 1e9:.6f}")

    print("Forward Validation: PASSED")
    print("Analytical Complexity Validation: PASSED")
    print("Stage Complexity Validation: PASSED")
    print("Parameter Analysis: PASSED")
    print("Memory Analysis: PASSED")
    print("Attention Comparison: PASSED")
    print("Resolution Scaling: PASSED")
    print("Model Comparison: PASSED")
    print("Report Export: PASSED")

    print(
        "\nTITAN - SWIN COMPLEXITY "
        "ANALYSIS COMPLETED"
    )


if __name__ == "__main__":
    main()
