
# ============================================================
# PROJECT TITAN
# Phase 7.6 - Parameter, MAC and FLOP Analysis Engine
# ============================================================

import argparse
import csv
import gc
import json
import math
import sys

from pathlib import Path
from datetime import datetime, timezone
from collections import defaultdict

import torch
import torch.nn as nn


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = PROJECT_ROOT / "src" / "models"

sys.path.insert(0, str(MODEL_PATH))

from convnext import convnext_tiny


OUTPUT_PATH = PROJECT_ROOT / "outputs" / "benchmarks"

SEED = 42

EXPECTED_CIFAR_PARAMETERS = 27_895_012

EXPECTED_IMAGENET_PARAMETERS = 28_589_128

EXPECTED_CIFAR_MACS = 1_452_628_992

EXPECTED_IMAGENET_MACS = 4_455_531_264

# Previously measured TITAN matrix multiplication throughput.
# This is not a measured ConvNeXt execution throughput.

REFERENCE_GPU_TFLOPS = 2.0558

RESOLUTIONS = [32, 64, 96, 128, 224]

BATCH_SIZES = [1, 2, 4, 8, 16, 32, 64]


# ============================================================
# 2. FORMATTING UTILITIES
# ============================================================

def print_header(title):

    print("\n" + "=" * 80)
    print(f"TITAN - {title}")
    print("=" * 80)


def to_mib(num_bytes):

    return num_bytes / 1024**2


def to_millions(value):

    return value / 1e6


def to_billions(value):

    return value / 1e9


# ============================================================
# 3. PARAMETER ANALYSIS
# ============================================================

def analyze_parameters(model):

    total_parameters = sum(
        p.numel()
        for p in model.parameters()
    )

    trainable_parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    frozen_parameters = (
        total_parameters - trainable_parameters
    )

    parameter_bytes = sum(
        p.numel() * p.element_size()
        for p in model.parameters()
    )

    buffer_bytes = sum(
        b.numel() * b.element_size()
        for b in model.buffers()
    )

    return {
        "total_parameters": total_parameters,
        "trainable_parameters": trainable_parameters,
        "frozen_parameters": frozen_parameters,
        "parameter_tensors": len(
            list(model.parameters())
        ),
        "parameter_memory_mib": to_mib(
            parameter_bytes
        ),
        "buffer_memory_mib": to_mib(
            buffer_bytes
        )
    }


# ============================================================
# 4. ARCHITECTURAL COMPONENT CLASSIFICATION
# ============================================================

def build_component_map(model):

    component_map = {}

    backbone = model.backbone

    components = [
        ("Stem", backbone.stem),
        ("Classification Head", model.head)
    ]

    for index, stage in enumerate(backbone.stages):

        components.append(
            (f"Stage {index + 1}", stage)
        )

    # Support either common downsampling attribute name.

    downsampling = getattr(
        backbone,
        "downsample_layers",
        None
    )

    if downsampling is None:

        downsampling = getattr(
            backbone,
            "downsamples",
            None
        )

    if downsampling is None:

        downsampling = getattr(
            backbone,
            "downsampling_layers",
            None
        )

    if downsampling is None:

        downsampling = getattr(
            backbone,
            "downsamplers",
            None
        )

    if downsampling is None:

        raise AttributeError(
            "Could not identify backbone downsampling "
            "layers. Check convnext_backbone.py."
        )

    for index, layer in enumerate(downsampling):

        components.append(
            (f"Downsample {index + 1}", layer)
        )

    for component_name, component in components:

        for module in component.modules():

            component_map[id(module)] = component_name

    return component_map


# ============================================================
# 5. COMPUTATIONAL COMPLEXITY ANALYZER
# ============================================================

class ComplexityAnalyzer:

    def __init__(self, model):

        self.model = model

        self.records = []

        self.handles = []

        self.component_map = build_component_map(
            model
        )

    def calculate_macs(
        self,
        module,
        inputs,
        output
    ):

        if isinstance(module, nn.Conv2d):

            kernel_height, kernel_width = (
                module.kernel_size
            )

            input_channels_per_group = (
                module.in_channels // module.groups
            )

            operations_per_output = (
                kernel_height
                * kernel_width
                * input_channels_per_group
            )

            return (
                output.numel()
                * operations_per_output
            )

        if isinstance(module, nn.Linear):

            # Includes every spatial position when
            # Linear receives an NHWC feature tensor.

            return (
                output.numel()
                * module.in_features
            )

        return 0

    def create_hook(self, module_name):

        def hook(module, inputs, output):

            if not torch.is_tensor(output):

                return

            macs = self.calculate_macs(
                module,
                inputs,
                output
            )

            direct_parameters = sum(
                p.numel()
                for p in module.parameters(
                    recurse=False
                )
            )

            record = {
                "layer_name": module_name,
                "layer_type": (
                    module.__class__.__name__
                ),
                "component": self.component_map.get(
                    id(module),
                    "Other"
                ),
                "input_shape": list(
                    inputs[0].shape
                ),
                "output_shape": list(
                    output.shape
                ),
                "direct_parameters": direct_parameters,
                "macs": int(macs),
                "flops": int(macs * 2),
                "output_elements": output.numel(),
                "output_memory_mib": to_mib(
                    output.numel()
                    * output.element_size()
                )
            }

            self.records.append(record)

        return hook

    def register_hooks(self):

        for name, module in self.model.named_modules():

            if isinstance(
                module,
                (nn.Conv2d, nn.Linear)
            ):

                handle = module.register_forward_hook(
                    self.create_hook(name)
                )

                self.handles.append(handle)

    def remove_hooks(self):

        for handle in self.handles:

            handle.remove()

        self.handles.clear()

    def analyze(
        self,
        image_size,
        batch_size=1
    ):

        self.records.clear()

        device = next(
            self.model.parameters()
        ).device

        previous_training_mode = self.model.training

        self.model.eval()

        self.register_hooks()

        try:

            images = torch.randn(
                batch_size,
                3,
                image_size,
                image_size,
                device=device
            )

            with torch.inference_mode():

                logits = self.model(images)

            if not torch.isfinite(logits).all().item():

                raise RuntimeError(
                    "Non-finite model output."
                )

            if tuple(logits.shape) != (
                batch_size,
                self.model.num_classes
            ):

                raise RuntimeError(
                    "Invalid classification output shape."
                )

        finally:

            self.remove_hooks()

            self.model.train(
                previous_training_mode
            )

        total_macs = sum(
            record["macs"]
            for record in self.records
        )

        return {
            "image_size": image_size,
            "batch_size": batch_size,
            "output_shape": list(logits.shape),
            "total_macs": total_macs,
            "total_flops": total_macs * 2,
            "macs_per_image": (
                total_macs // batch_size
            ),
            "flops_per_image": (
                total_macs * 2 // batch_size
            ),
            "profiled_layer_calls": len(
                self.records
            ),
            "layers": [
                dict(record)
                for record in self.records
            ]
        }


# ============================================================
# 6. STAGE-WISE ANALYSIS
# ============================================================

def analyze_components(model, complexity):

    component_map = build_component_map(model)

    components = defaultdict(
        lambda: {
            "parameters": 0,
            "macs": 0,
            "flops": 0,
            "layer_calls": 0
        }
    )

    # Count direct parameters of every module.
    # This includes LayerNorm and LayerScale gamma.

    seen_parameters = set()

    for module in model.modules():

        component = component_map.get(
            id(module),
            "Other"
        )

        for parameter in module.parameters(
            recurse=False
        ):

            if id(parameter) in seen_parameters:

                continue

            seen_parameters.add(id(parameter))

            components[component]["parameters"] += (
                parameter.numel()
            )

    # Aggregate convolution and linear operations.

    for record in complexity["layers"]:

        component = record["component"]

        components[component]["macs"] += (
            record["macs"]
        )

        components[component]["flops"] += (
            record["flops"]
        )

        components[component]["layer_calls"] += 1

    total_parameters = sum(
        p.numel()
        for p in model.parameters()
    )

    total_macs = complexity["total_macs"]

    results = []

    ordered_components = [
        "Stem",
        "Stage 1",
        "Downsample 1",
        "Stage 2",
        "Downsample 2",
        "Stage 3",
        "Downsample 3",
        "Stage 4",
        "Classification Head",
        "Other"
    ]

    for name in ordered_components:

        if name not in components:

            continue

        data = components[name]

        if (
            data["parameters"] == 0
            and data["macs"] == 0
        ):

            continue

        results.append({
            "component": name,
            **data,
            "parameter_percentage": (
                data["parameters"]
                / total_parameters
                * 100
            ),
            "mac_percentage": (
                data["macs"]
                / total_macs
                * 100
            ),
            "macs_per_parameter": (
                data["macs"] / data["parameters"]
                if data["parameters"] > 0
                else 0
            )
        })

    if sum(
        r["parameters"]
        for r in results
    ) != total_parameters:

        raise RuntimeError(
            "Component parameter aggregation mismatch."
        )

    if sum(
        r["macs"]
        for r in results
    ) != total_macs:

        raise RuntimeError(
            "Component MAC aggregation mismatch."
        )

    return results


# ============================================================
# 7. INDEPENDENT MATHEMATICAL VALIDATION
# ============================================================

def calculate_analytical_macs(
    image_size,
    stem_type,
    num_classes
):

    depths = [3, 3, 9, 3]

    dims = [96, 192, 384, 768]

    if stem_type == "cifar":

        spatial_size = image_size

        stem_kernel = 3

    elif stem_type == "imagenet":

        spatial_size = image_size // 4

        stem_kernel = 4

    else:

        raise ValueError("Unsupported stem type.")

    if spatial_size < 8:

        raise ValueError(
            "Input resolution is too small."
        )

    stem_macs = (
        spatial_size**2
        * 3
        * dims[0]
        * stem_kernel**2
    )

    total_macs = stem_macs

    for index, (depth, channels) in enumerate(
        zip(depths, dims)
    ):

        if index > 0:

            spatial_size //= 2

            downsample_macs = (
                spatial_size**2
                * dims[index - 1]
                * channels
                * 4
            )

            total_macs += downsample_macs

        depthwise_macs = (
            spatial_size**2
            * channels
            * 49
        )

        pointwise_macs = (
            spatial_size**2
            * 8
            * channels**2
        )

        total_macs += depth * (
            depthwise_macs + pointwise_macs
        )

    classifier_macs = (
        dims[-1] * num_classes
    )

    total_macs += classifier_macs

    return total_macs


# ============================================================
# 8. PARAMETER AND COMPUTATION SUMMARY
# ============================================================

def print_model_analysis(
    parameters,
    complexity
):

    print_header("MODEL PARAMETER AND FLOP ANALYSIS")

    print(
        "Total Parameters:",
        f"{parameters['total_parameters']:,}"
    )

    print(
        "Trainable Parameters:",
        f"{parameters['trainable_parameters']:,}"
    )

    print(
        "Frozen Parameters:",
        f"{parameters['frozen_parameters']:,}"
    )

    print(
        "Parameter Tensors:",
        parameters["parameter_tensors"]
    )

    print(
        "Parameter Memory:",
        f"{parameters['parameter_memory_mib']:.4f} MiB"
    )

    print(
        "Buffer Memory:",
        f"{parameters['buffer_memory_mib']:.4f} MiB"
    )

    print(
        "Input Resolution:",
        complexity["image_size"]
    )

    print(
        "Batch Size:",
        complexity["batch_size"]
    )

    print(
        "Profiled Conv/Linear Calls:",
        complexity["profiled_layer_calls"]
    )

    print(
        "Total MACs:",
        f"{complexity['total_macs']:,}"
    )

    print(
        "Total FLOPs:",
        f"{complexity['total_flops']:,}"
    )

    print(
        "GMACs Per Image:",
        f"{to_billions(complexity['macs_per_image']):.6f}"
    )

    print(
        "GFLOPs Per Image:",
        f"{to_billions(complexity['flops_per_image']):.6f}"
    )

    print("Counting Convention: 1 MAC = 2 FLOPs")

    print(
        "Scope: Conv2d and Linear operations only."
    )


# ============================================================
# 9. STAGE-WISE REPORT
# ============================================================

def print_component_analysis(results):

    print_header("STAGE-WISE COMPUTATIONAL ANALYSIS")

    print(
        f"{'Component':<23}"
        f"{'Parameters':>14}"
        f"{'M MACs':>13}"
        f"{'Param %':>11}"
        f"{'MAC %':>10}"
    )

    print("-" * 80)

    for result in results:

        print(
            f"{result['component']:<23}"
            f"{result['parameters']:>14,}"
            f"{to_millions(result['macs']):>13.3f}"
            f"{result['parameter_percentage']:>10.2f}%"
            f"{result['mac_percentage']:>9.2f}%"
        )

    highest_parameters = max(
        results,
        key=lambda r: r["parameters"]
    )

    highest_computation = max(
        results,
        key=lambda r: r["macs"]
    )

    print(
        "\nMost Parameter-Heavy Component:",
        highest_parameters["component"]
    )

    print(
        "Most Computationally Expensive Component:",
        highest_computation["component"]
    )

    print("Component Aggregation: PASSED")


# ============================================================
# 10. LAYER-WISE COMPUTATIONAL ANALYSIS
# ============================================================

def print_layer_analysis(complexity):

    print_header("TOP 10 COMPUTATION-HEAVY LAYERS")

    layers = sorted(
        complexity["layers"],
        key=lambda r: r["macs"],
        reverse=True
    )

    for index, layer in enumerate(
        layers[:10],
        start=1
    ):

        print(
            f"\nRank {index}: "
            f"{layer['layer_name']}"
        )

        print(
            "Layer Type:",
            layer["layer_type"]
        )

        print(
            "Component:",
            layer["component"]
        )

        print(
            "Input Shape:",
            tuple(layer["input_shape"])
        )

        print(
            "Output Shape:",
            tuple(layer["output_shape"])
        )

        print(
            "Parameters:",
            f"{layer['direct_parameters']:,}"
        )

        print(
            "MACs:",
            f"{layer['macs']:,}"
        )

        print(
            "FLOPs:",
            f"{layer['flops']:,}"
        )


# ============================================================
# 11. OPERATION TYPE ANALYSIS
# ============================================================

def analyze_operation_types(complexity):

    results = defaultdict(
        lambda: {
            "layer_calls": 0,
            "macs": 0,
            "flops": 0
        }
    )

    for layer in complexity["layers"]:

        layer_type = layer["layer_type"]

        results[layer_type]["layer_calls"] += 1

        results[layer_type]["macs"] += (
            layer["macs"]
        )

        results[layer_type]["flops"] += (
            layer["flops"]
        )

    print_header("OPERATION TYPE DISTRIBUTION")

    for name, data in results.items():

        percentage = (
            data["macs"]
            / complexity["total_macs"]
            * 100
        )

        data["mac_percentage"] = percentage

        print(f"\nOperation Type: {name}")

        print(
            "Layer Calls:",
            data["layer_calls"]
        )

        print(
            "MACs:",
            f"{data['macs']:,}"
        )

        print(
            "FLOPs:",
            f"{data['flops']:,}"
        )

        print(
            "Computational Share:",
            f"{percentage:.4f}%"
        )

    return dict(results)


# ============================================================
# 12. INPUT RESOLUTION SCALING
# ============================================================

def analyze_resolutions(model, device):

    print_header("INPUT RESOLUTION SCALING")

    results = []

    analyzer = ComplexityAnalyzer(model)

    baseline_macs = calculate_analytical_macs(
        image_size=32,
        stem_type="cifar",
        num_classes=100
    )

    print(
        f"{'Resolution':<14}"
        f"{'GMACs':>12}"
        f"{'GFLOPs':>12}"
        f"{'Multiplier':>14}"
        f"{'Validation':>16}"
    )

    print("-" * 80)

    for resolution in RESOLUTIONS:

        analytical_macs = (
            calculate_analytical_macs(
                image_size=resolution,
                stem_type="cifar",
                num_classes=100
            )
        )

        # Execute smaller resolutions.
        # Larger resolutions use analytical estimates
        # to avoid unnecessary GPU memory pressure.

        if resolution <= 64:

            measured = analyzer.analyze(
                image_size=resolution,
                batch_size=1
            )

            if (
                measured["total_macs"]
                != analytical_macs
            ):

                raise RuntimeError(
                    "Resolution MAC mismatch."
                )

            validation = "Hook verified"

        else:

            validation = "Analytical"

        multiplier = (
            analytical_macs / baseline_macs
        )

        result = {
            "image_size": resolution,
            "stem_type": "cifar",
            "macs": analytical_macs,
            "flops": analytical_macs * 2,
            "baseline_multiplier": multiplier,
            "validation": validation
        }

        results.append(result)

        print(
            f"{str(resolution) + 'x' + str(resolution):<14}"
            f"{to_billions(analytical_macs):>12.4f}"
            f"{to_billions(analytical_macs * 2):>12.4f}"
            f"{multiplier:>13.3f}x"
            f"{validation:>16}"
        )

    return results


# ============================================================
# 13. BATCH SIZE SCALING
# ============================================================

def analyze_batch_scaling(
    flops_per_image
):

    print_header("BATCH SIZE COMPUTATIONAL SCALING")

    results = []

    print(
        f"{'Batch Size':<14}"
        f"{'Forward GFLOPs':>19}"
        f"{'Training GFLOPs*':>21}"
    )

    print("-" * 65)

    for batch_size in BATCH_SIZES:

        forward_flops = (
            flops_per_image * batch_size
        )

        # Rough approximation:
        # Forward + input gradients + weight gradients.

        training_flops = forward_flops * 3

        result = {
            "batch_size": batch_size,
            "forward_flops": forward_flops,
            "estimated_training_flops": (
                training_flops
            )
        }

        results.append(result)

        print(
            f"{batch_size:<14}"
            f"{to_billions(forward_flops):>19.4f}"
            f"{to_billions(training_flops):>21.4f}"
        )

    print(
        "\n*Training FLOPs are a rough 3x approximation."
    )

    print(
        "Optimizer and other operations are excluded."
    )

    print(
        "Batch scaling is analytical, not a VRAM test."
    )

    return results


# ============================================================
# 14. ORIGINAL IMAGENET MODEL COMPARISON
# ============================================================

def compare_imagenet_architecture(
    cifar_parameters,
    cifar_complexity,
    device
):

    print_header("ORIGINAL IMAGENET ARCHITECTURE COMPARISON")

    imagenet_model = convnext_tiny(
        num_classes=1000,
        stem_type="imagenet",
        drop_path_rate=0.1
    ).to(device)

    imagenet_parameters = analyze_parameters(
        imagenet_model
    )

    analyzer = ComplexityAnalyzer(
        imagenet_model
    )

    imagenet_complexity = analyzer.analyze(
        image_size=224,
        batch_size=1
    )

    analytical_macs = calculate_analytical_macs(
        image_size=224,
        stem_type="imagenet",
        num_classes=1000
    )

    if (
        imagenet_parameters["total_parameters"]
        != EXPECTED_IMAGENET_PARAMETERS
    ):

        raise RuntimeError(
            "ImageNet parameter mismatch."
        )

    if (
        imagenet_complexity["total_macs"]
        != analytical_macs
        or analytical_macs
        != EXPECTED_IMAGENET_MACS
    ):

        raise RuntimeError(
            "ImageNet MAC mismatch."
        )

    comparison = {
        "cifar": {
            "image_size": 32,
            "num_classes": 100,
            "parameters": (
                cifar_parameters["total_parameters"]
            ),
            "macs": (
                cifar_complexity["total_macs"]
            ),
            "flops": (
                cifar_complexity["total_flops"]
            )
        },
        "imagenet": {
            "image_size": 224,
            "num_classes": 1000,
            "parameters": (
                imagenet_parameters["total_parameters"]
            ),
            "macs": (
                imagenet_complexity["total_macs"]
            ),
            "flops": (
                imagenet_complexity["total_flops"]
            )
        }
    }

    print(
        f"{'Metric':<25}"
        f"{'TITAN CIFAR':>20}"
        f"{'Original ImageNet':>22}"
    )

    print("-" * 80)

    print(
        f"{'Input Resolution':<25}"
        f"{'32x32':>20}"
        f"{'224x224':>22}"
    )

    print(
        f"{'Output Classes':<25}"
        f"{100:>20}"
        f"{1000:>22}"
    )

    print(
        f"{'Parameters':<25}"
        f"{comparison['cifar']['parameters']:>20,}"
        f"{comparison['imagenet']['parameters']:>22,}"
    )

    print(
        f"{'GMACs':<25}"
        f"{to_billions(comparison['cifar']['macs']):>20.6f}"
        f"{to_billions(comparison['imagenet']['macs']):>22.6f}"
    )

    print(
        f"{'GFLOPs':<25}"
        f"{to_billions(comparison['cifar']['flops']):>20.6f}"
        f"{to_billions(comparison['imagenet']['flops']):>22.6f}"
    )

    parameter_reduction = (
        1
        - comparison["cifar"]["parameters"]
        / comparison["imagenet"]["parameters"]
    ) * 100

    computation_reduction = (
        1
        - comparison["cifar"]["macs"]
        / comparison["imagenet"]["macs"]
    ) * 100

    comparison["parameter_reduction_percentage"] = (
        parameter_reduction
    )

    comparison["computation_reduction_percentage"] = (
        computation_reduction
    )

    print(
        "\nParameter Reduction:",
        f"{parameter_reduction:.4f}%"
    )

    print(
        "Computational Reduction:",
        f"{computation_reduction:.4f}%"
    )

    print("ImageNet Architecture Validation: PASSED")

    del analyzer
    del imagenet_model

    gc.collect()

    if device.type == "cuda":

        torch.cuda.empty_cache()

    return comparison


# ============================================================
# 15. IDEALIZED GPU COMPUTE ESTIMATES
# ============================================================

def estimate_gpu_compute(
    flops_per_image,
    reference_tflops
):

    print_header("IDEALIZED GPU COMPUTE ESTIMATES")

    if (
        not math.isfinite(reference_tflops)
        or reference_tflops <= 0
    ):

        raise ValueError(
            "Reference throughput must be positive."
        )

    reference_flops_per_second = (
        reference_tflops * 1e12
    )

    ideal_forward_seconds = (
        flops_per_image
        / reference_flops_per_second
    )

    ideal_training_seconds = (
        ideal_forward_seconds * 3
    )

    result = {
        "reference_tflops": reference_tflops,
        "ideal_forward_ms": (
            ideal_forward_seconds * 1000
        ),
        "ideal_training_ms": (
            ideal_training_seconds * 1000
        ),
        "ideal_forward_images_per_second": (
            1 / ideal_forward_seconds
        ),
        "ideal_training_images_per_second": (
            1 / ideal_training_seconds
        )
    }

    print(
        "Reference Matrix Multiplication Throughput:",
        f"{reference_tflops:.4f} TFLOPS"
    )

    print(
        "Idealized Forward Compute Time:",
        f"{result['ideal_forward_ms']:.6f} ms/image"
    )

    print(
        "Idealized Training Compute Time:",
        f"{result['ideal_training_ms']:.6f} ms/image"
    )

    print(
        "Idealized Forward Throughput:",
        f"{result['ideal_forward_images_per_second']:.2f} images/sec"
    )

    print(
        "Idealized Training Throughput:",
        f"{result['ideal_training_images_per_second']:.2f} images/sec"
    )

    print(
        "\nThese are arithmetic-only estimates."
    )

    print(
        "They are not measured model performance "
        "or guaranteed hardware limits."
    )

    return result


# ============================================================
# 16. TRAINING MEMORY ESTIMATION
# ============================================================

def estimate_training_memory(parameters):

    print_header("FP32 TRAINING MEMORY ESTIMATION")

    parameter_memory = (
        parameters["parameter_memory_mib"]
    )

    result = {
        "parameters_mib": parameter_memory,
        "gradients_mib": parameter_memory,
        "adamw_first_moment_mib": parameter_memory,
        "adamw_second_moment_mib": parameter_memory,
        "total_tensor_memory_mib": (
            parameter_memory * 4
        )
    }

    for name, value in result.items():

        print(
            f"{name:<30}: {value:.4f} MiB"
        )

    print(
        "\nExcludes activations, temporary buffers,"
    )

    print(
        "CUDA context, allocator overhead and "
        "optimizer step counters."
    )

    return result


# ============================================================
# 17. REPORT EXPORT
# ============================================================

def write_csv(path, records):

    if not records:

        return

    with path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(records[0].keys())
        )

        writer.writeheader()

        writer.writerows(records)


def export_reports(report):

    print_header("COMPLEXITY REPORT EXPORT")

    OUTPUT_PATH.mkdir(
        parents=True,
        exist_ok=True
    )

    timestamp = datetime.now(
        timezone.utc
    ).strftime("%Y%m%dT%H%M%S_%fZ")

    prefix = f"convnext_complexity_{timestamp}"

    json_path = OUTPUT_PATH / f"{prefix}.json"

    layers_path = (
        OUTPUT_PATH / f"{prefix}_layers.csv"
    )

    components_path = (
        OUTPUT_PATH / f"{prefix}_components.csv"
    )

    resolutions_path = (
        OUTPUT_PATH / f"{prefix}_resolutions.csv"
    )

    batches_path = (
        OUTPUT_PATH / f"{prefix}_batches.csv"
    )

    with json_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            allow_nan=False
        )

    write_csv(
        layers_path,
        report["complexity"]["layers"]
    )

    write_csv(
        components_path,
        report["components"]
    )

    write_csv(
        resolutions_path,
        report["resolutions"]
    )

    write_csv(
        batches_path,
        report["batch_scaling"]
    )

    print("JSON Report:", json_path)

    print("Layer Report:", layers_path)

    print("Component Report:", components_path)

    print("Resolution Report:", resolutions_path)

    print("Batch Scaling Report:", batches_path)

    print("Report Export: PASSED")


# ============================================================
# 18. MAIN EXECUTION
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="TITAN ConvNeXt Complexity Analyzer"
    )

    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto"
    )

    parser.add_argument(
        "--skip-imagenet",
        action="store_true"
    )

    parser.add_argument(
        "--reference-tflops",
        type=float,
        default=REFERENCE_GPU_TFLOPS
    )

    args = parser.parse_args()

    torch.manual_seed(SEED)

    if args.device == "auto":

        device = torch.device(
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )

    else:

        device = torch.device(args.device)

    if (
        device.type == "cuda"
        and not torch.cuda.is_available()
    ):

        raise RuntimeError("CUDA is unavailable.")

    print_header("CONVNEXT COMPUTATIONAL ANALYSIS ENGINE")

    print("PyTorch Version:", torch.__version__)

    print("Selected Device:", device)

    print(
        "CUDA Available:",
        torch.cuda.is_available()
    )

    if device.type == "cuda":

        print(
            "GPU:",
            torch.cuda.get_device_name(device)
        )

        torch.cuda.reset_peak_memory_stats(
            device
        )

    model = convnext_tiny(
        num_classes=100,
        stem_type="cifar",
        drop_path_rate=0.1
    ).to(device)

    parameters = analyze_parameters(model)

    analyzer = ComplexityAnalyzer(model)

    complexity = analyzer.analyze(
        image_size=32,
        batch_size=1
    )

    analytical_macs = calculate_analytical_macs(
        image_size=32,
        stem_type="cifar",
        num_classes=100
    )

    if (
        parameters["total_parameters"]
        != EXPECTED_CIFAR_PARAMETERS
    ):

        raise RuntimeError(
            "CIFAR parameter validation failed."
        )

    if (
        complexity["total_macs"]
        != analytical_macs
        or analytical_macs
        != EXPECTED_CIFAR_MACS
    ):

        raise RuntimeError(
            "CIFAR MAC validation failed."
        )

    print_model_analysis(
        parameters,
        complexity
    )

    print("Parameter Validation: PASSED")

    print(
        "Analytical MAC Validation: PASSED"
    )

    components = analyze_components(
        model,
        complexity
    )

    print_component_analysis(components)

    print_layer_analysis(complexity)

    operation_types = analyze_operation_types(
        complexity
    )

    resolutions = analyze_resolutions(
        model,
        device
    )

    batch_scaling = analyze_batch_scaling(
        complexity["flops_per_image"]
    )

    # Release CIFAR model before ImageNet profiling.

    del analyzer
    del model

    gc.collect()

    if device.type == "cuda":

        torch.cuda.empty_cache()

    comparison = None

    if not args.skip_imagenet:

        comparison = compare_imagenet_architecture(
            parameters,
            complexity,
            device
        )

    compute_estimates = estimate_gpu_compute(
        complexity["flops_per_image"],
        args.reference_tflops
    )

    memory_estimates = estimate_training_memory(
        parameters
    )

    gpu_memory = None

    if device.type == "cuda":

        torch.cuda.synchronize(device)

        gpu_memory = {
            "peak_allocated_mib": to_mib(
                torch.cuda.max_memory_allocated(
                    device
                )
            ),
            "peak_reserved_mib": to_mib(
                torch.cuda.max_memory_reserved(
                    device
                )
            )
        }

        print_header("GPU MEMORY STATUS")

        print(
            "Peak Allocated VRAM:",
            f"{gpu_memory['peak_allocated_mib']:.4f} MiB"
        )

        print(
            "Peak Reserved VRAM:",
            f"{gpu_memory['peak_reserved_mib']:.4f} MiB"
        )

    report = {
        "timestamp": datetime.now(
            timezone.utc
        ).isoformat(),
        "architecture": "TITAN ConvNeXt Tiny",
        "device": str(device),
        "pytorch_version": str(torch.__version__),
        "counting_convention": "1 MAC = 2 FLOPs",
        "counting_scope": "Conv2d and Linear only",
        "parameters": parameters,
        "complexity": complexity,
        "components": components,
        "operation_types": operation_types,
        "resolutions": resolutions,
        "batch_scaling": batch_scaling,
        "imagenet_comparison": comparison,
        "gpu_compute_estimates": compute_estimates,
        "training_memory_estimates": memory_estimates,
        "gpu_memory": gpu_memory
    }

    export_reports(report)

    print_header(
        "CONVNEXT COMPUTATIONAL ANALYSIS COMPLETED"
    )


if __name__ == "__main__":

    main()
