
# ============================================================
# PROJECT TITAN
# Phase 7.9 - ConvNeXt Small Implementation
# ============================================================

import argparse
import gc
import time

import torch
import torch.nn as nn

from convnext_backbone import ConvNeXtBackbone


# ============================================================
# 1. ARCHITECTURE CONFIGURATION
# ============================================================

SMALL_DEPTHS = (3, 3, 27, 3)

SMALL_DIMS = (96, 192, 384, 768)

NUM_CLASSES = 100

IMAGE_SIZE = 32

SEED = 42

EXPECTED_PARAMETERS = 49_529_572

EXPECTED_BACKBONE_PARAMETERS = 49_451_136

TINY_PARAMETERS = 27_895_012


# ============================================================
# 2. CONVNEXT SMALL ARCHITECTURE
# ============================================================

class ConvNeXtSmall(nn.Module):

    def __init__(
        self,
        num_classes=100,
        in_channels=3,
        drop_path_rate=0.1,
        layer_scale_init_value=1e-6,
        head_init_scale=1.0,
        stem_type="cifar"
    ):

        super().__init__()

        if num_classes <= 0:
            raise ValueError(
                "num_classes must be positive."
            )

        self.num_classes = num_classes

        self.depths = SMALL_DEPTHS

        self.dims = SMALL_DIMS

        self.stem_type = stem_type

        self.backbone = ConvNeXtBackbone(
            in_channels=in_channels,
            depths=self.depths,
            dims=self.dims,
            drop_path_rate=drop_path_rate,
            layer_scale_init_value=(
                layer_scale_init_value
            ),
            stem_type=stem_type
        )

        self.norm = nn.LayerNorm(
            self.dims[-1],
            eps=1e-6
        )

        self.head = nn.Linear(
            self.dims[-1],
            num_classes
        )

        self.apply(
            self.initialize_weights
        )

        with torch.no_grad():

            self.head.weight.mul_(
                head_init_scale
            )

            self.head.bias.mul_(
                head_init_scale
            )

    @staticmethod
    def initialize_weights(module):

        if isinstance(
            module,
            (nn.Conv2d, nn.Linear)
        ):

            nn.init.trunc_normal_(
                module.weight,
                std=0.02
            )

            if module.bias is not None:

                nn.init.zeros_(
                    module.bias
                )

        elif isinstance(
            module,
            nn.LayerNorm
        ):

            nn.init.ones_(
                module.weight
            )

            nn.init.zeros_(
                module.bias
            )

    def forward_features(self, x):

        x = self.backbone(x)

        x = x.mean(
            dim=(2, 3)
        )

        x = self.norm(x)

        return x

    def forward(self, x):

        x = self.forward_features(x)

        logits = self.head(x)

        return logits


# ============================================================
# 3. MODEL FACTORY
# ============================================================

def convnext_small(
    num_classes=100,
    stem_type="cifar",
    drop_path_rate=0.1,
    **kwargs
):

    return ConvNeXtSmall(
        num_classes=num_classes,
        stem_type=stem_type,
        drop_path_rate=drop_path_rate,
        **kwargs
    )


# ============================================================
# 4. GENERAL UTILITIES
# ============================================================

def print_header(title):

    print("\n" + "=" * 80)

    print(f"TITAN - {title}")

    print("=" * 80)


def to_mib(value):

    return value / 1024**2


def count_parameters(module):

    total = sum(
        parameter.numel()
        for parameter in module.parameters()
    )

    trainable = sum(
        parameter.numel()
        for parameter in module.parameters()
        if parameter.requires_grad
    )

    return total, trainable


def synchronize(device):

    if device.type == "cuda":

        torch.cuda.synchronize(device)


def validate_finite(tensor, name):

    if not torch.isfinite(tensor).all().item():

        raise RuntimeError(
            f"Non-finite values detected: {name}"
        )


# ============================================================
# 5. PARAMETER ANALYSIS
# ============================================================

def inspect_parameters(model):

    print_header(
        "CONVNEXT SMALL PARAMETER ANALYSIS"
    )

    total, trainable = count_parameters(
        model
    )

    backbone_total, _ = count_parameters(
        model.backbone
    )

    norm_total, _ = count_parameters(
        model.norm
    )

    head_total, _ = count_parameters(
        model.head
    )

    stem_total, _ = count_parameters(
        model.backbone.stem
    )

    print("Stem Parameters:", f"{stem_total:,}")

    print("\nStage Parameters:")

    for index, stage in enumerate(
        model.backbone.stages
    ):

        parameters, _ = count_parameters(
            stage
        )

        expected = (
            SMALL_DEPTHS[index]
            * (
                8 * SMALL_DIMS[index] ** 2
                + 58 * SMALL_DIMS[index]
            )
        )

        if parameters != expected:

            raise RuntimeError(
                f"Stage {index + 1} "
                "parameter mismatch."
            )

        print(
            f"Stage {index + 1}: "
            f"{parameters:,}"
        )

    print("\nDownsampling Parameters:")

    for index, layer in enumerate(
        model.backbone.downsample_layers
    ):

        parameters, _ = count_parameters(
            layer
        )

        print(
            f"Downsample {index + 1}: "
            f"{parameters:,}"
        )

    print(
        "\nBackbone Parameters:",
        f"{backbone_total:,}"
    )

    print(
        "Final Normalization:",
        f"{norm_total:,}"
    )

    print(
        "Classification Head:",
        f"{head_total:,}"
    )

    print(
        "Total Parameters:",
        f"{total:,}"
    )

    print(
        "Trainable Parameters:",
        f"{trainable:,}"
    )

    if total != EXPECTED_PARAMETERS:

        raise RuntimeError(
            "Total parameter count mismatch."
        )

    if backbone_total != (
        EXPECTED_BACKBONE_PARAMETERS
    ):

        raise RuntimeError(
            "Backbone parameter count mismatch."
        )

    if total != trainable:

        raise RuntimeError(
            "Unexpected frozen parameters."
        )

    parameter_memory = to_mib(
        sum(
            parameter.numel()
            * parameter.element_size()
            for parameter in model.parameters()
        )
    )

    parameter_increase = (
        total - TINY_PARAMETERS
    )

    increase_percentage = (
        parameter_increase
        / TINY_PARAMETERS
        * 100
    )

    print(
        "\nFP32 Parameter Memory:",
        f"{parameter_memory:.4f} MiB"
    )

    print(
        "Estimated Fixed AdamW Tensor Memory:",
        f"{parameter_memory * 4:.4f} MiB"
    )

    print(
        "Additional Parameters Over Tiny:",
        f"{parameter_increase:,}"
    )

    print(
        "Parameter Increase:",
        f"{increase_percentage:.2f}%"
    )

    print("\nParameter Validation: PASSED")


# ============================================================
# 6. ARCHITECTURE VALIDATION
# ============================================================

def validate_architecture(model, device):

    print_header(
        "CONVNEXT SMALL ARCHITECTURE VALIDATION"
    )

    model.eval()

    images = torch.randn(
        2,
        3,
        IMAGE_SIZE,
        IMAGE_SIZE,
        device=device
    )

    expected_shapes = {

        "stem": (2, 96, 32, 32),

        "stage_1": (2, 96, 32, 32),

        "downsample_1": (2, 192, 16, 16),

        "stage_2": (2, 192, 16, 16),

        "downsample_2": (2, 384, 8, 8),

        "stage_3": (2, 384, 8, 8),

        "downsample_3": (2, 768, 4, 4),

        "stage_4": (2, 768, 4, 4)
    }

    with torch.inference_mode():

        output, features = (
            model.backbone.forward_features(
                images,
                return_intermediates=True
            )
        )

        for name, expected in (
            expected_shapes.items()
        ):

            actual = tuple(
                features[name].shape
            )

            if actual != expected:

                raise RuntimeError(
                    f"{name}: "
                    f"{actual} != {expected}"
                )

            validate_finite(
                features[name],
                name
            )

            print(
                f"{name:<20}: {actual}"
            )

        pooled = model.forward_features(
            images
        )

        logits = model(images)

        if tuple(pooled.shape) != (2, 768):

            raise RuntimeError(
                "Invalid pooled feature shape."
            )

        if tuple(logits.shape) != (2, 100):

            raise RuntimeError(
                "Invalid classifier output shape."
            )

        validate_finite(
            pooled,
            "pooled features"
        )

        validate_finite(
            logits,
            "logits"
        )

    print(
        "\nFinal Backbone Output:",
        tuple(output.shape)
    )

    print(
        "Pooled Feature Shape:",
        tuple(pooled.shape)
    )

    print(
        "Classification Output:",
        tuple(logits.shape)
    )

    print(
        "Total ConvNeXt Blocks:",
        sum(model.depths)
    )

    print("\nArchitecture Validation: PASSED")


# ============================================================
# 7. STOCHASTIC DEPTH VALIDATION
# ============================================================

def validate_stochastic_depth(model):

    print_header(
        "STOCHASTIC DEPTH VALIDATION"
    )

    rates = []

    for stage in model.backbone.stages:

        for block in stage.blocks:

            rates.append(
                block.drop_path.drop_prob
            )

    expected = torch.linspace(
        0,
        model.backbone.drop_path_rate,
        sum(SMALL_DEPTHS)
    )

    actual = torch.tensor(rates)

    torch.testing.assert_close(
        actual,
        expected
    )

    if len(rates) != 36:

        raise RuntimeError(
            "Expected 36 stochastic depth rates."
        )

    print("Total Blocks:", len(rates))

    print(
        "Minimum Drop Path Rate:",
        f"{min(rates):.6f}"
    )

    print(
        "Maximum Drop Path Rate:",
        f"{max(rates):.6f}"
    )

    print(
        "Stochastic Depth Validation: PASSED"
    )


# ============================================================
# 8. EVALUATION DETERMINISM
# ============================================================

def validate_evaluation(model, device):

    print_header(
        "EVALUATION DETERMINISM"
    )

    model.eval()

    images = torch.randn(
        2,
        3,
        IMAGE_SIZE,
        IMAGE_SIZE,
        device=device
    )

    with torch.inference_mode():

        output_one = model(images)

        output_two = model(images)

    torch.testing.assert_close(
        output_one,
        output_two,
        rtol=1e-5,
        atol=1e-6
    )

    difference = (
        output_one - output_two
    ).abs().max().item()

    print(
        "Maximum Output Difference:",
        difference
    )

    print(
        "Evaluation Determinism: PASSED"
    )


# ============================================================
# 9. GRADIENT VALIDATION
# ============================================================

def validate_gradients(model):

    gradient_tensors = 0

    gradient_elements = 0

    squared_norms = []

    for name, parameter in (
        model.named_parameters()
    ):

        if not parameter.requires_grad:

            continue

        if parameter.grad is None:

            raise RuntimeError(
                f"Missing gradient: {name}"
            )

        validate_finite(
            parameter.grad,
            name
        )

        gradient_tensors += 1

        gradient_elements += (
            parameter.grad.numel()
        )

        squared_norms.append(
            parameter.grad.detach()
            .norm()
            .square()
        )

    if gradient_elements != (
        EXPECTED_PARAMETERS
    ):

        raise RuntimeError(
            "Gradient coverage mismatch."
        )

    global_norm = (
        torch.stack(squared_norms)
        .sum()
        .sqrt()
        .item()
    )

    return (
        gradient_tensors,
        gradient_elements,
        global_norm
    )


# ============================================================
# 10. FULL TRAINING STEP VALIDATION
# ============================================================

def validate_training(
    model,
    device,
    batch_size,
    iterations
):

    print_header(
        "CONVNEXT SMALL TRAINING VALIDATION"
    )

    model.train()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-4,
        weight_decay=0.05,
        foreach=False
    )

    criterion = nn.CrossEntropyLoss()

    images = torch.randn(
        batch_size,
        3,
        IMAGE_SIZE,
        IMAGE_SIZE,
        device=device,
        dtype=torch.float32
    )

    labels = torch.randint(
        0,
        NUM_CLASSES,
        (batch_size,),
        device=device,
        dtype=torch.long
    )

    if device.type == "cuda":

        torch.cuda.reset_peak_memory_stats(
            device
        )

    original_head = (
        model.head.weight
        .detach()
        .clone()
    )

    # First complete optimizer update.

    optimizer.zero_grad(
        set_to_none=True
    )

    logits = model(images)

    loss = criterion(
        logits,
        labels
    )

    validate_finite(
        loss,
        "training loss"
    )

    loss.backward()

    (
        gradient_tensors,
        gradient_elements,
        gradient_norm
    ) = validate_gradients(model)

    optimizer.step()

    synchronize(device)

    head_difference = (
        model.head.weight.detach()
        - original_head
    ).abs().max().item()

    if head_difference <= 0:

        raise RuntimeError(
            "Optimizer did not update "
            "classifier weights."
        )

    print("Physical Batch:", batch_size)

    print("Precision: FP32")

    print(
        "Logits Shape:",
        tuple(logits.shape)
    )

    print(
        "Initial Training Loss:",
        f"{loss.item():.6f}"
    )

    print(
        "Gradient Tensors:",
        gradient_tensors
    )

    print(
        "Gradient Elements:",
        f"{gradient_elements:,}"
    )

    print(
        "Global Gradient Norm:",
        f"{gradient_norm:.6f}"
    )

    print(
        "Maximum Classifier Weight Update:",
        f"{head_difference:.8f}"
    )

    print("Backward Validation: PASSED")

    print("Optimizer Update: PASSED")

    del original_head
    del logits
    del loss

    optimizer.zero_grad(
        set_to_none=True
    )

    # --------------------------------------------------------
    # Short steady-state training benchmark
    # --------------------------------------------------------

    if device.type == "cuda":

        torch.cuda.reset_peak_memory_stats(
            device
        )

    latencies = []

    minimum_free_mib = float("inf")

    print("\nMeasured Training Iterations:")

    for index in range(iterations):

        optimizer.zero_grad(
            set_to_none=True
        )

        synchronize(device)

        start = time.perf_counter()

        logits = model(images)

        loss = criterion(
            logits,
            labels
        )

        loss.backward()

        optimizer.step()

        synchronize(device)

        elapsed = (
            time.perf_counter() - start
        )

        validate_finite(
            loss,
            "benchmark loss"
        )

        latencies.append(elapsed)

        print(
            f"Iteration {index + 1:02d} | "
            f"Loss: {loss.item():.6f} | "
            f"Time: {elapsed * 1000:.2f} ms"
        )

        if device.type == "cuda":

            free_memory, _ = (
                torch.cuda.mem_get_info(device)
            )

            minimum_free_mib = min(
                minimum_free_mib,
                to_mib(free_memory)
            )

        del logits
        del loss

    validate_gradients(model)

    for name, parameter in (
        model.named_parameters()
    ):

        validate_finite(
            parameter,
            name
        )

    total_seconds = sum(latencies)

    mean_latency = (
        total_seconds / iterations
    )

    throughput = (
        batch_size * iterations
        / total_seconds
    )

    print("\nTraining Performance:")

    print(
        "Mean Iteration Latency:",
        f"{mean_latency * 1000:.4f} ms"
    )

    print(
        "Training Throughput:",
        f"{throughput:.2f} images/sec"
    )

    if device.type == "cuda":

        peak_allocated = to_mib(
            torch.cuda.max_memory_allocated(
                device
            )
        )

        peak_reserved = to_mib(
            torch.cuda.max_memory_reserved(
                device
            )
        )

        print(
            "Peak Allocated VRAM:",
            f"{peak_allocated:.2f} MiB"
        )

        print(
            "Peak Reserved VRAM:",
            f"{peak_reserved:.2f} MiB"
        )

        print(
            "Minimum Sampled Free VRAM:",
            f"{minimum_free_mib:.2f} MiB"
        )

    print(
        "Final Numerical Validation: PASSED"
    )

    optimizer.zero_grad(
        set_to_none=True
    )


# ============================================================
# 11. MAIN EXECUTION
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "TITAN ConvNeXt Small Validation"
        )
    )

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

    if (
        args.batch_size <= 0
        or args.iterations <= 0
    ):

        parser.error(
            "Arguments must be positive."
        )

    if not torch.cuda.is_available():

        raise RuntimeError(
            "CUDA is required for this validation."
        )

    torch.manual_seed(SEED)

    torch.cuda.manual_seed_all(SEED)

    device = torch.device("cuda:0")

    torch.backends.cudnn.benchmark = False

    print_header(
        "CONVNEXT SMALL IMPLEMENTATION"
    )

    print("PyTorch:", torch.__version__)

    print("Device:", device)

    print(
        "GPU:",
        torch.cuda.get_device_name(device)
    )

    free_memory, total_memory = (
        torch.cuda.mem_get_info(device)
    )

    print(
        "Total VRAM:",
        f"{to_mib(total_memory):.2f} MiB"
    )

    print(
        "Free VRAM:",
        f"{to_mib(free_memory):.2f} MiB"
    )

    print("Architecture Depths:", SMALL_DEPTHS)

    print("Channel Dimensions:", SMALL_DIMS)

    model = None

    try:

        model = convnext_small(
            num_classes=NUM_CLASSES,
            stem_type="cifar",
            drop_path_rate=0.1
        ).to(
            device=device,
            dtype=torch.float32
        )

        inspect_parameters(model)

        validate_architecture(
            model,
            device
        )

        validate_stochastic_depth(
            model
        )

        validate_evaluation(
            model,
            device
        )

        validate_training(
            model,
            device,
            batch_size=args.batch_size,
            iterations=args.iterations
        )

    except torch.cuda.OutOfMemoryError:

        print(
            "\nCUDA OOM detected. "
            "Retry with a smaller batch size."
        )

        raise

    finally:

        del model

        gc.collect()

        torch.cuda.empty_cache()

    print_header(
        "CONVNEXT SMALL FINAL SUMMARY"
    )

    print("Architecture: ConvNeXt Small")

    print("Total Blocks: 36")

    print(
        "Total Parameters:",
        f"{EXPECTED_PARAMETERS:,}"
    )

    print("Parameter Validation: PASSED")

    print("Architecture Validation: PASSED")

    print("Forward Validation: PASSED")

    print("Backward Validation: PASSED")

    print("Optimizer Validation: PASSED")

    print("Evaluation Validation: PASSED")

    print(
        "\nTITAN - CONVNEXT SMALL "
        "IMPLEMENTATION COMPLETED"
    )


if __name__ == "__main__":

    main()
