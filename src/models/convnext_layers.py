
# ============================================================
# PROJECT TITAN
# Phase 7.2 - ConvNeXt Stem and Downsampling Layers
# ============================================================

import torch
import torch.nn as nn

from convnext_blocks import count_parameters


# ============================================================
# 1. CHANNEL-WISE 2D LAYER NORMALIZATION
# ============================================================

class LayerNorm2d(nn.Module):

    def __init__(self, num_channels, eps=1e-6):

        super().__init__()

        if num_channels <= 0:
            raise ValueError("Channels must be positive.")

        self.num_channels = num_channels
        self.eps = eps

        self.weight = nn.Parameter(
            torch.ones(num_channels)
        )

        self.bias = nn.Parameter(
            torch.zeros(num_channels)
        )

    def forward(self, x):

        if x.ndim != 4:
            raise ValueError("Expected an NCHW tensor.")

        if x.shape[1] != self.num_channels:
            raise ValueError("Channel dimension mismatch.")

        mean = x.mean(dim=1, keepdim=True)

        variance = (
            (x - mean).square()
            .mean(dim=1, keepdim=True)
        )

        x = (x - mean) * torch.rsqrt(
            variance + self.eps
        )

        weight = self.weight.view(1, -1, 1, 1)
        bias = self.bias.view(1, -1, 1, 1)

        return x * weight + bias


# ============================================================
# 2. CONVNEXT STEM
# ============================================================

class ConvNeXtStem(nn.Module):

    def __init__(
        self,
        in_channels=3,
        out_channels=96,
        stem_type="cifar"
    ):

        super().__init__()

        self.stem_type = stem_type

        if stem_type == "cifar":

            kernel_size = 3
            stride = 1
            padding = 1

        elif stem_type == "imagenet":

            kernel_size = 4
            stride = 4
            padding = 0

        else:

            raise ValueError(
                f"Unsupported stem type: {stem_type}"
            )

        self.conv = nn.Conv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            bias=True
        )

        self.norm = LayerNorm2d(out_channels)

    def forward(self, x):

        x = self.conv(x)
        x = self.norm(x)

        return x


# ============================================================
# 3. LEARNABLE DOWNSAMPLING LAYER
# ============================================================

class DownsampleLayer(nn.Module):

    def __init__(self, in_channels, out_channels):

        super().__init__()

        self.norm = LayerNorm2d(in_channels)

        self.conv = nn.Conv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=2,
            stride=2,
            padding=0,
            bias=True
        )

    def forward(self, x):

        x = self.norm(x)
        x = self.conv(x)

        return x


# ============================================================
# 4. GRADIENT VALIDATION
# ============================================================

def validate_gradients(module, input_tensor):

    if input_tensor.grad is None:
        raise RuntimeError("Input gradient missing.")

    if not torch.isfinite(input_tensor.grad).all().item():
        raise RuntimeError("Invalid input gradient.")

    for name, parameter in module.named_parameters():

        if parameter.grad is None:
            raise RuntimeError(
                f"Missing gradient: {name}"
            )

        if not torch.isfinite(parameter.grad).all().item():
            raise RuntimeError(
                f"Invalid gradient: {name}"
            )

    print("Gradient Validation: PASSED")


# ============================================================
# 5. LAYERNORM VALIDATION
# ============================================================

def validate_layernorm(device):

    print("\n" + "=" * 65)
    print("TITAN - LAYERNORM2D VALIDATION")
    print("=" * 65)

    channels = 96

    custom_norm = LayerNorm2d(channels).to(device)

    reference_norm = nn.LayerNorm(
        channels,
        eps=1e-6
    ).to(device)

    x = torch.randn(
        2, channels, 32, 32,
        device=device,
        requires_grad=True
    )

    output = custom_norm(x)

    reference_output = reference_norm(
        x.detach().permute(0, 2, 3, 1)
    ).permute(0, 3, 1, 2)

    torch.testing.assert_close(
        output.detach(),
        reference_output,
        rtol=1e-5,
        atol=1e-6
    )

    channel_means = output.mean(dim=1)

    channel_variances = output.var(
        dim=1,
        unbiased=False
    )

    print("Input Shape:", tuple(x.shape))
    print("Output Shape:", tuple(output.shape))

    print(
        "Maximum Absolute Channel Mean:",
        channel_means.abs().max().item()
    )

    print(
        "Average Channel Variance:",
        channel_variances.mean().item()
    )

    print(
        "Maximum Reference Difference:",
        (output - reference_output).abs().max().item()
    )

    print("PyTorch Reference Comparison: PASSED")

    loss = output.square().mean()
    loss.backward()

    validate_gradients(custom_norm, x)

    total, _ = count_parameters(custom_norm)

    print("Total Parameters:", total)

    if total != 2 * channels:
        raise RuntimeError("LayerNorm parameter mismatch.")

    print("LayerNorm2d Validation: PASSED")


# ============================================================
# 6. GENERIC LAYER VALIDATION
# ============================================================

def validate_layer(
    module,
    input_shape,
    expected_shape,
    expected_parameters,
    name,
    device
):

    print("\n" + "=" * 65)
    print(f"TITAN - {name.upper()}")
    print("=" * 65)

    module = module.to(device)
    module.train()

    x = torch.randn(
        *input_shape,
        device=device,
        requires_grad=True
    )

    output = module(x)

    print("Input Shape:", tuple(x.shape))
    print("Output Shape:", tuple(output.shape))
    print("Output Device:", output.device)
    print("Output Dtype:", output.dtype)

    if tuple(output.shape) != expected_shape:

        raise RuntimeError(
            f"Expected {expected_shape}, "
            f"received {tuple(output.shape)}"
        )

    if not torch.isfinite(output).all().item():
        raise RuntimeError("Non-finite output detected.")

    print("Forward Propagation: PASSED")

    loss = output.square().mean()
    loss.backward()

    print("Backward Propagation: PASSED")

    validate_gradients(module, x)

    total, trainable = count_parameters(module)

    print("Total Parameters:", f"{total:,}")
    print("Trainable Parameters:", f"{trainable:,}")

    print(
        "Expected Parameters:",
        f"{expected_parameters:,}"
    )

    if total != expected_parameters:
        raise RuntimeError("Parameter count mismatch.")

    print("Parameter Validation: PASSED")

    return total


# ============================================================
# 7. STEM VALIDATION
# ============================================================

def validate_stems(device):

    cifar_parameters = validate_layer(
        module=ConvNeXtStem(
            in_channels=3,
            out_channels=96,
            stem_type="cifar"
        ),
        input_shape=(2, 3, 32, 32),
        expected_shape=(2, 96, 32, 32),
        expected_parameters=3 * 96 * 3 * 3 + 3 * 96,
        name="CIFAR Stem Validation",
        device=device
    )

    imagenet_parameters = validate_layer(
        module=ConvNeXtStem(
            in_channels=3,
            out_channels=96,
            stem_type="imagenet"
        ),
        input_shape=(2, 3, 224, 224),
        expected_shape=(2, 96, 56, 56),
        expected_parameters=3 * 96 * 4 * 4 + 3 * 96,
        name="ImageNet Stem Validation",
        device=device
    )

    return cifar_parameters, imagenet_parameters


# ============================================================
# 8. DOWNSAMPLING VALIDATION
# ============================================================

def validate_downsampling(device):

    configurations = [
        (96, 192, 32),
        (192, 384, 16),
        (384, 768, 8)
    ]

    results = []

    for stage, (in_dim, out_dim, size) in enumerate(
        configurations,
        start=1
    ):

        expected_parameters = (
            2 * in_dim
            + 4 * in_dim * out_dim
            + out_dim
        )

        parameters = validate_layer(
            module=DownsampleLayer(
                in_channels=in_dim,
                out_channels=out_dim
            ),
            input_shape=(2, in_dim, size, size),
            expected_shape=(
                2, out_dim, size // 2, size // 2
            ),
            expected_parameters=expected_parameters,
            name=f"Downsampling Layer {stage}",
            device=device
        )

        results.append(parameters)

    return results


# ============================================================
# 9. CONNECTED FEATURE PIPELINE
# ============================================================

def validate_feature_pipeline(device):

    print("\n" + "=" * 65)
    print("TITAN - CONNECTED FEATURE PIPELINE")
    print("=" * 65)

    pipeline = nn.Sequential(
        ConvNeXtStem(stem_type="cifar"),
        DownsampleLayer(96, 192),
        DownsampleLayer(192, 384),
        DownsampleLayer(384, 768)
    ).to(device)

    pipeline.train()

    x = torch.randn(
        2, 3, 32, 32,
        device=device,
        requires_grad=True
    )

    print("Original Input:", tuple(x.shape))

    output = x

    layer_names = [
        "Stem",
        "Downsample 1",
        "Downsample 2",
        "Downsample 3"
    ]

    for name, layer in zip(layer_names, pipeline):

        output = layer(output)

        print(
            f"{name:<18}:",
            tuple(output.shape)
        )

    if tuple(output.shape) != (2, 768, 4, 4):
        raise RuntimeError("Invalid pipeline output shape.")

    if not torch.isfinite(output).all().item():
        raise RuntimeError("Invalid pipeline output.")

    loss = output.square().mean()
    loss.backward()

    validate_gradients(pipeline, x)

    total, trainable = count_parameters(pipeline)

    print("Final Feature Shape:", tuple(output.shape))
    print("Pipeline Parameters:", f"{total:,}")
    print("Trainable Parameters:", f"{trainable:,}")

    print("Connected Feature Pipeline: PASSED")

    return total


# ============================================================
# 10. ARCHITECTURE PARAMETER SUMMARY
# ============================================================

def print_parameter_summary(
    cifar_stem_parameters,
    imagenet_stem_parameters,
    downsample_parameters,
    pipeline_parameters
):

    print("\n" + "=" * 65)
    print("TITAN - ARCHITECTURE PARAMETER SUMMARY")
    print("=" * 65)

    block_parameters = sum(
        depth * (8 * dim**2 + 58 * dim)
        for depth, dim in zip(
            [3, 3, 9, 3],
            [96, 192, 384, 768]
        )
    )

    print(
        "CIFAR Stem:",
        f"{cifar_stem_parameters:,}"
    )

    print(
        "ImageNet Stem:",
        f"{imagenet_stem_parameters:,}"
    )

    for index, parameters in enumerate(
        downsample_parameters,
        start=1
    ):

        print(
            f"Downsample {index}:",
            f"{parameters:,}"
        )

    expected_pipeline = (
        cifar_stem_parameters
        + sum(downsample_parameters)
    )

    if pipeline_parameters != expected_pipeline:
        raise RuntimeError("Pipeline parameter mismatch.")

    backbone_parameters = (
        block_parameters + pipeline_parameters
    )

    final_norm_parameters = 2 * 768

    classifier_parameters = 768 * 100 + 100

    projected_total = (
        backbone_parameters
        + final_norm_parameters
        + classifier_parameters
    )

    print(
        "\nCombined ConvNeXt Blocks:",
        f"{block_parameters:,}"
    )

    print(
        "Stem and Downsampling:",
        f"{pipeline_parameters:,}"
    )

    print(
        "Backbone Parameter Total:",
        f"{backbone_parameters:,}"
    )

    print(
        "Projected Final Normalization:",
        f"{final_norm_parameters:,}"
    )

    print(
        "Projected Classification Head:",
        f"{classifier_parameters:,}"
    )

    print(
        "\nProjected TITAN ConvNeXt Tiny Parameters:",
        f"{projected_total:,}"
    )

    print(
        f"Projected FP32 Parameter Memory: "
        f"{projected_total * 4 / 1024**2:.4f} MiB"
    )

    print(
        "Note: Complete model assembly is pending."
    )


# ============================================================
# 11. MAIN EXECUTION
# ============================================================

def main():

    torch.manual_seed(42)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("=" * 65)
    print("TITAN - CONVNEXT STEM AND DOWNSAMPLING ENGINE")
    print("=" * 65)

    print("PyTorch Version:", torch.__version__)
    print("Selected Device:", device)

    if device.type == "cuda":

        print(
            "GPU:",
            torch.cuda.get_device_name(device)
        )

        torch.cuda.reset_peak_memory_stats(device)

    validate_layernorm(device)

    cifar_params, imagenet_params = validate_stems(
        device
    )

    downsample_params = validate_downsampling(
        device
    )

    pipeline_params = validate_feature_pipeline(
        device
    )

    print_parameter_summary(
        cifar_params,
        imagenet_params,
        downsample_params,
        pipeline_params
    )

    if device.type == "cuda":

        torch.cuda.synchronize(device)

        print(
            "\nPeak Allocated VRAM:",
            f"{torch.cuda.max_memory_allocated(device) / 1024**2:.4f} MiB"
        )

        print(
            "Peak Reserved VRAM:",
            f"{torch.cuda.max_memory_reserved(device) / 1024**2:.4f} MiB"
        )

    print("\n" + "=" * 65)
    print("TITAN - STEM AND DOWNSAMPLING VALIDATION COMPLETED")
    print("=" * 65)


if __name__ == "__main__":

    main()
