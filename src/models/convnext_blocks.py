
# ============================================================
# PROJECT TITAN
# Phase 7.1 - ConvNeXt Fundamental Building Blocks
# ============================================================

import torch
import torch.nn as nn


# ============================================================
# 1. STOCHASTIC DEPTH
# ============================================================

class DropPath(nn.Module):

    def __init__(self, drop_prob=0.0):

        super().__init__()

        if not 0.0 <= drop_prob < 1.0:
            raise ValueError("Invalid drop probability.")

        self.drop_prob = drop_prob

    def forward(self, x):

        if not self.training or self.drop_prob == 0.0:
            return x

        keep_prob = 1.0 - self.drop_prob

        shape = (x.shape[0],) + (1,) * (x.ndim - 1)

        mask = x.new_empty(shape).bernoulli_(keep_prob)

        return x * mask / keep_prob


# ============================================================
# 2. CONVNEXT BLOCK
# ============================================================

class ConvNeXtBlock(nn.Module):

    def __init__(
        self,
        dim,
        drop_path=0.0,
        layer_scale_init_value=1e-6
    ):

        super().__init__()

        if dim <= 0:
            raise ValueError("Dimension must be positive.")

        self.dim = dim

        self.depthwise_conv = nn.Conv2d(
            in_channels=dim,
            out_channels=dim,
            kernel_size=7,
            padding=3,
            groups=dim,
            bias=True
        )

        self.norm = nn.LayerNorm(
            dim,
            eps=1e-6
        )

        self.pointwise_expand = nn.Linear(
            dim,
            4 * dim
        )

        self.activation = nn.GELU()

        self.pointwise_project = nn.Linear(
            4 * dim,
            dim
        )

        if layer_scale_init_value > 0:

            self.gamma = nn.Parameter(
                torch.full(
                    (dim,),
                    layer_scale_init_value
                )
            )

        else:

            self.register_parameter("gamma", None)

        self.drop_path = DropPath(drop_path)

    def forward(self, x):

        residual = x

        # Spatial feature extraction
        x = self.depthwise_conv(x)

        # NCHW -> NHWC
        x = x.permute(0, 2, 3, 1)

        # Channel normalization
        x = self.norm(x)

        # Inverted bottleneck
        x = self.pointwise_expand(x)
        x = self.activation(x)
        x = self.pointwise_project(x)

        # Learnable residual scaling
        if self.gamma is not None:
            x = x * self.gamma

        # NHWC -> NCHW
        x = x.permute(0, 3, 1, 2)

        # Residual connection
        return residual + self.drop_path(x)


# ============================================================
# 3. PARAMETER ANALYSIS
# ============================================================

def count_parameters(model):

    total = sum(
        p.numel()
        for p in model.parameters()
    )

    trainable = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    return total, trainable


def expected_block_parameters(dim):

    # Includes biases, LayerNorm and LayerScale
    return 8 * dim**2 + 58 * dim


def inspect_parameters(model):

    print("\nParameter Distribution:")
    print("-" * 65)

    for name, parameter in model.named_parameters():

        print(
            f"{name:<32}"
            f"{str(tuple(parameter.shape)):<20}"
            f"{parameter.numel():>12,}"
        )

    parameter_bytes = sum(
        p.numel() * p.element_size()
        for p in model.parameters()
    )

    print(
        f"\nParameter Memory: "
        f"{parameter_bytes / 1024**2:.6f} MiB"
    )


# ============================================================
# 4. CONVNEXT BLOCK VALIDATION
# ============================================================

def validate_block(dim, spatial_size, device):

    print("\n" + "=" * 65)
    print(f"TITAN - CONVNEXT BLOCK | DIM={dim}")
    print("=" * 65)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    block = ConvNeXtBlock(
        dim=dim,
        drop_path=0.0,
        layer_scale_init_value=1e-6
    ).to(device)

    block.train()

    x = torch.randn(
        2,
        dim,
        spatial_size,
        spatial_size,
        device=device,
        requires_grad=True
    )

    output = block(x)

    print("Input Shape:", tuple(x.shape))
    print("Output Shape:", tuple(output.shape))
    print("Output Dtype:", output.dtype)
    print("Output Device:", output.device)

    if output.shape != x.shape:
        raise RuntimeError("Residual shape mismatch.")

    if not torch.isfinite(output).all().item():
        raise RuntimeError("Invalid forward output.")

    print("Forward Propagation: PASSED")

    # Synthetic loss for backward validation
    loss = output.square().mean()

    loss.backward()

    if x.grad is None:
        raise RuntimeError("Input gradient missing.")

    if not torch.isfinite(x.grad).all().item():
        raise RuntimeError("Invalid input gradient.")

    for name, parameter in block.named_parameters():

        if parameter.grad is None:
            raise RuntimeError(
                f"Missing gradient: {name}"
            )

        if not torch.isfinite(parameter.grad).all().item():
            raise RuntimeError(
                f"Invalid gradient: {name}"
            )

    print("Synthetic Loss:", loss.item())
    print("Backward Propagation: PASSED")
    print("Gradient Validation: PASSED")

    total, trainable = count_parameters(block)

    expected = expected_block_parameters(dim)

    print("Total Parameters:", f"{total:,}")
    print("Trainable Parameters:", f"{trainable:,}")
    print("Expected Parameters:", f"{expected:,}")

    if total != expected:
        raise RuntimeError("Parameter count mismatch.")

    print("Parameter Count Validation: PASSED")

    if dim == 96:
        inspect_parameters(block)

    # Evaluation consistency
    block.eval()

    with torch.inference_mode():

        output_1 = block(x.detach())
        output_2 = block(x.detach())

    torch.testing.assert_close(
        output_1,
        output_2,
        rtol=1e-5,
        atol=1e-6
    )

    print("Evaluation Consistency: PASSED")

    if device.type == "cuda":

        torch.cuda.synchronize(device)

        peak_allocated = (
            torch.cuda.max_memory_allocated(device)
        )

        peak_reserved = (
            torch.cuda.max_memory_reserved(device)
        )

        print(
            f"Peak Allocated VRAM: "
            f"{peak_allocated / 1024**2:.4f} MiB"
        )

        print(
            f"Peak Reserved VRAM: "
            f"{peak_reserved / 1024**2:.4f} MiB"
        )

    return total


# ============================================================
# 5. STOCHASTIC DEPTH VALIDATION
# ============================================================

def validate_drop_path(device):

    print("\n" + "=" * 65)
    print("TITAN - STOCHASTIC DEPTH VALIDATION")
    print("=" * 65)

    drop_path = DropPath(0.5).to(device)

    x = torch.ones(
        4096, 4, 2, 2,
        device=device
    )

    drop_path.train()

    output = drop_path(x)

    flattened = output.reshape(len(x), -1)

    dropped = flattened.eq(0).all(dim=1)

    retained = flattened.eq(2).all(dim=1)

    if not (dropped | retained).all().item():
        raise RuntimeError(
            "Invalid per-sample DropPath mask."
        )

    observed_rate = dropped.float().mean().item()

    print("Samples:", len(x))
    print("Configured Drop Rate:", 0.5)
    print("Observed Drop Rate:", observed_rate)

    if abs(observed_rate - 0.5) > 0.05:
        raise RuntimeError(
            "Unexpected stochastic depth distribution."
        )

    drop_path.eval()

    if not torch.equal(drop_path(x), x):
        raise RuntimeError(
            "DropPath evaluation identity failed."
        )

    print("Evaluation Identity: PASSED")
    print("Stochastic Depth Validation: PASSED")


# ============================================================
# 6. ARCHITECTURE SUMMARY
# ============================================================

def print_architecture_summary(block_parameters):

    depths = [3, 3, 9, 3]

    dimensions = [96, 192, 384, 768]

    print("\n" + "=" * 65)
    print("TITAN - CONVNEXT TINY BLOCK SUMMARY")
    print("=" * 65)

    total_parameters = 0

    for stage, (dim, depth, params) in enumerate(
        zip(dimensions, depths, block_parameters),
        start=1
    ):

        stage_parameters = depth * params

        total_parameters += stage_parameters

        print(
            f"Stage {stage} | "
            f"Channels: {dim:3d} | "
            f"Blocks: {depth} | "
            f"Parameters: {stage_parameters:,}"
        )

    print("\nTotal Blocks:", sum(depths))

    print(
        "Combined Block Parameters:",
        f"{total_parameters:,}"
    )

    print(
        "Excluded: stem, downsampling, "
        "final normalization and classifier."
    )


# ============================================================
# 7. MAIN EXECUTION
# ============================================================

def main():

    torch.manual_seed(42)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("=" * 65)
    print("TITAN - CONVNEXT ARCHITECTURE ENGINE")
    print("=" * 65)

    print("PyTorch Version:", torch.__version__)
    print("CUDA Available:", torch.cuda.is_available())
    print("Selected Device:", device)

    if device.type == "cuda":

        print("GPU:", torch.cuda.get_device_name(device))

    dimensions = [96, 192, 384, 768]

    spatial_sizes = [32, 16, 8, 4]

    block_parameters = []

    for dim, size in zip(dimensions, spatial_sizes):

        total = validate_block(
            dim,
            size,
            device
        )

        block_parameters.append(total)

    validate_drop_path(device)

    print_architecture_summary(block_parameters)

    print("\n" + "=" * 65)
    print("TITAN - CONVNEXT BLOCK VALIDATION COMPLETED")
    print("=" * 65)


if __name__ == "__main__":

    main()
