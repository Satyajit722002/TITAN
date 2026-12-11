
# ============================================================
# PROJECT TITAN
# Phase 7.3 - ConvNeXt Four-Stage Architecture
# ============================================================

import torch
import torch.nn as nn

from convnext_blocks import (
    ConvNeXtBlock,
    count_parameters
)

from convnext_layers import (
    ConvNeXtStem,
    DownsampleLayer
)


# ============================================================
# 1. ARCHITECTURE CONFIGURATION
# ============================================================

TINY_DEPTHS = (3, 3, 9, 3)

TINY_DIMS = (96, 192, 384, 768)

EXPECTED_TINY_BACKBONE_PARAMETERS = 27_816_576


# ============================================================
# 2. CONVNEXT STAGE
# ============================================================

class ConvNeXtStage(nn.Module):

    def __init__(
        self,
        dim,
        depth,
        drop_path_rates,
        layer_scale_init_value=1e-6
    ):

        super().__init__()

        if depth <= 0:
            raise ValueError("Depth must be positive.")

        if len(drop_path_rates) != depth:
            raise ValueError(
                "DropPath schedule length mismatch."
            )

        self.dim = dim
        self.depth = depth

        self.blocks = nn.Sequential(
            *[
                ConvNeXtBlock(
                    dim=dim,
                    drop_path=drop_path_rates[i],
                    layer_scale_init_value=(
                        layer_scale_init_value
                    )
                )
                for i in range(depth)
            ]
        )

    def forward(self, x):

        return self.blocks(x)


# ============================================================
# 3. COMPLETE CONVNEXT BACKBONE
# ============================================================

class ConvNeXtBackbone(nn.Module):

    def __init__(
        self,
        in_channels=3,
        depths=TINY_DEPTHS,
        dims=TINY_DIMS,
        drop_path_rate=0.1,
        layer_scale_init_value=1e-6,
        stem_type="cifar"
    ):

        super().__init__()

        if len(depths) != 4 or len(dims) != 4:
            raise ValueError(
                "ConvNeXt requires four stages."
            )

        if any(depth <= 0 for depth in depths):
            raise ValueError("Invalid stage depth.")

        if any(dim <= 0 for dim in dims):
            raise ValueError("Invalid channel dimension.")

        if not 0.0 <= drop_path_rate < 1.0:
            raise ValueError("Invalid DropPath rate.")

        self.depths = tuple(depths)
        self.dims = tuple(dims)
        self.in_channels = in_channels
        self.stem_type = stem_type
        self.out_channels = dims[-1]
        self.drop_path_rate = drop_path_rate

        # Initial image feature extraction

        self.stem = ConvNeXtStem(
            in_channels=in_channels,
            out_channels=dims[0],
            stem_type=stem_type
        )

        # Learnable spatial transitions

        self.downsample_layers = nn.ModuleList(
            [
                DownsampleLayer(
                    in_channels=dims[i],
                    out_channels=dims[i + 1]
                )
                for i in range(3)
            ]
        )

        # Progressive stochastic depth schedule

        total_blocks = sum(depths)

        self.drop_path_rates = torch.linspace(
            0,
            drop_path_rate,
            total_blocks
        ).tolist()

        # Construct four independent stages

        self.stages = nn.ModuleList()

        current_block = 0

        for stage_index in range(4):

            depth = depths[stage_index]

            stage_rates = self.drop_path_rates[
                current_block:
                current_block + depth
            ]

            stage = ConvNeXtStage(
                dim=dims[stage_index],
                depth=depth,
                drop_path_rates=stage_rates,
                layer_scale_init_value=(
                    layer_scale_init_value
                )
            )

            self.stages.append(stage)

            current_block += depth

    def forward_features(
        self,
        x,
        return_intermediates=False
    ):

        if x.ndim != 4:
            raise ValueError("Expected NCHW input.")

        if x.shape[1] != self.in_channels:
            raise ValueError("Input channel mismatch.")

        intermediate_features = {}

        # Stem

        x = self.stem(x)

        if return_intermediates:
            intermediate_features["stem"] = x

        # Four-stage feature extraction

        for stage_index in range(4):

            if stage_index > 0:

                x = self.downsample_layers[
                    stage_index - 1
                ](x)

                if return_intermediates:

                    intermediate_features[
                        f"downsample_{stage_index}"
                    ] = x

            x = self.stages[stage_index](x)

            if return_intermediates:

                intermediate_features[
                    f"stage_{stage_index + 1}"
                ] = x

        if return_intermediates:
            return x, intermediate_features

        return x

    def forward(self, x):

        return self.forward_features(x)


# ============================================================
# 4. STOCHASTIC DEPTH SCHEDULE INSPECTION
# ============================================================

def inspect_drop_path_schedule(model):

    print("\n" + "=" * 65)
    print("TITAN - STOCHASTIC DEPTH SCHEDULE")
    print("=" * 65)

    block_number = 0
    actual_rates = []

    for stage_index, stage in enumerate(
        model.stages,
        start=1
    ):

        print(f"\nStage {stage_index}:")

        for block in stage.blocks:

            block_number += 1

            rate = block.drop_path.drop_prob

            actual_rates.append(rate)

            print(
                f"Block {block_number:02d} | "
                f"DropPath: {rate:.6f}"
            )

    expected_rates = torch.linspace(
        0,
        model.drop_path_rate,
        sum(model.depths)
    )

    torch.testing.assert_close(
        torch.tensor(actual_rates),
        expected_rates
    )

    if any(
        a > b
        for a, b in zip(
            actual_rates,
            actual_rates[1:]
        )
    ):
        raise RuntimeError(
            "DropPath schedule is not progressive."
        )

    print("\nTotal Blocks:", block_number)
    print("Schedule Validation: PASSED")


# ============================================================
# 5. PARAMETER DISTRIBUTION
# ============================================================

def inspect_architecture_parameters(model):

    print("\n" + "=" * 65)
    print("TITAN - BACKBONE PARAMETER ANALYSIS")
    print("=" * 65)

    stem_parameters, _ = count_parameters(
        model.stem
    )

    print(
        f"{'Stem':<25}"
        f"{stem_parameters:>15,}"
    )

    calculated_total = stem_parameters

    for stage_index, stage in enumerate(
        model.stages,
        start=1
    ):

        if stage_index > 1:

            downsample_parameters, _ = (
                count_parameters(
                    model.downsample_layers[
                        stage_index - 2
                    ]
                )
            )

            calculated_total += downsample_parameters

            print(
                f"Downsample {stage_index - 1:<14}"
                f"{downsample_parameters:>15,}"
            )

        stage_parameters, _ = count_parameters(stage)

        calculated_total += stage_parameters

        print(
            f"Stage {stage_index:<19}"
            f"{stage_parameters:>15,}"
        )

    total, trainable = count_parameters(model)

    if calculated_total != total:
        raise RuntimeError(
            "Component parameter total mismatch."
        )

    if total != EXPECTED_TINY_BACKBONE_PARAMETERS:
        raise RuntimeError(
            f"Expected "
            f"{EXPECTED_TINY_BACKBONE_PARAMETERS:,}, "
            f"received {total:,}."
        )

    if trainable != total:
        raise RuntimeError(
            "Unexpected frozen parameters."
        )

    parameter_bytes = sum(
        p.numel() * p.element_size()
        for p in model.parameters()
    )

    print("\nTotal Parameters:", f"{total:,}")
    print("Trainable Parameters:", f"{trainable:,}")

    print(
        "FP32 Parameter Memory:",
        f"{parameter_bytes / 1024**2:.4f} MiB"
    )

    print("Parameter Validation: PASSED")


# ============================================================
# 6. FORWARD PROPAGATION VALIDATION
# ============================================================

def validate_forward(model, device):

    print("\n" + "=" * 65)
    print("TITAN - COMPLETE BACKBONE FORWARD PASS")
    print("=" * 65)

    model.eval()

    x = torch.randn(
        2, 3, 32, 32,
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

        output, features = model.forward_features(
            x,
            return_intermediates=True
        )

        print("Input Shape:", tuple(x.shape))
        print()

        for name, feature in features.items():

            shape = tuple(feature.shape)

            print(f"{name:<20}: {shape}")

            if shape != expected_shapes[name]:
                raise RuntimeError(
                    f"Invalid shape at {name}."
                )

            if not torch.isfinite(feature).all().item():
                raise RuntimeError(
                    f"Invalid features at {name}."
                )

        if set(features) != set(expected_shapes):
            raise RuntimeError(
                "Missing intermediate features."
            )

        if tuple(output.shape) != (2, 768, 4, 4):
            raise RuntimeError(
                "Invalid backbone output shape."
            )

        print("\nFinal Output Shape:", tuple(output.shape))
        print("Output Device:", output.device)
        print("Output Dtype:", output.dtype)

        print(
            "Feature Mean:",
            f"{output.mean().item():.6f}"
        )

        print(
            "Feature Standard Deviation:",
            f"{output.std().item():.6f}"
        )

    print("Feature Shape Validation: PASSED")
    print("Numerical Validation: PASSED")
    print("Forward Propagation: PASSED")


# ============================================================
# 7. BACKWARD PROPAGATION VALIDATION
# ============================================================

def validate_backward(model, device):

    print("\n" + "=" * 65)
    print("TITAN - COMPLETE BACKBONE BACKWARD PASS")
    print("=" * 65)

    model.train()

    model.zero_grad(set_to_none=True)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    x = torch.randn(
        2, 3, 32, 32,
        device=device,
        requires_grad=True
    )

    output = model(x)

    # Synthetic loss for architecture validation

    loss = output.square().mean()

    if not torch.isfinite(loss).item():
        raise RuntimeError("Invalid synthetic loss.")

    loss.backward()

    if x.grad is None:
        raise RuntimeError("Input gradient missing.")

    if not torch.isfinite(x.grad).all().item():
        raise RuntimeError("Invalid input gradient.")

    gradient_tensors = 0
    gradient_elements = 0
    gradient_squared_norm = 0.0

    for name, parameter in model.named_parameters():

        if not parameter.requires_grad:
            continue

        if parameter.grad is None:
            raise RuntimeError(
                f"Missing gradient: {name}"
            )

        if not torch.isfinite(parameter.grad).all().item():
            raise RuntimeError(
                f"Invalid gradient: {name}"
            )

        gradient_tensors += 1
        gradient_elements += parameter.grad.numel()

        gradient_squared_norm += (
            parameter.grad.detach()
            .square()
            .sum()
            .item()
        )

    _, trainable = count_parameters(model)

    if gradient_elements != trainable:
        raise RuntimeError(
            "Gradient element count mismatch."
        )

    print("Synthetic Loss:", loss.item())
    print("Gradient Tensors:", gradient_tensors)

    print(
        "Gradient Elements:",
        f"{gradient_elements:,}"
    )

    print(
        "Global Gradient L2 Norm:",
        f"{gradient_squared_norm ** 0.5:.8f}"
    )

    print(
        "Input Gradient Norm:",
        f"{x.grad.norm().item():.8f}"
    )

    print("Backward Propagation: PASSED")
    print("Gradient Coverage: PASSED")
    print("Gradient Numerical Validation: PASSED")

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

    model.zero_grad(set_to_none=True)


# ============================================================
# 8. EVALUATION REPRODUCIBILITY
# ============================================================

def validate_evaluation(model, device):

    print("\n" + "=" * 65)
    print("TITAN - BACKBONE EVALUATION CONSISTENCY")
    print("=" * 65)

    model.eval()

    x = torch.randn(
        2, 3, 32, 32,
        device=device
    )

    with torch.inference_mode():

        output_1 = model(x)
        output_2 = model(x)

    torch.testing.assert_close(
        output_1,
        output_2,
        rtol=1e-5,
        atol=1e-6
    )

    max_difference = (
        output_1 - output_2
    ).abs().max().item()

    print("Evaluation Mode:", not model.training)
    print("Maximum Output Difference:", max_difference)
    print("Evaluation Consistency: PASSED")


# ============================================================
# 9. FINAL ARCHITECTURE SUMMARY
# ============================================================

def print_final_summary(model):

    print("\n" + "=" * 65)
    print("TITAN - CONVNEXT TINY BACKBONE SUMMARY")
    print("=" * 65)

    total, trainable = count_parameters(model)

    print("Architecture: ConvNeXt Tiny")
    print("Stem Type:", model.stem_type)
    print("Stage Depths:", model.depths)
    print("Channel Dimensions:", model.dims)
    print("Total Stages:", len(model.stages))
    print("Total Blocks:", sum(model.depths))
    print("Output Channels:", model.out_channels)
    print("Maximum DropPath Rate:", model.drop_path_rate)
    print("Total Parameters:", f"{total:,}")
    print("Trainable Parameters:", f"{trainable:,}")

    print(
        "Classification Head:",
        "Not implemented yet"
    )

    print(
        "Final Feature Shape:",
        "(B, 768, 4, 4)"
    )


# ============================================================
# 10. MAIN EXECUTION
# ============================================================

def main():

    torch.manual_seed(42)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("=" * 65)
    print("TITAN - FOUR-STAGE CONVNEXT ARCHITECTURE")
    print("=" * 65)

    print("PyTorch Version:", torch.__version__)
    print("CUDA Available:", torch.cuda.is_available())
    print("Selected Device:", device)

    if device.type == "cuda":

        print("GPU:", torch.cuda.get_device_name(device))

        free_memory, total_memory = (
            torch.cuda.mem_get_info(device)
        )

        print(
            "Available VRAM:",
            f"{free_memory / 1024**2:.2f} MiB"
        )

        print(
            "Total VRAM:",
            f"{total_memory / 1024**2:.2f} MiB"
        )

    model = ConvNeXtBackbone(
        in_channels=3,
        depths=TINY_DEPTHS,
        dims=TINY_DIMS,
        drop_path_rate=0.1,
        layer_scale_init_value=1e-6,
        stem_type="cifar"
    ).to(device)

    inspect_drop_path_schedule(model)

    inspect_architecture_parameters(model)

    validate_forward(model, device)

    validate_backward(model, device)

    validate_evaluation(model, device)

    print_final_summary(model)

    print("\n" + "=" * 65)
    print("TITAN - FOUR-STAGE ARCHITECTURE VALIDATION COMPLETED")
    print("=" * 65)


if __name__ == "__main__":

    main()
