
# ============================================================
# PROJECT TITAN
# Phase 8.8 - Patch Merging and Hierarchical Stages
# ============================================================

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from swin_patch_embedding import PatchEmbedding
from swin_blocks import (
    SwinTransformerBlock,
    expected_block_parameters
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

SEED = 42

IMAGE_SIZE = 32
PATCH_SIZE = 2
BATCH_SIZE = 2

TINY_DEPTHS = (2, 2, 6, 2)
TINY_DIMS = (96, 192, 384, 768)
TINY_HEADS = (3, 6, 12, 24)

WINDOW_SIZE = 4
DROP_PATH_RATE = 0.1
MLP_RATIO = 4.0


# ============================================================
# 2. PATCH MERGING
# ============================================================

class PatchMerging(nn.Module):

    def __init__(self, dim, norm_eps=1e-5):

        super().__init__()

        if dim <= 0:
            raise ValueError("Dimension must be positive.")

        self.dim = dim
        self.out_dim = 2 * dim

        self.norm = nn.LayerNorm(
            4 * dim,
            eps=norm_eps
        )

        self.reduction = nn.Linear(
            4 * dim,
            2 * dim,
            bias=False
        )

        nn.init.trunc_normal_(
            self.reduction.weight,
            std=0.02
        )

    def concatenate_neighbors(self, x, resolution):

        if x.ndim != 3:
            raise ValueError("Expected input B,N,C.")

        height, width = resolution

        if min(height, width) <= 0:
            raise ValueError("Invalid resolution.")

        batch, tokens, channels = x.shape

        if tokens != height * width:
            raise ValueError("Token count mismatch.")

        if channels != self.dim:
            raise ValueError("Channel dimension mismatch.")

        x = x.reshape(
            batch,
            height,
            width,
            channels
        )

        # Pad odd spatial dimensions.

        pad_height = height % 2
        pad_width = width % 2

        if pad_height or pad_width:

            x = F.pad(
                x,
                (0, 0, 0, pad_width, 0, pad_height)
            )

        # Swin V1 concatenation order:
        # top-left, bottom-left,
        # top-right, bottom-right.

        x0 = x[:, 0::2, 0::2, :]
        x1 = x[:, 1::2, 0::2, :]
        x2 = x[:, 0::2, 1::2, :]
        x3 = x[:, 1::2, 1::2, :]

        merged = torch.cat(
            [x0, x1, x2, x3],
            dim=-1
        )

        new_height = (height + 1) // 2
        new_width = (width + 1) // 2

        merged = merged.reshape(
            batch,
            new_height * new_width,
            4 * channels
        )

        return merged, (new_height, new_width)

    def forward(self, x, resolution):

        x, resolution = self.concatenate_neighbors(
            x,
            resolution
        )

        x = self.norm(x)
        x = self.reduction(x)

        return x, resolution


# ============================================================
# 3. SWIN TRANSFORMER STAGE
# ============================================================

class SwinStage(nn.Module):

    def __init__(
        self,
        dim,
        depth,
        num_heads,
        input_resolution,
        window_size=4,
        mlp_ratio=4.0,
        qkv_bias=True,
        dropout=0.0,
        attention_dropout=0.0,
        drop_path_rates=None,
        downsample=True
    ):

        super().__init__()

        if depth <= 0:
            raise ValueError("Depth must be positive.")

        if window_size <= 0:
            raise ValueError("Window size must be positive.")

        if min(input_resolution) <= 0:
            raise ValueError("Invalid input resolution.")

        if drop_path_rates is None:
            drop_path_rates = [0.0] * depth

        if len(drop_path_rates) != depth:
            raise ValueError("Invalid drop-path schedule.")

        self.dim = dim
        self.depth = depth
        self.num_heads = num_heads

        self.input_resolution = tuple(
            input_resolution
        )

        # Reduce window size when the feature
        # grid becomes smaller than the window.

        self.window_size = min(
            window_size,
            *self.input_resolution
        )

        self.blocks = nn.ModuleList()

        self.shift_sizes = []

        for index in range(depth):

            shift_size = (
                0 if index % 2 == 0
                else self.window_size // 2
            )

            # No shifted attention is required
            # when a single window covers the grid.

            if min(self.input_resolution) <= self.window_size:
                shift_size = 0

            self.shift_sizes.append(shift_size)

            block = SwinTransformerBlock(
                dim=dim,
                num_heads=num_heads,
                window_size=self.window_size,
                shift_size=shift_size,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                dropout=dropout,
                attention_dropout=attention_dropout,
                drop_path=drop_path_rates[index]
            )

            self.blocks.append(block)

        self.downsample = (
            PatchMerging(dim)
            if downsample
            else None
        )

    def forward_blocks(self, x, resolution):

        if tuple(resolution) != self.input_resolution:
            raise ValueError(
                "Resolution does not match stage configuration."
            )

        if x.ndim != 3:
            raise ValueError("Expected input B,N,C.")

        height, width = resolution

        if x.shape[1:] != (height * width, self.dim):
            raise ValueError("Invalid stage input shape.")

        for block in self.blocks:
            x = block(x, resolution)

        return x

    def forward(self, x, resolution):

        x = self.forward_blocks(x, resolution)

        if self.downsample is not None:

            x, resolution = self.downsample(
                x,
                resolution
            )

        return x, resolution


# ============================================================
# 4. HIERARCHICAL SWIN BACKBONE
# ============================================================

class SwinBackbone(nn.Module):

    def __init__(
        self,
        image_size=32,
        patch_size=2,
        in_channels=3,
        depths=TINY_DEPTHS,
        dims=TINY_DIMS,
        num_heads=TINY_HEADS,
        window_size=4,
        mlp_ratio=4.0,
        qkv_bias=True,
        dropout=0.0,
        attention_dropout=0.0,
        drop_path_rate=0.1
    ):

        super().__init__()

        if not (
            len(depths) == len(dims)
            == len(num_heads) == 4
        ):
            raise ValueError("Expected four stages.")

        if min(depths) <= 0:
            raise ValueError("Stage depths must be positive.")

        if min(dims) <= 0 or min(num_heads) <= 0:
            raise ValueError("Invalid stage dimensions.")

        if image_size <= 0 or patch_size <= 0:
            raise ValueError("Invalid image or patch size.")

        if image_size % patch_size != 0:
            raise ValueError("Image size must divide into patches.")

        if not 0 <= drop_path_rate < 1:
            raise ValueError("Invalid drop-path rate.")

        for index in range(3):

            if dims[index + 1] != 2 * dims[index]:
                raise ValueError(
                    "Each stage must double the previous dimension."
                )

        self.depths = tuple(depths)
        self.dims = tuple(dims)
        self.num_heads = tuple(num_heads)

        self.out_channels = dims[-1]

        self.patch_embedding = PatchEmbedding(
            image_size=image_size,
            patch_size=patch_size,
            in_channels=in_channels,
            embed_dim=dims[0]
        )

        self.position_dropout = nn.Dropout(dropout)

        grid = image_size // patch_size

        resolution = (grid, grid)

        self.drop_path_rates = torch.linspace(
            0,
            drop_path_rate,
            sum(depths)
        ).tolist()

        self.stages = nn.ModuleList()

        self.stage_resolutions = []

        offset = 0

        for index in range(4):

            depth = depths[index]

            self.stage_resolutions.append(
                resolution
            )

            stage = SwinStage(
                dim=dims[index],
                depth=depth,
                num_heads=num_heads[index],
                input_resolution=resolution,
                window_size=window_size,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                dropout=dropout,
                attention_dropout=attention_dropout,
                drop_path_rates=self.drop_path_rates[
                    offset:offset + depth
                ],
                downsample=index < 3
            )

            self.stages.append(stage)

            offset += depth

            if index < 3:

                resolution = (
                    (resolution[0] + 1) // 2,
                    (resolution[1] + 1) // 2
                )

        self.output_resolution = resolution

    def forward_features(
        self,
        images,
        return_intermediates=False
    ):

        x, resolution = self.patch_embedding(
            images
        )

        x = self.position_dropout(x)

        intermediates = {}

        if return_intermediates:

            intermediates["patch_embedding"] = (
                x,
                resolution
            )

        for index, stage in enumerate(self.stages):

            x = stage.forward_blocks(
                x,
                resolution
            )

            if return_intermediates:

                intermediates[f"stage_{index + 1}"] = (
                    x,
                    resolution
                )

            if stage.downsample is not None:

                x, resolution = stage.downsample(
                    x,
                    resolution
                )

                if return_intermediates:

                    intermediates[f"merge_{index + 1}"] = (
                        x,
                        resolution
                    )

        if return_intermediates:

            return x, resolution, intermediates

        return x, resolution

    def forward(self, images):

        return self.forward_features(images)


# ============================================================
# 5. PARAMETER ANALYSIS
# ============================================================

def count_parameters(module):

    return sum(
        parameter.numel()
        for parameter in module.parameters()
    )


def expected_merging_parameters(dim):

    # Linear projection: 4C -> 2C
    # LayerNorm: 4C weights + 4C biases

    return 8 * dim ** 2 + 8 * dim


def expected_backbone_parameters():

    patch_parameters = (
        3 * PATCH_SIZE ** 2 * TINY_DIMS[0]
        + 3 * TINY_DIMS[0]
    )

    total = patch_parameters

    grid = IMAGE_SIZE // PATCH_SIZE

    for index in range(4):

        dim = TINY_DIMS[index]
        heads = TINY_HEADS[index]
        depth = TINY_DEPTHS[index]

        window = min(WINDOW_SIZE, grid)

        total += depth * expected_block_parameters(
            dim=dim,
            num_heads=heads,
            window_size=window,
            mlp_ratio=MLP_RATIO
        )

        if index < 3:

            total += expected_merging_parameters(dim)

            grid = (grid + 1) // 2

    return total


# ============================================================
# 6. VALIDATION UTILITIES
# ============================================================

def print_header(title):

    print("\n" + "=" * 80)
    print(f"TITAN - {title}")
    print("=" * 80)


def validate_finite(tensor, name):

    if not torch.isfinite(tensor).all().item():

        raise RuntimeError(
            f"Non-finite values detected: {name}"
        )


def validate_gradients(module):

    elements = 0
    squared_norms = []

    for name, parameter in module.named_parameters():

        if not parameter.requires_grad:
            continue

        assert parameter.grad is not None, name

        validate_finite(parameter.grad, name)

        elements += parameter.grad.numel()

        squared_norms.append(
            parameter.grad.detach().norm().square()
        )

    expected = sum(
        parameter.numel()
        for parameter in module.parameters()
        if parameter.requires_grad
    )

    assert elements == expected

    global_norm = torch.stack(
        squared_norms
    ).sum().sqrt().item()

    assert global_norm > 0

    return elements, global_norm


# ============================================================
# 7. NEIGHBOR CONCATENATION VALIDATION
# ============================================================

def validate_neighbor_order(device):

    print_header("PATCH NEIGHBOR ORDER")

    module = PatchMerging(dim=1).to(device)

    x = torch.arange(
        16,
        dtype=torch.float32,
        device=device
    ).reshape(1, 16, 1)

    actual, resolution = module.concatenate_neighbors(
        x,
        (4, 4)
    )

    expected = torch.tensor(
        [
            [
                [0, 4, 1, 5],
                [2, 6, 3, 7],
                [8, 12, 9, 13],
                [10, 14, 11, 15]
            ]
        ],
        dtype=torch.float32,
        device=device
    )

    assert resolution == (2, 2)

    torch.testing.assert_close(
        actual,
        expected,
        rtol=0,
        atol=0
    )

    print("Original Grid:")
    print(x.reshape(4, 4).cpu())

    print("\nConcatenated Neighbors:")
    print(actual.squeeze(0).cpu())

    print("Output Resolution:", resolution)

    print("Neighbor Order Validation: PASSED")


# ============================================================
# 8. PATCH MERGING VALIDATION
# ============================================================

def validate_patch_merging(device):

    print_header("PATCH MERGING FORWARD AND BACKWARD")

    module = PatchMerging(dim=96).to(device)

    x = torch.randn(
        2, 256, 96,
        device=device,
        requires_grad=True
    )

    concatenated, resolution = (
        module.concatenate_neighbors(x, (16, 16))
    )

    assert concatenated.shape == (2, 64, 384)
    assert resolution == (8, 8)

    output, resolution = module(x, (16, 16))

    assert output.shape == (2, 64, 192)
    assert resolution == (8, 8)

    parameters = count_parameters(module)

    assert parameters == expected_merging_parameters(96)
    assert parameters == 74_496

    validate_finite(output, "merged output")

    loss = F.mse_loss(
        output,
        torch.randn_like(output)
    )

    loss.backward()

    elements, norm = validate_gradients(module)

    assert x.grad is not None

    validate_finite(x.grad, "input gradient")

    assert x.grad.norm().item() > 0

    print("Input Shape:", tuple(x.shape))

    print("Concatenated Shape:", tuple(concatenated.shape))

    print("Output Shape:", tuple(output.shape))

    print("Output Resolution:", resolution)

    print(f"Parameters: {parameters:,}")

    print(f"Gradient Elements: {elements:,}")

    print("Gradient Norm:", norm)

    print("Gradient Coverage: 100%")

    print("Patch Merging Validation: PASSED")


# ============================================================
# 9. ODD RESOLUTION VALIDATION
# ============================================================

def validate_odd_resolutions(device):

    print_header("ODD RESOLUTION PATCH MERGING")

    module = PatchMerging(dim=96).to(device)

    for height, width in [
        (15, 17),
        (7, 8),
        (8, 7),
        (1, 1)
    ]:

        x = torch.randn(
            2,
            height * width,
            96,
            device=device
        )

        with torch.inference_mode():

            output, resolution = module(
                x,
                (height, width)
            )

        expected_resolution = (
            math.ceil(height / 2),
            math.ceil(width / 2)
        )

        assert resolution == expected_resolution

        assert output.shape == (
            2,
            resolution[0] * resolution[1],
            192
        )

        validate_finite(output, "padded output")

        print(
            f"{height}x{width} -> "
            f"{resolution[0]}x{resolution[1]}: PASSED"
        )

    # Explicit padding-content validation.

    small = PatchMerging(dim=1).to(device)

    x = torch.arange(
        1, 10,
        dtype=torch.float32,
        device=device
    ).reshape(1, 9, 1)

    merged, resolution = small.concatenate_neighbors(
        x,
        (3, 3)
    )

    expected = torch.tensor(
        [
            [
                [1, 4, 2, 5],
                [3, 6, 0, 0],
                [7, 0, 8, 0],
                [9, 0, 0, 0]
            ]
        ],
        dtype=torch.float32,
        device=device
    )

    torch.testing.assert_close(
        merged,
        expected,
        rtol=0,
        atol=0
    )

    print("Padding Content Validation: PASSED")

    print("Odd Resolution Validation: PASSED")


# ============================================================
# 10. MERGING PARAMETER VALIDATION
# ============================================================

def validate_merging_parameters(device):

    print_header("PATCH MERGING PARAMETER ANALYSIS")

    expected_counts = (
        74_496,
        296_448,
        1_182_720
    )

    for dim, expected in zip(
        (96, 192, 384),
        expected_counts
    ):

        module = PatchMerging(dim).to(device)

        actual = count_parameters(module)

        assert actual == expected

        assert actual == expected_merging_parameters(dim)

        print(
            f"{dim} -> {dim * 2}: "
            f"{actual:,} parameters"
        )

    print("Merging Parameter Validation: PASSED")


# ============================================================
# 11. STAGE VALIDATION
# ============================================================

def validate_stage(device):

    print_header("SWIN STAGE VALIDATION")

    stage = SwinStage(
        dim=96,
        depth=2,
        num_heads=3,
        input_resolution=(16, 16),
        window_size=4,
        drop_path_rates=(0.0, 0.0),
        downsample=True
    ).to(device)

    assert stage.shift_sizes == [0, 2]

    x = torch.randn(
        2, 256, 96,
        device=device,
        requires_grad=True
    )

    output, resolution = stage(
        x,
        (16, 16)
    )

    assert output.shape == (2, 64, 192)

    assert resolution == (8, 8)

    expected = (
        2 * expected_block_parameters(96, 3, 4)
        + expected_merging_parameters(96)
    )

    assert count_parameters(stage) == expected

    loss = F.mse_loss(
        output,
        torch.randn_like(output)
    )

    loss.backward()

    elements, norm = validate_gradients(stage)

    assert x.grad is not None

    validate_finite(x.grad, "stage input gradient")

    print("Block Shifts:", stage.shift_sizes)

    print("Input Shape:", tuple(x.shape))

    print("Output Shape:", tuple(output.shape))

    print(f"Stage Parameters: {expected:,}")

    print(f"Gradient Elements: {elements:,}")

    print("Gradient Norm:", norm)

    print("Stage Validation: PASSED")


# ============================================================
# 12. BACKBONE ARCHITECTURE VALIDATION
# ============================================================

def validate_architecture(model):

    print_header("HIERARCHICAL ARCHITECTURE")

    assert len(model.stages) == 4

    assert model.stage_resolutions == [
        (16, 16),
        (8, 8),
        (4, 4),
        (2, 2)
    ]

    expected_shifts = [
        [0, 2],
        [0, 2],
        [0, 0, 0, 0, 0, 0],
        [0, 0]
    ]

    for index, stage in enumerate(model.stages):

        assert stage.depth == TINY_DEPTHS[index]

        assert stage.dim == TINY_DIMS[index]

        assert stage.shift_sizes == expected_shifts[index]

        assert (stage.downsample is not None) == (
            index < 3
        )

        print(
            f"Stage {index + 1}: "
            f"grid={stage.input_resolution}, "
            f"dim={stage.dim}, "
            f"depth={stage.depth}, "
            f"heads={stage.num_heads}, "
            f"window={stage.window_size}, "
            f"shifts={stage.shift_sizes}"
        )

    assert sum(model.depths) == 12

    assert model.output_resolution == (2, 2)

    assert model.out_channels == 768

    rates = model.drop_path_rates

    assert len(rates) == 12

    assert rates[0] == 0.0

    assert abs(rates[-1] - DROP_PATH_RATE) < 1e-6

    assert all(
        first <= second
        for first, second in zip(rates, rates[1:])
    )

    print("\nTotal Swin Blocks:", sum(model.depths))

    print("DropPath Schedule:", rates)

    print("Architecture Validation: PASSED")


# ============================================================
# 13. BACKBONE PARAMETER VALIDATION
# ============================================================

def validate_backbone_parameters(model):

    print_header("BACKBONE PARAMETER ANALYSIS")

    patch_parameters = count_parameters(
        model.patch_embedding
    )

    assert patch_parameters == 1_440

    print(f"Patch Embedding: {patch_parameters:,}")

    for index, stage in enumerate(model.stages):

        block_parameters = count_parameters(
            stage.blocks
        )

        expected_blocks = (
            stage.depth * expected_block_parameters(
                stage.dim,
                stage.num_heads,
                stage.window_size
            )
        )

        assert block_parameters == expected_blocks

        merging_parameters = (
            count_parameters(stage.downsample)
            if stage.downsample is not None
            else 0
        )

        print(
            f"Stage {index + 1} Blocks: "
            f"{block_parameters:,}"
        )

        print(
            f"Stage {index + 1} Merging: "
            f"{merging_parameters:,}"
        )

    actual = count_parameters(model)

    expected = expected_backbone_parameters()

    assert actual == expected

    print(f"\nActual Parameters: {actual:,}")

    print(f"Expected Parameters: {expected:,}")

    print(
        "FP32 Parameter Memory:",
        f"{actual * 4 / 1024**2:.4f} MiB"
    )

    print("Backbone Parameter Validation: PASSED")


# ============================================================
# 14. FULL BACKBONE FORWARD VALIDATION
# ============================================================

def validate_backbone_forward(model, device):

    print_header("HIERARCHICAL FORWARD PROPAGATION")

    model.eval()

    images = torch.randn(
        BATCH_SIZE, 3, IMAGE_SIZE, IMAGE_SIZE,
        device=device
    )

    with torch.inference_mode():

        output, resolution, features = (
            model.forward_features(
                images,
                return_intermediates=True
            )
        )

    expected_shapes = {
        "patch_embedding": (2, 256, 96),
        "stage_1": (2, 256, 96),
        "merge_1": (2, 64, 192),
        "stage_2": (2, 64, 192),
        "merge_2": (2, 16, 384),
        "stage_3": (2, 16, 384),
        "merge_3": (2, 4, 768),
        "stage_4": (2, 4, 768)
    }

    print("Input Images:", tuple(images.shape))

    for name, (tensor, grid) in features.items():

        assert tuple(tensor.shape) == expected_shapes[name]

        assert tensor.shape[1] == grid[0] * grid[1]

        validate_finite(tensor, name)

        print(
            f"{name:<20} "
            f"{str(tuple(tensor.shape)):<20} "
            f"grid={grid}"
        )

    assert output.shape == (2, 4, 768)

    assert resolution == (2, 2)

    print("\nFinal Output:", tuple(output.shape))

    print("Final Resolution:", resolution)

    print("Output Device:", output.device)

    print("Backbone Forward Validation: PASSED")


# ============================================================
# 15. BACKBONE BACKWARD VALIDATION
# ============================================================

def validate_backbone_backward(model, device):

    print_header("HIERARCHICAL BACKWARD PROPAGATION")

    model.train()

    model.zero_grad(set_to_none=True)

    images = torch.randn(
        BATCH_SIZE, 3, IMAGE_SIZE, IMAGE_SIZE,
        device=device,
        requires_grad=True
    )

    output, resolution = model(images)

    target = torch.randn_like(output)

    loss = F.mse_loss(output, target)

    validate_finite(loss, "backbone loss")

    loss.backward()

    elements, norm = validate_gradients(model)

    assert elements == count_parameters(model)

    assert images.grad is not None

    validate_finite(images.grad, "image gradient")

    assert images.grad.norm().item() > 0

    print("Synthetic Loss:", loss.item())

    print(f"Gradient Elements: {elements:,}")

    print("Global Gradient Norm:", norm)

    print("Image Gradient Norm:", images.grad.norm().item())

    print("Gradient Coverage: 100%")

    print("Backbone Backward Validation: PASSED")

    model.zero_grad(set_to_none=True)


# ============================================================
# 16. OPTIMIZER VALIDATION
# ============================================================

def validate_optimizer(model, device):

    print_header("BACKBONE OPTIMIZER UPDATE")

    model.train()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-4,
        weight_decay=0.05,
        foreach=False
    )

    tracked = model.stages[0].downsample.reduction.weight

    before = tracked.detach().clone()

    images = torch.randn(
        BATCH_SIZE, 3, IMAGE_SIZE, IMAGE_SIZE,
        device=device
    )

    optimizer.zero_grad(set_to_none=True)

    output, _ = model(images)

    loss = F.mse_loss(
        output,
        torch.randn_like(output)
    )

    validate_finite(loss, "optimizer loss")

    loss.backward()

    validate_gradients(model)

    optimizer.step()

    difference = (
        tracked.detach() - before
    ).abs().max().item()

    assert difference > 0

    for name, parameter in model.named_parameters():

        validate_finite(parameter, name)

    print("Synthetic Loss:", loss.item())

    print("Maximum Merging Weight Update:", difference)

    print("Optimizer Update Validation: PASSED")

    optimizer.zero_grad(set_to_none=True)

    del optimizer


# ============================================================
# 17. EVALUATION VALIDATION
# ============================================================

def validate_evaluation(model, device):

    print_header("BACKBONE EVALUATION DETERMINISM")

    model.eval()

    images = torch.randn(
        BATCH_SIZE, 3, IMAGE_SIZE, IMAGE_SIZE,
        device=device
    )

    with torch.inference_mode():

        first, first_resolution = model(images)

        second, second_resolution = model(images)

    assert first_resolution == second_resolution

    torch.testing.assert_close(
        first,
        second,
        rtol=1e-5,
        atol=1e-6
    )

    print(
        "Maximum Evaluation Difference:",
        (first - second).abs().max().item()
    )

    print("Evaluation Validation: PASSED")


# ============================================================
# 18. STATE DICTIONARY VALIDATION
# ============================================================

def validate_state_dict(model, device):

    print_header("BACKBONE STATE DICTIONARY")

    restored = SwinBackbone().to(device)

    restored.load_state_dict(
        model.state_dict(),
        strict=True
    )

    model.eval()
    restored.eval()

    images = torch.randn(
        1, 3, IMAGE_SIZE, IMAGE_SIZE,
        device=device
    )

    with torch.inference_mode():

        original, original_resolution = model(images)

        reconstructed, restored_resolution = restored(images)

    assert original_resolution == restored_resolution

    torch.testing.assert_close(
        original,
        reconstructed,
        rtol=1e-5,
        atol=1e-6
    )

    print(
        "Maximum Restored Difference:",
        (original - reconstructed).abs().max().item()
    )

    print("State Dictionary Validation: PASSED")

    del restored


# ============================================================
# 19. INVALID INPUT VALIDATION
# ============================================================

def validate_invalid_inputs(device):

    print_header("INVALID HIERARCHICAL INPUTS")

    module = PatchMerging(96).to(device)

    cases = [
        (
            "Invalid token count",
            lambda: module(
                torch.randn(2, 255, 96, device=device),
                (16, 16)
            )
        ),
        (
            "Invalid channel count",
            lambda: module(
                torch.randn(2, 256, 48, device=device),
                (16, 16)
            )
        ),
        (
            "Invalid dimension",
            lambda: PatchMerging(0)
        ),
        (
            "Invalid stage depth",
            lambda: SwinStage(
                dim=96,
                depth=0,
                num_heads=3,
                input_resolution=(16, 16)
            )
        ),
        (
            "Invalid backbone dimensions",
            lambda: SwinBackbone(
                dims=(96, 128, 384, 768)
            )
        )
    ]

    for name, operation in cases:

        try:
            operation()

        except ValueError:
            print(f"{name}: REJECTED")

        else:
            raise RuntimeError(
                f"Invalid configuration accepted: {name}"
            )

    print("Input Validation: PASSED")


# ============================================================
# 20. GPU MEMORY ANALYSIS
# ============================================================

def print_gpu_memory(device):

    if device.type != "cuda":
        return

    torch.cuda.synchronize(0)

    print_header("GPU MEMORY ANALYSIS")

    free, total = torch.cuda.mem_get_info(0)

    metrics = {
        "Total VRAM": total,
        "Free VRAM": free,
        "Allocated VRAM": torch.cuda.memory_allocated(0),
        "Reserved VRAM": torch.cuda.memory_reserved(0),
        "Peak Allocated VRAM": torch.cuda.max_memory_allocated(0),
        "Peak Reserved VRAM": torch.cuda.max_memory_reserved(0)
    }

    for name, value in metrics.items():

        print(
            f"{name}: {value / 1024**2:.4f} MiB"
        )


# ============================================================
# 21. MAIN EXECUTION
# ============================================================

def main():

    torch.manual_seed(SEED)

    device = torch.device(
        "cuda:0"
        if torch.cuda.is_available()
        else "cpu"
    )

    if device.type == "cuda":

        torch.cuda.init()

        torch.cuda.set_device(0)

        torch.cuda.manual_seed_all(SEED)

        torch.backends.cuda.matmul.allow_tf32 = False

        torch.backends.cudnn.allow_tf32 = False

        warmup = torch.zeros(1, device=device)

        torch.cuda.synchronize(0)

        del warmup

        torch.cuda.empty_cache()

        torch.cuda.reset_peak_memory_stats(0)

    print_header("SWIN HIERARCHICAL BACKBONE")

    print("PyTorch:", torch.__version__)

    print("Device:", device)

    if device.type == "cuda":

        print("GPU:", torch.cuda.get_device_name(0))

    validate_neighbor_order(device)

    validate_patch_merging(device)

    validate_odd_resolutions(device)

    validate_merging_parameters(device)

    validate_stage(device)

    model = SwinBackbone(
        image_size=IMAGE_SIZE,
        patch_size=PATCH_SIZE,
        depths=TINY_DEPTHS,
        dims=TINY_DIMS,
        num_heads=TINY_HEADS,
        window_size=WINDOW_SIZE,
        mlp_ratio=MLP_RATIO,
        drop_path_rate=DROP_PATH_RATE
    ).to(device)

    validate_architecture(model)

    validate_backbone_parameters(model)

    validate_backbone_forward(model, device)

    validate_backbone_backward(model, device)

    validate_optimizer(model, device)

    validate_evaluation(model, device)

    validate_state_dict(model, device)

    validate_invalid_inputs(device)

    print_gpu_memory(device)

    print_header("HIERARCHICAL BACKBONE FINAL SUMMARY")

    print("Architecture: Swin Tiny Backbone")

    print("Stage Depths:", model.depths)

    print("Stage Dimensions:", model.dims)

    print("Attention Heads:", model.num_heads)

    print("Total Swin Blocks:", sum(model.depths))

    print(
        f"Backbone Parameters: "
        f"{count_parameters(model):,}"
    )

    print("Final Output Resolution:", model.output_resolution)

    print("Final Feature Dimension:", model.out_channels)

    validations = [
        "Neighbor Order",
        "Patch Merging",
        "Odd Resolution",
        "Merging Parameter",
        "Stage",
        "Architecture",
        "Backbone Parameter",
        "Backbone Forward",
        "Backbone Backward",
        "Optimizer Update",
        "Evaluation",
        "State Dictionary",
        "Input"
    ]

    for name in validations:

        print(f"{name} Validation: PASSED")

    print(
        "\nTITAN - SWIN HIERARCHICAL BACKBONE "
        "IMPLEMENTATION COMPLETED"
    )


if __name__ == "__main__":

    main()
