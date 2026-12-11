
# ============================================================
# PROJECT TITAN
# Phase 8.5 - Shifted Window Self-Attention (SW-MSA)
# ============================================================

import torch
import torch.nn as nn
import torch.nn.functional as F

from swin_patch_embedding import PatchEmbedding

from swin_window_attention import (
    WindowAttention,
    WindowSelfAttention
)

from swin_windows import (
    window_partition,
    window_reverse,
    windows_to_tokens,
    tokens_to_windows,
    tokens_to_spatial,
    spatial_to_tokens
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

SEED = 42

BATCH_SIZE = 2

IMAGE_SIZE = 32

GRID_SIZE = 16

WINDOW_SIZE = 4

SHIFT_SIZE = 2

EMBED_DIM = 96

NUM_HEADS = 3

EXPECTED_PARAMETERS = 37_248


# ============================================================
# 2. CYCLIC SHIFT OPERATIONS
# ============================================================

def cyclic_shift(
    spatial,
    shift_height,
    shift_width
):

    if spatial.ndim != 4:

        raise ValueError(
            "Expected spatial shape B,H,W,C."
        )

    return torch.roll(
        spatial,
        shifts=(
            -shift_height,
            -shift_width
        ),
        dims=(1, 2)
    )


def reverse_cyclic_shift(
    spatial,
    shift_height,
    shift_width
):

    if spatial.ndim != 4:

        raise ValueError(
            "Expected spatial shape B,H,W,C."
        )

    return torch.roll(
        spatial,
        shifts=(
            shift_height,
            shift_width
        ),
        dims=(1, 2)
    )


# ============================================================
# 3. SPATIAL PADDING
# ============================================================

def pad_spatial(spatial, window_size):

    _, height, width, _ = spatial.shape

    pad_bottom = (
        window_size - height % window_size
    ) % window_size

    pad_right = (
        window_size - width % window_size
    ) % window_size

    if pad_bottom or pad_right:

        spatial = F.pad(
            spatial,
            (
                0, 0,
                0, pad_right,
                0, pad_bottom
            ),
            mode="constant",
            value=0
        )

    return spatial, pad_bottom, pad_right


# ============================================================
# 4. EFFECTIVE SHIFT CONFIGURATION
# ============================================================

def get_effective_shift(
    height,
    width,
    window_size,
    shift_size
):

    # Disable shifting independently for an axis
    # that contains only one window.

    shift_height = (
        shift_size
        if height > window_size
        else 0
    )

    shift_width = (
        shift_size
        if width > window_size
        else 0
    )

    return shift_height, shift_width


# ============================================================
# 5. SHIFTED WINDOW ATTENTION MASK
# ============================================================

def build_shifted_attention_mask(
    batch_size,
    height,
    width,
    window_size,
    shift_height,
    shift_width,
    device
):

    if min(batch_size, height, width, window_size) <= 0:

        raise ValueError(
            "Spatial configuration must be positive."
        )

    if not (
        0 <= shift_height < window_size
        and 0 <= shift_width < window_size
    ):

        raise ValueError(
            "Invalid shift configuration."
        )

    pad_bottom = (
        window_size - height % window_size
    ) % window_size

    pad_right = (
        window_size - width % window_size
    ) % window_size

    padded_height = height + pad_bottom

    padded_width = width + pad_right

    if not any([
        shift_height,
        shift_width,
        pad_bottom,
        pad_right
    ]):

        return None

    # --------------------------------------------------------
    # Identify positions that originated from wrapped
    # spatial boundaries after the cyclic shift.
    # --------------------------------------------------------

    rows = torch.arange(
        padded_height,
        device=device
    )

    columns = torch.arange(
        padded_width,
        device=device
    )

    row_wrapped = (
        rows + shift_height >= padded_height
    ).long()

    column_wrapped = (
        columns + shift_width >= padded_width
    ).long()

    region_ids = (
        row_wrapped[:, None] * 2
        + column_wrapped[None, :]
    )

    region_ids = region_ids.reshape(
        1,
        padded_height,
        padded_width,
        1
    )

    region_windows, _ = window_partition(
        region_ids,
        window_size,
        pad_if_needed=False
    )

    region_tokens = windows_to_tokens(
        region_windows
    ).squeeze(-1)

    # Tokens may communicate only when they
    # belong to the same non-wrapped region.

    boundary_mask = (
        region_tokens.unsqueeze(-1)
        == region_tokens.unsqueeze(-2)
    )

    # --------------------------------------------------------
    # Identify real and artificial padding tokens.
    # --------------------------------------------------------

    valid_spatial = torch.zeros(
        1,
        padded_height,
        padded_width,
        1,
        dtype=torch.bool,
        device=device
    )

    valid_spatial[
        :, :height, :width, :
    ] = True

    shifted_validity = cyclic_shift(
        valid_spatial,
        shift_height,
        shift_width
    )

    valid_windows, _ = window_partition(
        shifted_validity,
        window_size,
        pad_if_needed=False
    )

    valid_tokens = windows_to_tokens(
        valid_windows
    ).squeeze(-1)

    padding_mask = (
        valid_tokens.unsqueeze(-1)
        & valid_tokens.unsqueeze(-2)
    )

    # Combine boundary and padding protection.

    mask = boundary_mask & padding_mask

    # Allow padded queries to attend to themselves.
    # This prevents fully masked softmax rows.

    num_tokens = window_size ** 2

    identity = torch.eye(
        num_tokens,
        dtype=torch.bool,
        device=device
    ).unsqueeze(0)

    padded_query_mask = (
        ~valid_tokens.unsqueeze(-1)
    ) & identity

    mask = mask | padded_query_mask

    # Match the batch-major window ordering
    # produced by window_partition().

    mask = mask.repeat(
        batch_size, 1, 1
    )

    return mask


# ============================================================
# 6. SHIFTED WINDOW SELF-ATTENTION
# ============================================================

class ShiftedWindowSelfAttention(nn.Module):

    def __init__(
        self,
        dim=96,
        window_size=4,
        shift_size=2,
        num_heads=3,
        qkv_bias=True,
        attention_dropout=0.0,
        projection_dropout=0.0
    ):

        super().__init__()

        if (
            not isinstance(window_size, int)
            or isinstance(window_size, bool)
            or window_size <= 0
        ):

            raise ValueError(
                "Window size must be a positive integer."
            )

        if (
            not isinstance(shift_size, int)
            or isinstance(shift_size, bool)
            or not 0 <= shift_size < window_size
        ):

            raise ValueError(
                "Shift size must satisfy "
                "0 <= shift_size < window_size."
            )

        self.dim = dim

        self.window_size = window_size

        self.shift_size = shift_size

        self.num_heads = num_heads

        self.attention = WindowAttention(
            dim=dim,
            window_size=window_size,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            attention_dropout=attention_dropout,
            projection_dropout=projection_dropout
        )

    def forward(
        self,
        tokens,
        resolution,
        return_attention=False
    ):

        height, width = resolution

        spatial = tokens_to_spatial(
            tokens,
            resolution
        )

        batch_size = spatial.shape[0]

        # Determine whether shifting is required.

        shift_height, shift_width = (
            get_effective_shift(
                height,
                width,
                self.window_size,
                self.shift_size
            )
        )

        # Pad before shifting so the cyclic
        # operation uses the padded grid.

        padded_spatial, pad_bottom, pad_right = (
            pad_spatial(
                spatial,
                self.window_size
            )
        )

        shifted_spatial = cyclic_shift(
            padded_spatial,
            shift_height,
            shift_width
        )

        windows, metadata = window_partition(
            shifted_spatial,
            self.window_size,
            pad_if_needed=False
        )

        window_tokens = windows_to_tokens(
            windows
        )

        attention_mask = (
            build_shifted_attention_mask(
                batch_size=batch_size,
                height=height,
                width=width,
                window_size=self.window_size,
                shift_height=shift_height,
                shift_width=shift_width,
                device=tokens.device
            )
        )

        if return_attention:

            attended_tokens, probabilities = (
                self.attention(
                    window_tokens,
                    attention_mask=attention_mask,
                    return_attention=True
                )
            )

        else:

            attended_tokens = self.attention(
                window_tokens,
                attention_mask=attention_mask
            )

        attended_windows = tokens_to_windows(
            attended_tokens,
            self.window_size
        )

        attended_spatial = window_reverse(
            attended_windows,
            metadata
        )

        restored_spatial = reverse_cyclic_shift(
            attended_spatial,
            shift_height,
            shift_width
        )

        # Remove original spatial padding.

        restored_spatial = restored_spatial[
            :, :height, :width, :
        ].contiguous()

        output = spatial_to_tokens(
            restored_spatial
        )

        if return_attention:

            details = {
                "original_resolution": (
                    height, width
                ),
                "padded_resolution": (
                    height + pad_bottom,
                    width + pad_right
                ),
                "effective_shift": (
                    shift_height,
                    shift_width
                ),
                "windows_per_image": (
                    metadata.windows_per_image
                ),
                "total_windows": (
                    metadata.total_windows
                ),
                "attention_mask": attention_mask
            }

            return output, probabilities, details

        return output


# ============================================================
# 7. GENERAL UTILITIES
# ============================================================

def print_header(title):

    print("\n" + "=" * 80)

    print(f"TITAN - {title}")

    print("=" * 80)


def count_parameters(module):

    return sum(
        parameter.numel()
        for parameter in module.parameters()
    )


def validate_finite(tensor, name):

    if not torch.isfinite(tensor).all().item():

        raise RuntimeError(
            f"Non-finite values detected: {name}"
        )


# ============================================================
# 8. PARAMETER VALIDATION
# ============================================================

def validate_parameters(model):

    print_header(
        "SHIFTED ATTENTION PARAMETER ANALYSIS"
    )

    total = count_parameters(model)

    assert total == EXPECTED_PARAMETERS

    print("Embedding Dimension:", model.dim)

    print("Window Size:", model.window_size)

    print("Shift Size:", model.shift_size)

    print("Attention Heads:", model.num_heads)

    print(
        "Total Parameters:",
        f"{total:,}"
    )

    print("Additional Shift Parameters: 0")

    print("Parameter Validation: PASSED")


# ============================================================
# 9. CYCLIC SHIFT VALIDATION
# ============================================================

def validate_cyclic_shift(device):

    print_header(
        "CYCLIC SHIFT VALIDATION"
    )

    spatial = torch.arange(
        64,
        device=device
    ).reshape(
        1, 8, 8, 1
    )

    shifted = cyclic_shift(
        spatial, 2, 2
    )

    restored = reverse_cyclic_shift(
        shifted, 2, 2
    )

    assert shifted[0, 0, 0, 0].item() == 18

    assert torch.equal(
        spatial,
        restored
    )

    print("Original Grid:")

    print(spatial[0, :, :, 0].cpu())

    print("\nShifted Grid:")

    print(shifted[0, :, :, 0].cpu())

    print(
        "\nMaximum Reconstruction Difference:",
        (
            spatial - restored
        ).abs().max().item()
    )

    print("Cyclic Shift Validation: PASSED")


# ============================================================
# 10. BOUNDARY MASK VALIDATION
# ============================================================

def validate_boundary_mask(device):

    print_header(
        "SHIFTED WINDOW BOUNDARY MASK"
    )

    mask = build_shifted_attention_mask(
        batch_size=1,
        height=8,
        width=8,
        window_size=4,
        shift_height=2,
        shift_width=2,
        device=device
    )

    assert tuple(mask.shape) == (
        4, 16, 16
    )

    # Expected permitted attention pairs:
    #
    # Window 0: 16 x 16 = 256
    # Window 1: 2 x (8 x 8) = 128
    # Window 2: 2 x (8 x 8) = 128
    # Window 3: 4 x (4 x 4) = 64

    expected_counts = [
        256, 128, 128, 64
    ]

    allowed_counts = mask.sum(
        dim=(1, 2)
    ).tolist()

    assert allowed_counts == expected_counts

    assert mask.any(dim=-1).all().item()

    assert torch.equal(
        mask,
        mask.transpose(-2, -1)
    )

    print("Mask Shape:", tuple(mask.shape))

    for index, allowed in enumerate(
        allowed_counts
    ):

        print(
            f"Window {index + 1}: "
            f"{allowed} allowed pairs, "
            f"{256 - allowed} blocked pairs"
        )

    print(
        "Total Allowed Pairs:",
        sum(allowed_counts)
    )

    print(
        "Total Blocked Pairs:",
        (~mask).sum().item()
    )

    print("Boundary Mask Validation: PASSED")


# ============================================================
# 11. INDEPENDENT MASK REFERENCE VALIDATION
# ============================================================

def validate_mask_reference(device):

    print_header(
        "INDEPENDENT MASK REFERENCE"
    )

    configurations = [
        (16, 16, 4, 2, 2),
        (15, 17, 4, 2, 2),
        (3, 9, 4, 0, 2),
        (5, 7, 4, 0, 0)
    ]

    for height, width, window, sh, sw in configurations:

        mask = build_shifted_attention_mask(
            batch_size=1,
            height=height,
            width=width,
            window_size=window,
            shift_height=sh,
            shift_width=sw,
            device=device
        )

        padded_height = (
            (height + window - 1)
            // window * window
        )

        padded_width = (
            (width + window - 1)
            // window * window
        )

        expected_windows = []

        # Independent coordinate-based reference.
        # Determine the original position of every
        # token and its non-cyclic shifted region.

        for top in range(
            0, padded_height, window
        ):

            for left in range(
                0, padded_width, window
            ):

                positions = []

                for row in range(window):

                    for col in range(window):

                        original_row = (
                            top + row + sh
                        ) % padded_height

                        original_col = (
                            left + col + sw
                        ) % padded_width

                        valid = (
                            original_row < height
                            and original_col < width
                        )

                        group = (
                            (original_row - sh) // window,
                            (original_col - sw) // window
                        )

                        positions.append(
                            (valid, group)
                        )

                expected = []

                for i, (valid_i, group_i) in enumerate(
                    positions
                ):

                    row = []

                    for j, (valid_j, group_j) in enumerate(
                        positions
                    ):

                        allowed = (
                            valid_i
                            and valid_j
                            and group_i == group_j
                        )

                        if not valid_i and i == j:

                            allowed = True

                        row.append(allowed)

                    expected.append(row)

                expected_windows.append(expected)

        reference = torch.tensor(
            expected_windows,
            dtype=torch.bool,
            device=device
        )

        assert torch.equal(mask, reference)

        print(
            f"Resolution {height}x{width}, "
            f"shift ({sh}, {sw}): PASSED"
        )

    print("Mask Reference Validation: PASSED")


# ============================================================
# 12. FORWARD PROPAGATION VALIDATION
# ============================================================

def validate_forward(model, device):

    print_header(
        "SHIFTED ATTENTION FORWARD VALIDATION"
    )

    model.eval()

    tokens = torch.randn(
        BATCH_SIZE,
        GRID_SIZE ** 2,
        EMBED_DIM,
        device=device
    )

    with torch.inference_mode():

        output, probabilities, details = model(
            tokens,
            (GRID_SIZE, GRID_SIZE),
            return_attention=True
        )

    assert output.shape == tokens.shape

    assert tuple(probabilities.shape) == (
        32, 3, 16, 16
    )

    assert details["effective_shift"] == (
        2, 2
    )

    mask = details["attention_mask"]

    assert tuple(mask.shape) == (
        32, 16, 16
    )

    validate_finite(output, "output")

    validate_finite(
        probabilities,
        "attention probabilities"
    )

    row_sums = probabilities.sum(dim=-1)

    torch.testing.assert_close(
        row_sums,
        torch.ones_like(row_sums),
        rtol=1e-5,
        atol=1e-6
    )

    blocked = (
        ~mask.unsqueeze(1)
    ).expand_as(probabilities)

    blocked_probabilities = (
        probabilities.masked_select(blocked)
    )

    assert blocked_probabilities.numel() > 0

    assert torch.count_nonzero(
        blocked_probabilities
    ).item() == 0

    print("Input Shape:", tuple(tokens.shape))

    print(
        "Effective Shift:",
        details["effective_shift"]
    )

    print(
        "Windows Per Image:",
        details["windows_per_image"]
    )

    print(
        "Mask Shape:",
        tuple(mask.shape)
    )

    print(
        "Attention Shape:",
        tuple(probabilities.shape)
    )

    print(
        "Maximum Blocked Probability:",
        blocked_probabilities.max().item()
    )

    print(
        "Attention Memory:",
        f"{probabilities.numel() * 4 / 1024**2:.6f} MiB"
    )

    print("Output Shape:", tuple(output.shape))

    print("Output Device:", output.device)

    print("Forward Validation: PASSED")

    print("Probability Validation: PASSED")


# ============================================================
# 13. CROSS-WINDOW COMMUNICATION
# ============================================================

def validate_cross_window_communication(device):

    print_header(
        "CROSS-WINDOW COMMUNICATION"
    )

    regular = WindowSelfAttention(
        dim=EMBED_DIM,
        window_size=4,
        num_heads=NUM_HEADS
    ).to(device)

    shifted = ShiftedWindowSelfAttention(
        dim=EMBED_DIM,
        window_size=4,
        shift_size=2,
        num_heads=NUM_HEADS
    ).to(device)

    # Use identical learnable parameters.

    shifted.load_state_dict(
        regular.state_dict(),
        strict=True
    )

    regular.eval()

    shifted.eval()

    spatial = torch.randn(
        1, 8, 8, EMBED_DIM,
        device=device
    )

    modified = spatial.clone()

    # Modify a token near a regular window boundary.

    modified[:, 3, 3, :] += 10.0

    original_tokens = spatial_to_tokens(
        spatial
    )

    modified_tokens = spatial_to_tokens(
        modified
    )

    with torch.inference_mode():

        regular_original = regular(
            original_tokens, (8, 8)
        )

        regular_modified = regular(
            modified_tokens, (8, 8)
        )

        shifted_original = shifted(
            original_tokens, (8, 8)
        )

        shifted_modified = shifted(
            modified_tokens, (8, 8)
        )

    regular_difference = tokens_to_spatial(
        regular_modified - regular_original,
        (8, 8)
    ).abs()

    shifted_difference = tokens_to_spatial(
        shifted_modified - shifted_original,
        (8, 8)
    ).abs()

    # Position (3,4) belongs to another
    # regular window, but the same shifted window.

    regular_cross = regular_difference[
        0, 3, 4
    ].max().item()

    shifted_cross = shifted_difference[
        0, 3, 4
    ].max().item()

    assert regular_cross <= 1e-6

    assert shifted_cross > 1e-6

    print("Modified Token Position: (3, 3)")

    print("Neighboring Token Position: (3, 4)")

    print(
        "W-MSA Cross-Window Difference:",
        regular_cross
    )

    print(
        "SW-MSA Cross-Window Difference:",
        shifted_cross
    )

    print(
        "Cross-Window Communication: PASSED"
    )


# ============================================================
# 14. CYCLIC BOUNDARY ISOLATION
# ============================================================

def validate_boundary_isolation(model, device):

    print_header(
        "CYCLIC BOUNDARY ISOLATION"
    )

    model.eval()

    spatial = torch.randn(
        1, 8, 8, EMBED_DIM,
        device=device
    )

    modified = spatial.clone()

    modified[:, 0, 0, :] += 10.0

    with torch.inference_mode():

        original = model(
            spatial_to_tokens(spatial),
            (8, 8)
        )

        changed = model(
            spatial_to_tokens(modified),
            (8, 8)
        )

    difference = tokens_to_spatial(
        changed - original,
        (8, 8)
    ).abs()

    local_difference = difference[
        0, 0, 1
    ].max().item()

    wrapped_difference = difference[
        0, 7, 7
    ].max().item()

    assert local_difference > 1e-6

    assert wrapped_difference <= 1e-6

    print(
        "Local Token Difference:",
        local_difference
    )

    print(
        "Wrapped Boundary Difference:",
        wrapped_difference
    )

    print("Boundary Isolation: PASSED")


# ============================================================
# 15. ZERO-SHIFT EQUIVALENCE
# ============================================================

def validate_zero_shift(device):

    print_header(
        "ZERO-SHIFT W-MSA EQUIVALENCE"
    )

    regular = WindowSelfAttention(
        dim=EMBED_DIM,
        window_size=4,
        num_heads=NUM_HEADS
    ).to(device)

    shifted = ShiftedWindowSelfAttention(
        dim=EMBED_DIM,
        window_size=4,
        shift_size=0,
        num_heads=NUM_HEADS
    ).to(device)

    shifted.load_state_dict(
        regular.state_dict(),
        strict=True
    )

    regular.eval()

    shifted.eval()

    for height, width in [
        (16, 16),
        (15, 17)
    ]:

        tokens = torch.randn(
            BATCH_SIZE,
            height * width,
            EMBED_DIM,
            device=device
        )

        with torch.inference_mode():

            regular_output = regular(
                tokens,
                (height, width)
            )

            shifted_output = shifted(
                tokens,
                (height, width)
            )

        torch.testing.assert_close(
            regular_output,
            shifted_output,
            rtol=1e-5,
            atol=1e-6
        )

        difference = (
            regular_output - shifted_output
        ).abs().max().item()

        print(
            f"Resolution {height}x{width}: "
            f"maximum difference = {difference}"
        )

    print("Zero-Shift Equivalence: PASSED")


# ============================================================
# 16. PADDED ATTENTION VALIDATION
# ============================================================

def validate_padding(model, device):

    print_header(
        "SHIFTED WINDOW PADDING VALIDATION"
    )

    model.eval()

    height, width = 15, 17

    tokens = torch.randn(
        BATCH_SIZE,
        height * width,
        EMBED_DIM,
        device=device
    )

    with torch.inference_mode():

        output, probabilities, details = model(
            tokens,
            (height, width),
            return_attention=True
        )

    assert output.shape == tokens.shape

    assert details["padded_resolution"] == (
        16, 20
    )

    assert details["total_windows"] == 40

    assert tuple(probabilities.shape) == (
        40, 3, 16, 16
    )

    mask = details["attention_mask"]

    blocked = (
        ~mask.unsqueeze(1)
    ).expand_as(probabilities)

    assert torch.count_nonzero(
        probabilities.masked_select(blocked)
    ).item() == 0

    validate_finite(output, "padded output")

    validate_finite(
        probabilities,
        "padded probabilities"
    )

    row_sums = probabilities.sum(dim=-1)

    torch.testing.assert_close(
        row_sums,
        torch.ones_like(row_sums),
        rtol=1e-5,
        atol=1e-6
    )

    print(
        "Original Resolution:",
        details["original_resolution"]
    )

    print(
        "Padded Resolution:",
        details["padded_resolution"]
    )

    print(
        "Effective Shift:",
        details["effective_shift"]
    )

    print(
        "Total Windows:",
        details["total_windows"]
    )

    print("Output Shape:", tuple(output.shape))

    print("Maximum Blocked Probability: 0.0")

    print("Padding Validation: PASSED")


# ============================================================
# 17. BACKWARD PROPAGATION
# ============================================================

def validate_backward(model, device):

    print_header(
        "SHIFTED ATTENTION BACKWARD VALIDATION"
    )

    model.train()

    model.zero_grad(set_to_none=True)

    tokens = torch.randn(
        BATCH_SIZE,
        15 * 17,
        EMBED_DIM,
        device=device,
        requires_grad=True
    )

    output = model(
        tokens,
        (15, 17)
    )

    targets = torch.randn_like(output)

    loss = F.mse_loss(
        output,
        targets
    )

    validate_finite(loss, "loss")

    loss.backward()

    gradient_elements = 0

    gradient_norms = []

    for name, parameter in model.named_parameters():

        assert parameter.grad is not None

        validate_finite(
            parameter.grad,
            name
        )

        gradient_elements += (
            parameter.grad.numel()
        )

        gradient_norms.append(
            parameter.grad.detach()
            .norm()
            .square()
        )

        print(
            f"{name:<30}",
            tuple(parameter.grad.shape)
        )

    assert gradient_elements == (
        EXPECTED_PARAMETERS
    )

    assert tokens.grad is not None

    validate_finite(
        tokens.grad,
        "input gradients"
    )

    global_norm = torch.stack(
        gradient_norms
    ).sum().sqrt().item()

    assert global_norm > 0

    assert tokens.grad.norm().item() > 0

    print(
        "\nSynthetic Loss:",
        loss.item()
    )

    print(
        "Gradient Elements:",
        f"{gradient_elements:,}"
    )

    print(
        "Global Gradient Norm:",
        global_norm
    )

    print(
        "Input Gradient Norm:",
        tokens.grad.norm().item()
    )

    print("Gradient Coverage: 100%")

    print("Backward Validation: PASSED")

    model.zero_grad(set_to_none=True)


# ============================================================
# 18. HIERARCHICAL CONFIGURATIONS
# ============================================================

def validate_configurations(device):

    print_header(
        "HIERARCHICAL SHIFT CONFIGURATIONS"
    )

    configurations = [
        (16, 96, 3, 4, 2),
        (8, 192, 6, 4, 2),
        (4, 384, 12, 4, 2),
        (2, 768, 24, 2, 1)
    ]

    print(
        f"{'Grid':<10}"
        f"{'Dim':<10}"
        f"{'Heads':<10}"
        f"{'Window':<10}"
        f"{'Shift':<12}"
        f"{'Parameters':<15}"
    )

    print("-" * 67)

    for resolution, dim, heads, window, shift in configurations:

        model = ShiftedWindowSelfAttention(
            dim=dim,
            window_size=window,
            shift_size=shift,
            num_heads=heads
        ).to(device)

        model.eval()

        tokens = torch.randn(
            1,
            resolution ** 2,
            dim,
            device=device
        )

        with torch.inference_mode():

            output, probabilities, details = model(
                tokens,
                (resolution, resolution),
                return_attention=True
            )

        assert output.shape == tokens.shape

        validate_finite(
            output,
            "hierarchical output"
        )

        expected_shift = (
            shift
            if resolution > window
            else 0
        )

        assert details["effective_shift"] == (
            expected_shift,
            expected_shift
        )

        total = count_parameters(model)

        assert total == (
            4 * dim ** 2 + 4 * dim
        )

        grid = f"{resolution}x{resolution}"

        shift_text = str(
            details["effective_shift"]
        )

        print(
            f"{grid:<10}"
            f"{dim:<10}"
            f"{heads:<10}"
            f"{window:<10}"
            f"{shift_text:<12}"
            f"{total:<15,}"
        )

        del model, tokens, output, probabilities

    print(
        "\nConfiguration Validation: PASSED"
    )


# ============================================================
# 19. SINGLE-AXIS SHIFT VALIDATION
# ============================================================

def validate_single_axis_shift(model, device):

    print_header(
        "SINGLE-AXIS SHIFT VALIDATION"
    )

    model.eval()

    configurations = [
        (3, 9, (0, 2)),
        (9, 3, (2, 0)),
        (3, 3, (0, 0))
    ]

    for height, width, expected in configurations:

        tokens = torch.randn(
            1,
            height * width,
            EMBED_DIM,
            device=device
        )

        with torch.inference_mode():

            output, probabilities, details = model(
                tokens,
                (height, width),
                return_attention=True
            )

        assert output.shape == tokens.shape

        assert details["effective_shift"] == expected

        validate_finite(output, "output")

        validate_finite(
            probabilities,
            "probabilities"
        )

        print(
            f"Resolution {height}x{width}: "
            f"effective shift = {expected}"
        )

    print("Single-Axis Shift Validation: PASSED")


# ============================================================
# 20. COMPLETE W-MSA / SW-MSA INTEGRATION
# ============================================================

def validate_integration(device):

    print_header(
        "PATCH EMBEDDING W-MSA SW-MSA INTEGRATION"
    )

    patch_embedding = PatchEmbedding(
        image_size=IMAGE_SIZE,
        patch_size=2,
        in_channels=3,
        embed_dim=EMBED_DIM
    ).to(device)

    regular = WindowSelfAttention(
        dim=EMBED_DIM,
        window_size=WINDOW_SIZE,
        num_heads=NUM_HEADS
    ).to(device)

    shifted = ShiftedWindowSelfAttention(
        dim=EMBED_DIM,
        window_size=WINDOW_SIZE,
        shift_size=SHIFT_SIZE,
        num_heads=NUM_HEADS
    ).to(device)

    images = torch.randn(
        BATCH_SIZE,
        3,
        IMAGE_SIZE,
        IMAGE_SIZE,
        device=device,
        requires_grad=True
    )

    tokens, resolution = patch_embedding(
        images
    )

    regular_output = regular(
        tokens,
        resolution
    )

    shifted_output = shifted(
        regular_output,
        resolution
    )

    assert shifted_output.shape == tokens.shape

    targets = torch.randn_like(
        shifted_output
    )

    loss = F.mse_loss(
        shifted_output,
        targets
    )

    validate_finite(
        loss,
        "integration loss"
    )

    loss.backward()

    total_parameters = 0

    gradient_elements = 0

    for module in [
        patch_embedding,
        regular,
        shifted
    ]:

        for name, parameter in module.named_parameters():

            total_parameters += (
                parameter.numel()
            )

            assert parameter.grad is not None

            validate_finite(
                parameter.grad,
                name
            )

            gradient_elements += (
                parameter.grad.numel()
            )

    assert total_parameters == 75_936

    assert gradient_elements == total_parameters

    assert images.grad is not None

    validate_finite(
        images.grad,
        "image gradients"
    )

    assert images.grad.norm().item() > 0

    print("Input Images:", tuple(images.shape))

    print("Patch Tokens:", tuple(tokens.shape))

    print(
        "W-MSA Output:",
        tuple(regular_output.shape)
    )

    print(
        "SW-MSA Output:",
        tuple(shifted_output.shape)
    )

    print(
        "Combined Parameters:",
        f"{total_parameters:,}"
    )

    print(
        "Gradient Elements:",
        f"{gradient_elements:,}"
    )

    print("Gradient Coverage: 100%")

    print(
        "Integration Loss:",
        loss.item()
    )

    print("Integration Validation: PASSED")


# ============================================================
# 21. EVALUATION DETERMINISM
# ============================================================

def validate_evaluation(model, device):

    print_header(
        "SHIFTED ATTENTION EVALUATION"
    )

    model.eval()

    tokens = torch.randn(
        BATCH_SIZE,
        GRID_SIZE ** 2,
        EMBED_DIM,
        device=device
    )

    with torch.inference_mode():

        first = model(
            tokens,
            (GRID_SIZE, GRID_SIZE)
        )

        second = model(
            tokens,
            (GRID_SIZE, GRID_SIZE)
        )

    torch.testing.assert_close(
        first,
        second,
        rtol=1e-5,
        atol=1e-6
    )

    print(
        "Maximum Output Difference:",
        (first - second).abs().max().item()
    )

    print("Evaluation Validation: PASSED")


# ============================================================
# 22. INVALID INPUT VALIDATION
# ============================================================

def validate_invalid_inputs(model, device):

    print_header(
        "INVALID SHIFT CONFIGURATION VALIDATION"
    )

    cases = [
        (
            "Negative shift",
            lambda: ShiftedWindowSelfAttention(
                shift_size=-1
            )
        ),
        (
            "Shift equals window size",
            lambda: ShiftedWindowSelfAttention(
                window_size=4,
                shift_size=4
            )
        ),
        (
            "Shift exceeds window size",
            lambda: ShiftedWindowSelfAttention(
                window_size=4,
                shift_size=5
            )
        ),
        (
            "Invalid window size",
            lambda: ShiftedWindowSelfAttention(
                window_size=0
            )
        ),
        (
            "Incorrect spatial resolution",
            lambda: model(
                torch.randn(
                    2, 255, 96,
                    device=device
                ),
                (16, 16)
            )
        ),
        (
            "Incorrect embedding dimension",
            lambda: model(
                torch.randn(
                    2, 256, 48,
                    device=device
                ),
                (16, 16)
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
                f"Invalid input accepted: {name}"
            )

    print("Input Validation: PASSED")


# ============================================================
# 23. GPU MEMORY ANALYSIS
# ============================================================

def print_gpu_memory(device):

    if device.type != "cuda":

        return

    torch.cuda.synchronize(device)

    print_header("GPU MEMORY ANALYSIS")

    free_memory, total_memory = (
        torch.cuda.mem_get_info(device)
    )

    print(
        "Total VRAM:",
        f"{total_memory / 1024**2:.4f} MiB"
    )

    print(
        "Free VRAM:",
        f"{free_memory / 1024**2:.4f} MiB"
    )

    print(
        "Allocated VRAM:",
        f"{torch.cuda.memory_allocated(device) / 1024**2:.4f} MiB"
    )

    print(
        "Reserved VRAM:",
        f"{torch.cuda.memory_reserved(device) / 1024**2:.4f} MiB"
    )

    print(
        "Peak Allocated VRAM:",
        f"{torch.cuda.max_memory_allocated(device) / 1024**2:.4f} MiB"
    )

    print(
        "Peak Reserved VRAM:",
        f"{torch.cuda.max_memory_reserved(device) / 1024**2:.4f} MiB"
    )


# ============================================================
# 24. MAIN EXECUTION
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

        warmup_tensor = torch.zeros(
            1,
            device=device
        )

        torch.cuda.synchronize(device)

        del warmup_tensor

        torch.cuda.empty_cache()

        torch.cuda.reset_peak_memory_stats(0)

    print_header(
        "SWIN SHIFTED WINDOW SELF-ATTENTION"
    )

    print("PyTorch:", torch.__version__)

    print("Device:", device)

    if device.type == "cuda":

        print(
            "GPU:",
            torch.cuda.get_device_name(device)
        )

    model = ShiftedWindowSelfAttention(
        dim=EMBED_DIM,
        window_size=WINDOW_SIZE,
        shift_size=SHIFT_SIZE,
        num_heads=NUM_HEADS
    ).to(device)

    validate_parameters(model)

    validate_cyclic_shift(device)

    validate_boundary_mask(device)

    validate_mask_reference(device)

    validate_forward(model, device)

    validate_cross_window_communication(device)

    validate_boundary_isolation(model, device)

    validate_zero_shift(device)

    validate_padding(model, device)

    validate_backward(model, device)

    validate_configurations(device)

    validate_single_axis_shift(model, device)

    validate_integration(device)

    validate_evaluation(model, device)

    validate_invalid_inputs(model, device)

    print_gpu_memory(device)

    print_header(
        "SHIFTED WINDOW ATTENTION FINAL SUMMARY"
    )

    print("Architecture: Swin Transformer")

    print("Attention Type: SW-MSA")

    print("Window Size: 4 x 4")

    print("Shift Size: 2")

    print("Total Parameters: 37,248")

    print("Combined Pipeline Parameters: 75,936")

    print("Parameter Validation: PASSED")

    print("Cyclic Shift Validation: PASSED")

    print("Boundary Mask Validation: PASSED")

    print("Mask Reference Validation: PASSED")

    print("Forward Validation: PASSED")

    print("Probability Validation: PASSED")

    print("Cross-Window Communication: PASSED")

    print("Boundary Isolation: PASSED")

    print("Zero-Shift Equivalence: PASSED")

    print("Padding Validation: PASSED")

    print("Backward Validation: PASSED")

    print("Configuration Validation: PASSED")

    print("Single-Axis Shift Validation: PASSED")

    print("Integration Validation: PASSED")

    print("Evaluation Validation: PASSED")

    print("Input Validation: PASSED")

    print(
        "\nTITAN - SHIFTED WINDOW SELF-ATTENTION "
        "IMPLEMENTATION COMPLETED"
    )


if __name__ == "__main__":

    main()
