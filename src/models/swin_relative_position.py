
# ============================================================
# PROJECT TITAN
# Phase 8.6 - Relative Position Bias
# ============================================================

import torch
import torch.nn as nn
import torch.nn.functional as F

from swin_patch_embedding import PatchEmbedding

from swin_window_attention import (
    WindowAttention,
    WindowSelfAttention
)

from swin_shifted_attention import (
    ShiftedWindowSelfAttention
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

EXPECTED_BIAS_PARAMETERS = 147
EXPECTED_ATTENTION_PARAMETERS = 37_395
EXPECTED_PIPELINE_PARAMETERS = 76_230


# ============================================================
# 2. RELATIVE POSITION INDEX
# ============================================================

def build_relative_position_index(window_size):

    if (
        not isinstance(window_size, int)
        or isinstance(window_size, bool)
        or window_size <= 0
    ):
        raise ValueError(
            "Window size must be a positive integer."
        )

    coordinates = torch.arange(window_size)

    rows, columns = torch.meshgrid(
        coordinates,
        coordinates,
        indexing="ij"
    )

    coordinates = torch.stack(
        (rows, columns)
    )

    # Shape: 2, M*M

    flattened = coordinates.flatten(1)

    # Pairwise query-key relative coordinates.
    # Shape: 2, M*M, M*M

    relative = (
        flattened[:, :, None]
        - flattened[:, None, :]
    )

    # Shape: M*M, M*M, 2

    relative = relative.permute(
        1, 2, 0
    ).contiguous()

    # Convert negative coordinates into
    # non-negative table indices.

    relative += window_size - 1

    relative[:, :, 0] *= (
        2 * window_size - 1
    )

    position_index = relative.sum(dim=-1)

    return position_index.long()


# ============================================================
# 3. LEARNABLE RELATIVE POSITION BIAS
# ============================================================

class RelativePositionBias(nn.Module):

    def __init__(
        self,
        window_size=4,
        num_heads=3
    ):

        super().__init__()

        if (
            not isinstance(num_heads, int)
            or isinstance(num_heads, bool)
            or num_heads <= 0
        ):
            raise ValueError(
                "Number of heads must be positive."
            )

        position_index = (
            build_relative_position_index(
                window_size
            )
        )

        self.window_size = window_size
        self.num_heads = num_heads

        self.tokens_per_window = (
            window_size ** 2
        )

        self.num_relative_positions = (
            (2 * window_size - 1) ** 2
        )

        # Learnable bias table.

        self.relative_position_bias_table = (
            nn.Parameter(
                torch.zeros(
                    self.num_relative_positions,
                    num_heads
                )
            )
        )

        # Position indices are fixed, not trainable.
        # Registered buffers move with the model.

        self.register_buffer(
            "relative_position_index",
            position_index,
            persistent=True
        )

        nn.init.trunc_normal_(
            self.relative_position_bias_table,
            std=0.02
        )

    def forward(self):

        tokens = self.tokens_per_window

        bias = self.relative_position_bias_table[
            self.relative_position_index.reshape(-1)
        ]

        bias = bias.reshape(
            tokens,
            tokens,
            self.num_heads
        )

        # N,N,H -> H,N,N

        bias = bias.permute(
            2, 0, 1
        ).contiguous()

        return bias


# ============================================================
# 4. POSITION-AWARE WINDOW ATTENTION
# ============================================================

class PositionAwareWindowAttention(WindowAttention):

    def __init__(
        self,
        dim=96,
        window_size=4,
        num_heads=3,
        qkv_bias=True,
        attention_dropout=0.0,
        projection_dropout=0.0
    ):

        super().__init__(
            dim=dim,
            window_size=window_size,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            attention_dropout=attention_dropout,
            projection_dropout=projection_dropout
        )

        self.position_bias = RelativePositionBias(
            window_size=window_size,
            num_heads=num_heads
        )

    def forward(
        self,
        x,
        attention_mask=None,
        return_attention=False
    ):

        if x.ndim != 3:
            raise ValueError(
                "Expected window tokens BnW,N,C."
            )

        batch_windows, tokens, channels = x.shape

        if tokens != self.tokens_per_window:
            raise ValueError(
                "Invalid window token count."
            )

        if channels != self.dim:
            raise ValueError(
                "Invalid embedding dimension."
            )

        query, key, value = self.project_qkv(x)

        scores = (
            query * self.scale
        ) @ key.transpose(-2, -1)

        # Add learnable relative position bias
        # before softmax.

        position_bias = self.position_bias()

        scores = scores + position_bias.to(
            dtype=scores.dtype
        ).unsqueeze(0)

        # Apply existing boundary/padding masks.

        if attention_mask is not None:

            if attention_mask.dtype != torch.bool:
                raise ValueError(
                    "Attention mask must be boolean."
                )

            if attention_mask.device != x.device:
                raise ValueError(
                    "Mask and tokens must share a device."
                )

            if tuple(attention_mask.shape) != (
                batch_windows,
                tokens,
                tokens
            ):
                raise ValueError(
                    "Invalid attention mask shape."
                )

            if not attention_mask.any(
                dim=-1
            ).all().item():
                raise ValueError(
                    "Fully masked attention row."
                )

            scores = scores.masked_fill(
                ~attention_mask.unsqueeze(1),
                float("-inf")
            )

        probabilities = scores.softmax(dim=-1)

        attention = self.attention_dropout(
            probabilities
        )

        context = attention @ value

        context = context.transpose(
            1, 2
        ).reshape(
            batch_windows,
            tokens,
            self.dim
        )

        output = self.projection(context)

        output = self.projection_dropout(output)

        if return_attention:
            return output, probabilities

        return output


# ============================================================
# 5. POSITION-AWARE REGULAR WINDOW ATTENTION
# ============================================================

class PositionAwareWindowSelfAttention(
    WindowSelfAttention
):

    def __init__(
        self,
        dim=96,
        window_size=4,
        num_heads=3,
        qkv_bias=True,
        attention_dropout=0.0,
        projection_dropout=0.0
    ):

        super().__init__(
            dim=dim,
            window_size=window_size,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            attention_dropout=attention_dropout,
            projection_dropout=projection_dropout
        )

        self.attention = PositionAwareWindowAttention(
            dim=dim,
            window_size=window_size,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            attention_dropout=attention_dropout,
            projection_dropout=projection_dropout
        )


# ============================================================
# 6. POSITION-AWARE SHIFTED WINDOW ATTENTION
# ============================================================

class PositionAwareShiftedWindowSelfAttention(
    ShiftedWindowSelfAttention
):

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

        super().__init__(
            dim=dim,
            window_size=window_size,
            shift_size=shift_size,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            attention_dropout=attention_dropout,
            projection_dropout=projection_dropout
        )

        self.attention = PositionAwareWindowAttention(
            dim=dim,
            window_size=window_size,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            attention_dropout=attention_dropout,
            projection_dropout=projection_dropout
        )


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


def validate_gradients(module):

    elements = 0

    for name, parameter in module.named_parameters():

        assert parameter.grad is not None, name

        validate_finite(
            parameter.grad,
            name
        )

        elements += parameter.grad.numel()

    assert elements == count_parameters(module)

    return elements


# ============================================================
# 8. POSITION INDEX VALIDATION
# ============================================================

def validate_position_index(device):

    print_header(
        "RELATIVE POSITION INDEX VALIDATION"
    )

    for window_size in [1, 2, 4, 7]:

        index = build_relative_position_index(
            window_size
        ).to(device)

        tokens = window_size ** 2

        positions = (
            2 * window_size - 1
        ) ** 2

        assert index.shape == (tokens, tokens)

        assert index.dtype == torch.long

        assert index.min().item() == 0

        assert index.max().item() == positions - 1

        assert index.unique().numel() == positions

        center = positions // 2

        assert torch.all(
            index.diagonal() == center
        ).item()

        # Reversing query and key reverses
        # the relative coordinate.

        assert torch.all(
            index + index.T == positions - 1
        ).item()

        # Independent coordinate reference.

        reference = []

        for query in range(tokens):

            query_row, query_col = divmod(
                query, window_size
            )

            row = []

            for key in range(tokens):

                key_row, key_col = divmod(
                    key, window_size
                )

                delta_row = query_row - key_row

                delta_col = query_col - key_col

                expected = (
                    (delta_row + window_size - 1)
                    * (2 * window_size - 1)
                    + delta_col
                    + window_size - 1
                )

                row.append(expected)

            reference.append(row)

        reference = torch.tensor(
            reference,
            dtype=torch.long,
            device=device
        )

        assert torch.equal(index, reference)

        print(
            f"Window {window_size}x{window_size}: "
            f"{positions} unique positions - PASSED"
        )

    index = build_relative_position_index(4)

    print("\nPosition Index Shape:", tuple(index.shape))

    print("Minimum Index:", index.min().item())

    print("Maximum Index:", index.max().item())

    print("Center Index:", index[0, 0].item())

    print("\nPosition Index Validation: PASSED")


# ============================================================
# 9. BIAS TABLE VALIDATION
# ============================================================

def validate_bias_table(device):

    print_header(
        "RELATIVE POSITION BIAS TABLE"
    )

    module = RelativePositionBias(
        window_size=4,
        num_heads=3
    ).to(device)

    table = module.relative_position_bias_table

    bias = module()

    assert table.shape == (49, 3)

    assert bias.shape == (3, 16, 16)

    assert count_parameters(module) == 147

    assert table.requires_grad

    assert not (
        module.relative_position_index.requires_grad
    )

    assert bias.device == device

    validate_finite(bias, "relative position bias")

    # Confirm every head receives the correct
    # table entry for every query-key pair.

    index = module.relative_position_index

    expected = table[index].permute(2, 0, 1)

    torch.testing.assert_close(
        bias,
        expected
    )

    print("Bias Table Shape:", tuple(table.shape))

    print("Expanded Bias Shape:", tuple(bias.shape))

    print("Bias Parameters:", count_parameters(module))

    print("Bias Parameter Memory: 588 bytes")

    print(
        "Position Index Trainable:",
        module.relative_position_index.requires_grad
    )

    print("Bias Table Validation: PASSED")


# ============================================================
# 10. SHARED RELATIVE POSITION VALIDATION
# ============================================================

def validate_shared_positions(device):

    print_header(
        "SHARED RELATIVE POSITION VALIDATION"
    )

    module = RelativePositionBias(
        window_size=4,
        num_heads=3
    ).to(device)

    bias = module()

    # Token pairs (0,1), (4,5), (8,9)
    # all have relative displacement (0,-1).

    torch.testing.assert_close(
        bias[:, 0, 1],
        bias[:, 4, 5]
    )

    torch.testing.assert_close(
        bias[:, 4, 5],
        bias[:, 8, 9]
    )

    # All self-relative positions share
    # the same bias for each attention head.

    diagonal = bias.diagonal(
        dim1=-2,
        dim2=-1
    )

    expected = diagonal[:, :1].expand_as(
        diagonal
    )

    torch.testing.assert_close(
        diagonal,
        expected
    )

    print("Identical Displacement Sharing: PASSED")

    print("Self-Position Sharing: PASSED")

    print("Shared Position Validation: PASSED")


# ============================================================
# 11. PARAMETER ANALYSIS
# ============================================================

def validate_parameters(model):

    print_header(
        "POSITION-AWARE ATTENTION PARAMETERS"
    )

    qkv = count_parameters(model.qkv)

    projection = count_parameters(
        model.projection
    )

    bias = count_parameters(
        model.position_bias
    )

    total = count_parameters(model)

    assert qkv == 27_936

    assert projection == 9_312

    assert bias == EXPECTED_BIAS_PARAMETERS

    assert total == EXPECTED_ATTENTION_PARAMETERS

    print(f"QKV Parameters: {qkv:,}")

    print(f"Projection Parameters: {projection:,}")

    print(f"Relative Bias Parameters: {bias:,}")

    print(f"Total Parameters: {total:,}")

    print(
        "FP32 Parameter Memory:",
        f"{total * 4 / 1024:.4f} KiB"
    )

    print("Parameter Validation: PASSED")


# ============================================================
# 12. ATTENTION FORWARD VALIDATION
# ============================================================

def validate_forward(model, device):

    print_header(
        "POSITION-AWARE ATTENTION FORWARD"
    )

    model.eval()

    tokens = torch.randn(
        32, 16, 96,
        device=device
    )

    with torch.inference_mode():

        output, probabilities = model(
            tokens,
            return_attention=True
        )

    assert output.shape == tokens.shape

    assert probabilities.shape == (
        32, 3, 16, 16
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

    print("Input Shape:", tuple(tokens.shape))

    print(
        "Position Bias Shape:",
        tuple(model.position_bias().shape)
    )

    print(
        "Attention Shape:",
        tuple(probabilities.shape)
    )

    print("Output Shape:", tuple(output.shape))

    print("Output Device:", output.device)

    print("Forward Validation: PASSED")

    print("Probability Validation: PASSED")


# ============================================================
# 13. ZERO-BIAS EQUIVALENCE
# ============================================================

def validate_zero_bias(device):

    print_header(
        "ZERO-BIAS ATTENTION EQUIVALENCE"
    )

    baseline = WindowAttention(
        dim=96,
        window_size=4,
        num_heads=3
    ).to(device)

    enhanced = PositionAwareWindowAttention(
        dim=96,
        window_size=4,
        num_heads=3
    ).to(device)

    result = enhanced.load_state_dict(
        baseline.state_dict(),
        strict=False
    )

    assert not result.unexpected_keys

    assert set(result.missing_keys) == {
        "position_bias.relative_position_bias_table",
        "position_bias.relative_position_index"
    }

    baseline.eval()
    enhanced.eval()

    tokens = torch.randn(
        4, 16, 96,
        device=device
    )

    with torch.no_grad():

        enhanced.position_bias\
            .relative_position_bias_table.zero_()

        expected, expected_probabilities = baseline(
            tokens,
            return_attention=True
        )

        actual, actual_probabilities = enhanced(
            tokens,
            return_attention=True
        )

    torch.testing.assert_close(
        actual,
        expected,
        rtol=1e-5,
        atol=1e-6
    )

    torch.testing.assert_close(
        actual_probabilities,
        expected_probabilities,
        rtol=1e-5,
        atol=1e-6
    )

    print(
        "Maximum Output Difference:",
        (actual - expected).abs().max().item()
    )

    print(
        "Maximum Probability Difference:",
        (
            actual_probabilities
            - expected_probabilities
        ).abs().max().item()
    )

    print("Zero-Bias Equivalence: PASSED")


# ============================================================
# 14. INDEPENDENT PYTORCH REFERENCE
# ============================================================

def validate_reference(model, device):

    print_header(
        "POSITION-AWARE REFERENCE EQUIVALENCE"
    )

    model.eval()

    tokens = torch.randn(
        4, 16, 96,
        device=device
    )

    mask = torch.ones(
        4, 16, 16,
        dtype=torch.bool,
        device=device
    )

    # Block communication between two
    # groups of eight tokens.

    mask[:, :8, 8:] = False

    mask[:, 8:, :8] = False

    with torch.inference_mode():

        actual = model(
            tokens,
            attention_mask=mask
        )

        query, key, value = model.project_qkv(
            tokens
        )

        additive_mask = model.position_bias()

        additive_mask = additive_mask.unsqueeze(
            0
        ).expand(
            4, -1, -1, -1
        ).clone()

        additive_mask = additive_mask.masked_fill(
            ~mask.unsqueeze(1),
            float("-inf")
        )

        reference_context = (
            F.scaled_dot_product_attention(
                query,
                key,
                value,
                attn_mask=additive_mask,
                dropout_p=0.0,
                scale=model.scale
            )
        )

        reference_context = (
            reference_context.transpose(1, 2)
            .reshape(4, 16, 96)
        )

        reference = model.projection(
            reference_context
        )

    torch.testing.assert_close(
        actual,
        reference,
        rtol=1e-4,
        atol=1e-6
    )

    print(
        "Maximum Reference Difference:",
        (actual - reference).abs().max().item()
    )

    print("Reference Equivalence: PASSED")


# ============================================================
# 15. SPATIAL BIAS EFFECT VALIDATION
# ============================================================

def validate_bias_effect(device):

    print_header(
        "SPATIAL BIAS EFFECT VALIDATION"
    )

    model = PositionAwareWindowAttention(
        dim=96,
        window_size=4,
        num_heads=3
    ).to(device)

    model.eval()

    # Identical tokens produce identical
    # content-based QK scores within each head.

    tokens = torch.ones(
        1, 16, 96,
        device=device
    )

    with torch.no_grad():

        table = (
            model.position_bias
            .relative_position_bias_table
        )

        table.zero_()

        _, uniform = model(
            tokens,
            return_attention=True
        )

        torch.testing.assert_close(
            uniform,
            torch.full_like(uniform, 1 / 16),
            rtol=1e-5,
            atol=1e-6
        )

        # Strongly favor zero displacement
        # in attention head zero.

        center_index = 24

        table[center_index, 0] = 5.0

        _, biased = model(
            tokens,
            return_attention=True
        )

    self_probability = biased[
        0, 0, 0, 0
    ].item()

    other_probability = biased[
        0, 0, 0, 1
    ].item()

    assert self_probability > 0.9

    assert self_probability > other_probability

    # Other heads remain uniform.

    torch.testing.assert_close(
        biased[:, 1:],
        uniform[:, 1:],
        rtol=1e-5,
        atol=1e-6
    )

    print("Uniform Probability:", 1 / 16)

    print("Biased Self Probability:", self_probability)

    print("Other Token Probability:", other_probability)

    print("Independent Head Bias: PASSED")

    print("Spatial Bias Effect: PASSED")


# ============================================================
# 16. MASK COMPATIBILITY VALIDATION
# ============================================================

def validate_mask_compatibility(model, device):

    print_header(
        "RELATIVE BIAS MASK COMPATIBILITY"
    )

    model.eval()

    tokens = torch.randn(
        2, 16, 96,
        device=device
    )

    mask = torch.eye(
        16,
        dtype=torch.bool,
        device=device
    ).unsqueeze(0).expand(
        2, -1, -1
    )

    with torch.inference_mode():

        output, probabilities = model(
            tokens,
            attention_mask=mask,
            return_attention=True
        )

    expected = torch.eye(
        16,
        device=device
    ).reshape(
        1, 1, 16, 16
    ).expand_as(
        probabilities
    )

    torch.testing.assert_close(
        probabilities,
        expected,
        rtol=0,
        atol=0
    )

    validate_finite(output, "masked output")

    print("Maximum Blocked Probability: 0.0")

    print("Permitted Self Probability: 1.0")

    print("Mask Compatibility: PASSED")


# ============================================================
# 17. BACKWARD PROPAGATION VALIDATION
# ============================================================

def validate_backward(model, device):

    print_header(
        "RELATIVE POSITION BACKWARD VALIDATION"
    )

    model.train()

    model.zero_grad(set_to_none=True)

    tokens = torch.randn(
        8, 16, 96,
        device=device,
        requires_grad=True
    )

    output = model(tokens)

    loss = F.mse_loss(
        output,
        torch.randn_like(output)
    )

    validate_finite(loss, "loss")

    loss.backward()

    elements = validate_gradients(model)

    assert elements == EXPECTED_ATTENTION_PARAMETERS

    bias_gradient = (
        model.position_bias
        .relative_position_bias_table.grad
    )

    assert bias_gradient is not None

    assert bias_gradient.shape == (49, 3)

    validate_finite(
        bias_gradient,
        "relative position gradient"
    )

    bias_gradient_norm = (
        bias_gradient.norm().item()
    )

    assert bias_gradient_norm > 0

    assert tokens.grad is not None

    validate_finite(
        tokens.grad,
        "input gradient"
    )

    assert tokens.grad.norm().item() > 0

    print("Synthetic Loss:", loss.item())

    print(f"Gradient Elements: {elements:,}")

    print(
        "Bias Gradient Shape:",
        tuple(bias_gradient.shape)
    )

    print(
        "Bias Gradient Norm:",
        bias_gradient_norm
    )

    print("Gradient Coverage: 100%")

    print("Backward Validation: PASSED")

    model.zero_grad(set_to_none=True)


# ============================================================
# 18. OPTIMIZER UPDATE VALIDATION
# ============================================================

def validate_optimizer_update(device):

    print_header(
        "RELATIVE BIAS OPTIMIZER UPDATE"
    )

    model = PositionAwareWindowAttention(
        dim=96,
        window_size=4,
        num_heads=3
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-3,
        weight_decay=0.0,
        foreach=False
    )

    table = (
        model.position_bias
        .relative_position_bias_table
    )

    before = table.detach().clone()

    tokens = torch.randn(
        8, 16, 96,
        device=device
    )

    optimizer.zero_grad(set_to_none=True)

    output = model(tokens)

    loss = F.mse_loss(
        output,
        torch.randn_like(output)
    )

    loss.backward()

    validate_gradients(model)

    optimizer.step()

    difference = (
        table.detach() - before
    ).abs()

    assert difference.max().item() > 0

    validate_finite(table, "updated bias table")

    print(
        "Updated Bias Elements:",
        torch.count_nonzero(difference).item()
    )

    print(
        "Maximum Bias Update:",
        difference.max().item()
    )

    print("Optimizer Update Validation: PASSED")


# ============================================================
# 19. REGULAR AND SHIFTED WINDOW INTEGRATION
# ============================================================

def validate_window_integration(device):

    print_header(
        "POSITION-AWARE W-MSA AND SW-MSA"
    )

    regular = PositionAwareWindowSelfAttention(
        dim=96,
        window_size=4,
        num_heads=3
    ).to(device)

    shifted = PositionAwareShiftedWindowSelfAttention(
        dim=96,
        window_size=4,
        shift_size=2,
        num_heads=3
    ).to(device)

    assert count_parameters(regular) == 37_395

    assert count_parameters(shifted) == 37_395

    regular.eval()
    shifted.eval()

    for height, width in [
        (16, 16),
        (15, 17),
        (3, 9)
    ]:

        tokens = torch.randn(
            2,
            height * width,
            96,
            device=device
        )

        with torch.inference_mode():

            regular_output = regular(
                tokens,
                (height, width)
            )

            shifted_output, probabilities, details = (
                shifted(
                    regular_output,
                    (height, width),
                    return_attention=True
                )
            )

        assert regular_output.shape == tokens.shape

        assert shifted_output.shape == tokens.shape

        validate_finite(
            shifted_output,
            "shifted output"
        )

        mask = details["attention_mask"]

        if mask is not None:

            blocked = (
                ~mask.unsqueeze(1)
            ).expand_as(probabilities)

            assert torch.count_nonzero(
                probabilities.masked_select(blocked)
            ).item() == 0

        print(
            f"Resolution {height}x{width}: "
            f"{tuple(shifted_output.shape)} - PASSED"
        )

    print("Window Integration Validation: PASSED")


# ============================================================
# 20. HIERARCHICAL CONFIGURATION VALIDATION
# ============================================================

def validate_configurations(device):

    print_header(
        "HIERARCHICAL RELATIVE POSITION BIAS"
    )

    configurations = [
        (16, 96, 3, 4, 2),
        (8, 192, 6, 4, 2),
        (4, 384, 12, 4, 0),
        (2, 768, 24, 2, 0)
    ]

    print(
        f"{'Grid':<10}"
        f"{'Dim':<8}"
        f"{'Heads':<8}"
        f"{'Window':<9}"
        f"{'Bias Params':<14}"
        f"{'Total Params':<15}"
    )

    print("-" * 64)

    for grid, dim, heads, window, shift in configurations:

        model = PositionAwareShiftedWindowSelfAttention(
            dim=dim,
            window_size=window,
            shift_size=shift,
            num_heads=heads
        ).to(device)

        model.eval()

        bias_parameters = (
            (2 * window - 1) ** 2 * heads
        )

        expected_parameters = (
            4 * dim ** 2
            + 4 * dim
            + bias_parameters
        )

        assert count_parameters(model) == (
            expected_parameters
        )

        tokens = torch.randn(
            1,
            grid ** 2,
            dim,
            device=device
        )

        with torch.inference_mode():

            output = model(
                tokens,
                (grid, grid)
            )

        assert output.shape == tokens.shape

        validate_finite(output, "stage output")

        grid_text = f"{grid}x{grid}"

        print(
            f"{grid_text:<10}"
            f"{dim:<8}"
            f"{heads:<8}"
            f"{window:<9}"
            f"{bias_parameters:<14,}"
            f"{expected_parameters:<15,}"
        )

        del model, tokens, output

    print("\nConfiguration Validation: PASSED")


# ============================================================
# 21. COMPLETE PIPELINE INTEGRATION
# ============================================================

def validate_pipeline(device):

    print_header(
        "COMPLETE POSITION-AWARE SWIN PIPELINE"
    )

    patch_embedding = PatchEmbedding(
        image_size=32,
        patch_size=2,
        in_channels=3,
        embed_dim=96
    ).to(device)

    regular = PositionAwareWindowSelfAttention(
        dim=96,
        window_size=4,
        num_heads=3
    ).to(device)

    shifted = PositionAwareShiftedWindowSelfAttention(
        dim=96,
        window_size=4,
        shift_size=2,
        num_heads=3
    ).to(device)

    images = torch.randn(
        2, 3, 32, 32,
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

    loss = F.mse_loss(
        shifted_output,
        torch.randn_like(shifted_output)
    )

    validate_finite(loss, "pipeline loss")

    loss.backward()

    modules = [
        patch_embedding,
        regular,
        shifted
    ]

    parameters = sum(
        count_parameters(module)
        for module in modules
    )

    gradient_elements = sum(
        validate_gradients(module)
        for module in modules
    )

    assert parameters == (
        EXPECTED_PIPELINE_PARAMETERS
    )

    assert gradient_elements == parameters

    assert images.grad is not None

    validate_finite(
        images.grad,
        "image gradient"
    )

    assert images.grad.norm().item() > 0

    for module in [regular, shifted]:

        gradient = (
            module.attention.position_bias
            .relative_position_bias_table.grad
        )

        assert gradient.norm().item() > 0

    print("Input Images:", tuple(images.shape))

    print("Patch Tokens:", tuple(tokens.shape))

    print("W-MSA Output:", tuple(regular_output.shape))

    print("SW-MSA Output:", tuple(shifted_output.shape))

    print(f"Combined Parameters: {parameters:,}")

    print(f"Gradient Elements: {gradient_elements:,}")

    print("Gradient Coverage: 100%")

    print("Integration Loss:", loss.item())

    print("Pipeline Integration: PASSED")


# ============================================================
# 22. STATE DICTIONARY VALIDATION
# ============================================================

def validate_state_dict(model, device):

    print_header(
        "POSITION BIAS STATE DICTIONARY"
    )

    restored = PositionAwareWindowAttention(
        dim=96,
        window_size=4,
        num_heads=3
    ).to(device)

    restored.load_state_dict(
        model.state_dict(),
        strict=True
    )

    model.eval()
    restored.eval()

    tokens = torch.randn(
        2, 16, 96,
        device=device
    )

    with torch.inference_mode():

        original_output = model(tokens)

        restored_output = restored(tokens)

    torch.testing.assert_close(
        original_output,
        restored_output,
        rtol=1e-5,
        atol=1e-6
    )

    print(
        "Maximum Restored Output Difference:",
        (
            original_output - restored_output
        ).abs().max().item()
    )

    print("State Dictionary Validation: PASSED")


# ============================================================
# 23. INVALID INPUT VALIDATION
# ============================================================

def validate_invalid_inputs(model, device):

    print_header(
        "INVALID POSITION CONFIGURATION"
    )

    cases = [
        (
            "Invalid window size",
            lambda: RelativePositionBias(
                window_size=0
            )
        ),
        (
            "Invalid head count",
            lambda: RelativePositionBias(
                num_heads=0
            )
        ),
        (
            "Invalid window token count",
            lambda: model(
                torch.randn(
                    2, 15, 96,
                    device=device
                )
            )
        ),
        (
            "Fully masked attention",
            lambda: model(
                torch.randn(
                    2, 16, 96,
                    device=device
                ),
                attention_mask=torch.zeros(
                    2, 16, 16,
                    dtype=torch.bool,
                    device=device
                )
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
# 24. GPU MEMORY ANALYSIS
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
# 25. MAIN EXECUTION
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

        warmup = torch.zeros(
            1,
            device=device
        )

        torch.cuda.synchronize(device)

        del warmup

        torch.cuda.empty_cache()

        torch.cuda.reset_peak_memory_stats(0)

    print_header(
        "SWIN RELATIVE POSITION BIAS"
    )

    print("PyTorch:", torch.__version__)

    print("Device:", device)

    if device.type == "cuda":

        print(
            "GPU:",
            torch.cuda.get_device_name(device)
        )

    model = PositionAwareWindowAttention(
        dim=EMBED_DIM,
        window_size=WINDOW_SIZE,
        num_heads=NUM_HEADS
    ).to(device)

    validate_position_index(device)

    validate_bias_table(device)

    validate_shared_positions(device)

    validate_parameters(model)

    validate_forward(model, device)

    validate_zero_bias(device)

    validate_reference(model, device)

    validate_bias_effect(device)

    validate_mask_compatibility(model, device)

    validate_backward(model, device)

    validate_optimizer_update(device)

    validate_window_integration(device)

    validate_configurations(device)

    validate_pipeline(device)

    validate_state_dict(model, device)

    validate_invalid_inputs(model, device)

    print_gpu_memory(device)

    print_header(
        "RELATIVE POSITION BIAS FINAL SUMMARY"
    )

    print("Architecture: Swin Transformer")

    print("Window Size: 4 x 4")

    print("Unique Relative Positions: 49")

    print("Relative Bias Parameters: 147")

    print("Attention Parameters: 37,395")

    print("Combined Pipeline Parameters: 76,230")

    print("Position Index Validation: PASSED")

    print("Bias Table Validation: PASSED")

    print("Shared Position Validation: PASSED")

    print("Parameter Validation: PASSED")

    print("Forward Validation: PASSED")

    print("Probability Validation: PASSED")

    print("Zero-Bias Equivalence: PASSED")

    print("Reference Equivalence: PASSED")

    print("Spatial Bias Effect: PASSED")

    print("Mask Compatibility: PASSED")

    print("Backward Validation: PASSED")

    print("Optimizer Update Validation: PASSED")

    print("Window Integration Validation: PASSED")

    print("Configuration Validation: PASSED")

    print("Pipeline Integration: PASSED")

    print("State Dictionary Validation: PASSED")

    print("Input Validation: PASSED")

    print(
        "\nTITAN - RELATIVE POSITION BIAS "
        "IMPLEMENTATION COMPLETED"
    )


if __name__ == "__main__":

    main()

