
# ============================================================
# PROJECT TITAN
# Phase 8.4 - Window-Based Self-Attention (W-MSA)
# ============================================================

import torch
import torch.nn as nn
import torch.nn.functional as F

from swin_patch_embedding import PatchEmbedding
from swin_attention import MultiHeadSelfAttention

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
EMBED_DIM = 96
NUM_HEADS = 3

EXPECTED_PARAMETERS = 37_248


# ============================================================
# 2. WINDOW ATTENTION MODULE
# ============================================================

class WindowAttention(MultiHeadSelfAttention):

    def __init__(
        self,
        dim=96,
        window_size=4,
        num_heads=3,
        qkv_bias=True,
        attention_dropout=0.0,
        projection_dropout=0.0
    ):

        if (
            not isinstance(window_size, int)
            or isinstance(window_size, bool)
            or window_size <= 0
        ):
            raise ValueError(
                "Window size must be a positive integer."
            )

        super().__init__(
            dim=dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            attention_dropout=attention_dropout,
            projection_dropout=projection_dropout
        )

        self.window_size = window_size
        self.tokens_per_window = window_size ** 2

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
                f"Expected {self.tokens_per_window} "
                f"tokens per window, received {tokens}."
            )

        if channels != self.dim:
            raise ValueError(
                "Invalid embedding dimension."
            )

        # Reuse QKV projection from Phase 8.2.

        query, key, value = self.project_qkv(x)

        # BnW,H,N,D -> BnW,H,N,N

        scores = (
            query * self.scale
        ) @ key.transpose(-2, -1)

        # Optional boolean mask.
        # True means attention is permitted.
        # False means attention is blocked.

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
                    "Expected mask shape BnW,N,N."
                )

            if not attention_mask.any(
                dim=-1
            ).all().item():
                raise ValueError(
                    "Every query must have at least "
                    "one permitted key."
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
# 3. PADDING ATTENTION MASK
# ============================================================

def build_padding_attention_mask(
    metadata,
    device
):

    # No padding means every token is valid.

    if (
        metadata.pad_bottom == 0
        and metadata.pad_right == 0
    ):
        return None

    valid_spatial = torch.ones(
        metadata.batch_size,
        metadata.original_height,
        metadata.original_width,
        1,
        dtype=torch.bool,
        device=device
    )

    valid_windows, _ = window_partition(
        valid_spatial,
        metadata.window_size,
        pad_if_needed=True
    )

    valid_tokens = windows_to_tokens(
        valid_windows
    ).squeeze(-1)

    num_tokens = metadata.tokens_per_window

    # Real queries may attend only to real keys.

    mask = (
        valid_tokens.unsqueeze(-1)
        & valid_tokens.unsqueeze(-2)
    )

    # Padded queries attend only to themselves.
    # This prevents fully masked softmax rows.
    # Their outputs are removed during reversal.

    identity = torch.eye(
        num_tokens,
        dtype=torch.bool,
        device=device
    ).unsqueeze(0)

    padded_query_mask = (
        ~valid_tokens.unsqueeze(-1)
    ) & identity

    mask = mask | padded_query_mask

    return mask


# ============================================================
# 4. COMPLETE WINDOW SELF-ATTENTION LAYER
# ============================================================

class WindowSelfAttention(nn.Module):

    def __init__(
        self,
        dim=96,
        window_size=4,
        num_heads=3,
        qkv_bias=True,
        attention_dropout=0.0,
        projection_dropout=0.0
    ):

        super().__init__()

        self.dim = dim
        self.window_size = window_size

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

        # B,N,C -> B,H,W,C

        spatial = tokens_to_spatial(
            tokens,
            resolution
        )

        # B,H,W,C -> BnW,M,M,C

        windows, metadata = window_partition(
            spatial,
            self.window_size,
            pad_if_needed=True
        )

        # BnW,M,M,C -> BnW,M*M,C

        window_tokens = windows_to_tokens(
            windows
        )

        attention_mask = build_padding_attention_mask(
            metadata,
            tokens.device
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

        output = spatial_to_tokens(
            attended_spatial
        )

        if return_attention:
            return output, probabilities, metadata

        return output


# ============================================================
# 5. GENERAL UTILITIES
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


def tensor_memory_mib(tensor):

    return (
        tensor.numel()
        * tensor.element_size()
        / 1024**2
    )


# ============================================================
# 6. PARAMETER VALIDATION
# ============================================================

def validate_parameters(model):

    print_header(
        "WINDOW ATTENTION PARAMETER ANALYSIS"
    )

    total = count_parameters(model)

    qkv_parameters = count_parameters(
        model.attention.qkv
    )

    projection_parameters = count_parameters(
        model.attention.projection
    )

    assert total == EXPECTED_PARAMETERS

    assert qkv_parameters == 27_936

    assert projection_parameters == 9_312

    print("Embedding Dimension:", model.dim)

    print("Window Size:", model.window_size)

    print(
        "Attention Heads:",
        model.attention.num_heads
    )

    print(
        "Head Dimension:",
        model.attention.head_dim
    )

    print(
        "QKV Parameters:",
        f"{qkv_parameters:,}"
    )

    print(
        "Projection Parameters:",
        f"{projection_parameters:,}"
    )

    print(
        "Total Parameters:",
        f"{total:,}"
    )

    print(
        "Parameter Memory:",
        f"{total * 4 / 1024:.4f} KiB"
    )

    print("Parameter Validation: PASSED")


# ============================================================
# 7. FORWARD PROPAGATION VALIDATION
# ============================================================

def validate_forward(model, device):

    print_header(
        "WINDOW ATTENTION FORWARD VALIDATION"
    )

    model.eval()

    tokens = torch.randn(
        BATCH_SIZE,
        GRID_SIZE ** 2,
        EMBED_DIM,
        device=device
    )

    with torch.inference_mode():

        output, probabilities, metadata = model(
            tokens,
            (GRID_SIZE, GRID_SIZE),
            return_attention=True
        )

    assert output.shape == tokens.shape

    assert tuple(probabilities.shape) == (
        32, 3, 16, 16
    )

    assert metadata.windows_per_image == 16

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
        "Windows Per Image:",
        metadata.windows_per_image
    )

    print(
        "Total Windows:",
        metadata.total_windows
    )

    print(
        "Tokens Per Window:",
        metadata.tokens_per_window
    )

    print(
        "Attention Shape:",
        tuple(probabilities.shape)
    )

    print(
        "Attention Memory:",
        f"{tensor_memory_mib(probabilities):.6f} MiB"
    )

    print("Output Shape:", tuple(output.shape))

    print("Output Device:", output.device)

    print("Output Dtype:", output.dtype)

    print("Forward Validation: PASSED")

    print("Probability Validation: PASSED")


# ============================================================
# 8. REFERENCE EQUIVALENCE VALIDATION
# ============================================================

def validate_reference(model, device):

    print_header(
        "WINDOW ATTENTION REFERENCE EQUIVALENCE"
    )

    model.eval()

    reference = nn.MultiheadAttention(
        embed_dim=EMBED_DIM,
        num_heads=NUM_HEADS,
        dropout=0.0,
        bias=True,
        batch_first=True
    ).to(device)

    reference.eval()

    with torch.no_grad():

        reference.in_proj_weight.copy_(
            model.attention.qkv.weight
        )

        reference.in_proj_bias.copy_(
            model.attention.qkv.bias
        )

        reference.out_proj.weight.copy_(
            model.attention.projection.weight
        )

        reference.out_proj.bias.copy_(
            model.attention.projection.bias
        )

        tokens = torch.randn(
            BATCH_SIZE,
            GRID_SIZE ** 2,
            EMBED_DIM,
            device=device
        )

        actual, actual_probabilities, _ = model(
            tokens,
            (GRID_SIZE, GRID_SIZE),
            return_attention=True
        )

        spatial = tokens_to_spatial(
            tokens,
            (GRID_SIZE, GRID_SIZE)
        )

        windows, metadata = window_partition(
            spatial,
            WINDOW_SIZE
        )

        window_tokens = windows_to_tokens(
            windows
        )

        reference_output, reference_probabilities = (
            reference(
                window_tokens,
                window_tokens,
                window_tokens,
                need_weights=True,
                average_attn_weights=False
            )
        )

        reference_windows = tokens_to_windows(
            reference_output,
            WINDOW_SIZE
        )

        reference_spatial = window_reverse(
            reference_windows,
            metadata
        )

        reference_tokens = spatial_to_tokens(
            reference_spatial
        )

        torch.testing.assert_close(
            actual,
            reference_tokens,
            rtol=1e-4,
            atol=1e-6
        )

        torch.testing.assert_close(
            actual_probabilities,
            reference_probabilities,
            rtol=1e-4,
            atol=1e-6
        )

    print(
        "Maximum Output Difference:",
        (
            actual - reference_tokens
        ).abs().max().item()
    )

    print(
        "Maximum Attention Difference:",
        (
            actual_probabilities
            - reference_probabilities
        ).abs().max().item()
    )

    print(
        "Reference Equivalence: PASSED"
    )


# ============================================================
# 9. PADDING MASK VALIDATION
# ============================================================

def validate_padding_mask(model, device):

    print_header(
        "PADDING ATTENTION MASK VALIDATION"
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

        output, probabilities, metadata = model(
            tokens,
            (height, width),
            return_attention=True
        )

    mask = build_padding_attention_mask(
        metadata,
        device
    )

    assert mask is not None

    assert output.shape == tokens.shape

    assert metadata.padded_height == 16

    assert metadata.padded_width == 20

    assert metadata.total_windows == 40

    assert tuple(probabilities.shape) == (
        40, 3, 16, 16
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

    row_sums = probabilities.sum(dim=-1)

    torch.testing.assert_close(
        row_sums,
        torch.ones_like(row_sums),
        rtol=1e-5,
        atol=1e-6
    )

    validate_finite(output, "padded output")

    validate_finite(
        probabilities,
        "masked probabilities"
    )

    print(
        "Original Resolution:",
        (height, width)
    )

    print(
        "Padded Resolution:",
        (
            metadata.padded_height,
            metadata.padded_width
        )
    )

    print(
        "Padding:",
        (
            metadata.pad_bottom,
            metadata.pad_right
        )
    )

    print(
        "Attention Mask Shape:",
        tuple(mask.shape)
    )

    print(
        "Masked Attention Shape:",
        tuple(probabilities.shape)
    )

    print(
        "Maximum Blocked Probability:",
        blocked_probabilities.max().item()
    )

    print(
        "Reconstructed Output:",
        tuple(output.shape)
    )

    print("Padding Mask Validation: PASSED")


# ============================================================
# 10. MASKED TOKEN INDEPENDENCE
# ============================================================

def validate_mask_independence(model, device):

    print_header(
        "MASKED TOKEN INDEPENDENCE VALIDATION"
    )

    model.eval()

    spatial = torch.randn(
        1, 5, 7, EMBED_DIM,
        device=device
    )

    windows, metadata = window_partition(
        spatial,
        WINDOW_SIZE
    )

    tokens = windows_to_tokens(windows)

    mask = build_padding_attention_mask(
        metadata,
        device
    )

    valid_spatial = torch.ones(
        1, 5, 7, 1,
        dtype=torch.bool,
        device=device
    )

    valid_windows, _ = window_partition(
        valid_spatial,
        WINDOW_SIZE
    )

    valid_tokens = windows_to_tokens(
        valid_windows
    ).squeeze(-1)

    modified_tokens = tokens.clone()

    # Modify only padded token values.

    modified_tokens[~valid_tokens] = (
        torch.randn_like(
            modified_tokens[~valid_tokens]
        ) * 100
    )

    with torch.inference_mode():

        original_output = model.attention(
            tokens,
            attention_mask=mask
        )

        modified_output = model.attention(
            modified_tokens,
            attention_mask=mask
        )

    original_valid = original_output[
        valid_tokens
    ]

    modified_valid = modified_output[
        valid_tokens
    ]

    torch.testing.assert_close(
        original_valid,
        modified_valid,
        rtol=1e-5,
        atol=1e-6
    )

    difference = (
        original_valid - modified_valid
    ).abs().max().item()

    print(
        "Maximum Valid Token Difference:",
        difference
    )

    print(
        "Masked Token Independence: PASSED"
    )


# ============================================================
# 11. WINDOW ISOLATION VALIDATION
# ============================================================

def validate_window_isolation(model, device):

    print_header(
        "WINDOW ATTENTION ISOLATION"
    )

    model.eval()

    spatial = torch.randn(
        1,
        GRID_SIZE,
        GRID_SIZE,
        EMBED_DIM,
        device=device
    )

    modified = spatial.clone()

    # Modify only the top-left window.

    modified[:, :4, :4, :] += 5.0

    with torch.inference_mode():

        original_output = model(
            spatial_to_tokens(spatial),
            (GRID_SIZE, GRID_SIZE)
        )

        modified_output = model(
            spatial_to_tokens(modified),
            (GRID_SIZE, GRID_SIZE)
        )

    original_output = tokens_to_spatial(
        original_output,
        (GRID_SIZE, GRID_SIZE)
    )

    modified_output = tokens_to_spatial(
        modified_output,
        (GRID_SIZE, GRID_SIZE)
    )

    difference = (
        original_output - modified_output
    ).abs()

    changed_difference = difference[
        :, :4, :4, :
    ].max().item()

    unaffected_mask = torch.ones(
        GRID_SIZE,
        GRID_SIZE,
        dtype=torch.bool,
        device=device
    )

    unaffected_mask[:4, :4] = False

    unaffected_difference = difference[
        :, unaffected_mask, :
    ].max().item()

    assert changed_difference > 0

    assert unaffected_difference <= 1e-6

    print(
        "Modified Window Difference:",
        changed_difference
    )

    print(
        "Other Windows Difference:",
        unaffected_difference
    )

    print("Window Isolation Validation: PASSED")


# ============================================================
# 12. BACKWARD PROPAGATION VALIDATION
# ============================================================

def validate_backward(model, device):

    print_header(
        "WINDOW ATTENTION BACKWARD VALIDATION"
    )

    model.train()

    model.zero_grad(set_to_none=True)

    # Use a non-divisible resolution to also
    # validate gradients through padded attention.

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

    loss = F.mse_loss(output, targets)

    validate_finite(loss, "loss")

    loss.backward()

    gradient_elements = 0
    gradient_norms = []

    for name, parameter in (
        model.named_parameters()
    ):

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
        f"{loss.item():.8f}"
    )

    print(
        "Gradient Elements:",
        f"{gradient_elements:,}"
    )

    print(
        "Global Gradient Norm:",
        f"{global_norm:.8f}"
    )

    print(
        "Input Gradient Norm:",
        f"{tokens.grad.norm().item():.8f}"
    )

    print("Gradient Coverage: 100%")

    print("Backward Validation: PASSED")

    model.zero_grad(set_to_none=True)


# ============================================================
# 13. HIERARCHICAL CONFIGURATION VALIDATION
# ============================================================

def validate_configurations(device):

    print_header(
        "HIERARCHICAL WINDOW ATTENTION"
    )

    configurations = [
        (16, 96, 3, 4),
        (8, 192, 6, 4),
        (4, 384, 12, 4),
        (2, 768, 24, 2)
    ]

    print(
        f"{'Grid':<10}"
        f"{'Dim':<10}"
        f"{'Heads':<10}"
        f"{'Window':<10}"
        f"{'Windows':<10}"
        f"{'Parameters':<15}"
    )

    print("-" * 65)

    for resolution, dim, heads, window in (
        configurations
    ):

        model = WindowSelfAttention(
            dim=dim,
            window_size=window,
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

            output, probabilities, metadata = (
                model(
                    tokens,
                    (resolution, resolution),
                    return_attention=True
                )
            )

        assert output.shape == tokens.shape

        validate_finite(
            output,
            "configuration output"
        )

        total = count_parameters(model)

        assert total == (
            4 * dim ** 2 + 4 * dim
        )

        grid = f"{resolution}x{resolution}"

        print(
            f"{grid:<10}"
            f"{dim:<10}"
            f"{heads:<10}"
            f"{window:<10}"
            f"{metadata.windows_per_image:<10}"
            f"{total:<15,}"
        )

        del model, tokens, output, probabilities

    print(
        "\nConfiguration Validation: PASSED"
    )


# ============================================================
# 14. PATCH EMBEDDING INTEGRATION
# ============================================================

def validate_integration(device):

    print_header(
        "PATCH EMBEDDING W-MSA INTEGRATION"
    )

    patch_embedding = PatchEmbedding(
        image_size=IMAGE_SIZE,
        patch_size=2,
        in_channels=3,
        embed_dim=EMBED_DIM
    ).to(device)

    window_attention = WindowSelfAttention(
        dim=EMBED_DIM,
        window_size=WINDOW_SIZE,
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

    output = window_attention(
        tokens,
        resolution
    )

    targets = torch.randn_like(output)

    loss = F.mse_loss(output, targets)

    validate_finite(loss, "integration loss")

    loss.backward()

    total_parameters = 0
    gradient_elements = 0

    for module in [
        patch_embedding,
        window_attention
    ]:

        for name, parameter in (
            module.named_parameters()
        ):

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

    assert total_parameters == 38_688

    assert gradient_elements == (
        total_parameters
    )

    assert images.grad is not None

    validate_finite(
        images.grad,
        "image gradients"
    )

    assert images.grad.norm().item() > 0

    print("Input Images:", tuple(images.shape))

    print("Patch Tokens:", tuple(tokens.shape))

    print("Patch Resolution:", resolution)

    print("W-MSA Output:", tuple(output.shape))

    print(
        "Combined Parameters:",
        f"{total_parameters:,}"
    )

    print(
        "Gradient Elements:",
        f"{gradient_elements:,}"
    )

    print(
        "Integration Loss:",
        f"{loss.item():.8f}"
    )

    print("Gradient Coverage: 100%")

    print("Integration Validation: PASSED")


# ============================================================
# 15. EVALUATION DETERMINISM
# ============================================================

def validate_evaluation(model, device):

    print_header(
        "EVALUATION DETERMINISM"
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
# 16. INVALID INPUT VALIDATION
# ============================================================

def validate_invalid_inputs(model, device):

    print_header(
        "INVALID INPUT VALIDATION"
    )

    tokens = torch.randn(
        2, 16, 96,
        device=device
    )

    invalid_cases = [
        (
            "Incorrect window token count",
            lambda: model.attention(
                tokens[:, :-1]
            )
        ),
        (
            "Incorrect embedding dimension",
            lambda: model.attention(
                tokens[:, :, :48]
            )
        ),
        (
            "Incorrect spatial resolution",
            lambda: model(
                tokens,
                (8, 8)
            )
        ),
        (
            "Incorrect mask shape",
            lambda: model.attention(
                tokens,
                attention_mask=torch.ones(
                    2, 8, 8,
                    dtype=torch.bool,
                    device=device
                )
            )
        ),
        (
            "Fully masked attention rows",
            lambda: model.attention(
                tokens,
                attention_mask=torch.zeros(
                    2, 16, 16,
                    dtype=torch.bool,
                    device=device
                )
            )
        ),
        (
            "Invalid mask dtype",
            lambda: model.attention(
                tokens,
                attention_mask=torch.ones(
                    2, 16, 16,
                    device=device
                )
            )
        )
    ]

    for name, operation in invalid_cases:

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
# 17. COMPUTATIONAL COMPLEXITY ANALYSIS
# ============================================================

def analyze_complexity():

    print_header(
        "W-MSA COMPUTATIONAL COMPLEXITY"
    )

    num_tokens = GRID_SIZE ** 2

    window_tokens = WINDOW_SIZE ** 2

    projection_macs = (
        4 * num_tokens * EMBED_DIM ** 2
    )

    global_attention_macs = (
        2 * num_tokens ** 2 * EMBED_DIM
    )

    window_attention_macs = (
        2 * num_tokens
        * window_tokens
        * EMBED_DIM
    )

    global_total = (
        projection_macs
        + global_attention_macs
    )

    window_total = (
        projection_macs
        + window_attention_macs
    )

    reduction = (
        1 - window_total / global_total
    ) * 100

    global_scores = (
        BATCH_SIZE
        * NUM_HEADS
        * num_tokens ** 2
    )

    window_scores = (
        BATCH_SIZE
        * NUM_HEADS
        * num_tokens
        * window_tokens
    )

    print(
        "Projection MACs Per Image:",
        f"{projection_macs:,}"
    )

    print(
        "Global Attention MACs Per Image:",
        f"{global_attention_macs:,}"
    )

    print(
        "Window Attention MACs Per Image:",
        f"{window_attention_macs:,}"
    )

    print(
        "Global Total MACs:",
        f"{global_total:,}"
    )

    print(
        "Window Total MACs:",
        f"{window_total:,}"
    )

    print(
        "Total MAC Reduction:",
        f"{reduction:.2f}%"
    )

    print(
        "Global Attention Scores:",
        f"{global_scores:,}"
    )

    print(
        "Window Attention Scores:",
        f"{window_scores:,}"
    )

    print(
        "Attention Score Reduction:",
        f"{global_scores / window_scores:.2f}x"
    )

    print("Complexity Analysis: COMPLETED")


# ============================================================
# 18. GPU MEMORY ANALYSIS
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
# 19. MAIN EXECUTION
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
        "SWIN WINDOW-BASED SELF-ATTENTION"
    )

    print("PyTorch:", torch.__version__)

    print("Device:", device)

    if device.type == "cuda":

        print(
            "GPU:",
            torch.cuda.get_device_name(device)
        )

    model = WindowSelfAttention(
        dim=EMBED_DIM,
        window_size=WINDOW_SIZE,
        num_heads=NUM_HEADS
    ).to(device)

    validate_parameters(model)

    validate_forward(model, device)

    validate_reference(model, device)

    validate_padding_mask(model, device)

    validate_mask_independence(model, device)

    validate_window_isolation(model, device)

    validate_backward(model, device)

    validate_configurations(device)

    validate_integration(device)

    validate_evaluation(model, device)

    validate_invalid_inputs(model, device)

    analyze_complexity()

    print_gpu_memory(device)

    print_header(
        "WINDOW SELF-ATTENTION FINAL SUMMARY"
    )

    print("Architecture: Swin Transformer")

    print("Attention Type: W-MSA")

    print("Window Size: 4 x 4")

    print("Embedding Dimension: 96")

    print("Attention Heads: 3")

    print("Total Parameters: 37,248")

    print("Combined Pipeline Parameters: 38,688")

    print("Parameter Validation: PASSED")

    print("Forward Validation: PASSED")

    print("Probability Validation: PASSED")

    print("Reference Equivalence: PASSED")

    print("Padding Mask Validation: PASSED")

    print("Masked Token Independence: PASSED")

    print("Window Isolation Validation: PASSED")

    print("Backward Validation: PASSED")

    print("Configuration Validation: PASSED")

    print("Integration Validation: PASSED")

    print("Evaluation Validation: PASSED")

    print("Input Validation: PASSED")

    print(
        "\nTITAN - WINDOW-BASED SELF-ATTENTION "
        "IMPLEMENTATION COMPLETED"
    )


if __name__ == "__main__":

    main()
