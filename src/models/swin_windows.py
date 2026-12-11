
# ============================================================
# PROJECT TITAN
# Phase 8.3 - Window Partition and Reverse
# ============================================================

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from swin_patch_embedding import PatchEmbedding
from swin_attention import MultiHeadSelfAttention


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


# ============================================================
# 2. WINDOW METADATA
# ============================================================

@dataclass(frozen=True)
class WindowMetadata:

    batch_size: int

    original_height: int
    original_width: int

    padded_height: int
    padded_width: int

    channels: int
    window_size: int

    pad_bottom: int
    pad_right: int

    @property
    def windows_per_image(self):

        return (
            self.padded_height // self.window_size
        ) * (
            self.padded_width // self.window_size
        )

    @property
    def total_windows(self):

        return (
            self.batch_size
            * self.windows_per_image
        )

    @property
    def tokens_per_window(self):

        return self.window_size ** 2


# ============================================================
# 3. TOKEN AND SPATIAL CONVERSION
# ============================================================

def tokens_to_spatial(tokens, resolution):

    if tokens.ndim != 3:

        raise ValueError(
            "Expected token shape B,N,C."
        )

    height, width = resolution

    if height <= 0 or width <= 0:

        raise ValueError(
            "Spatial dimensions must be positive."
        )

    batch, num_tokens, channels = tokens.shape

    if min(batch, num_tokens, channels) <= 0:

        raise ValueError(
            "Token dimensions must be nonempty."
        )

    if num_tokens != height * width:

        raise ValueError(
            "Token count does not match "
            "spatial resolution."
        )

    return tokens.reshape(
        batch,
        height,
        width,
        channels
    )


def spatial_to_tokens(spatial):

    if spatial.ndim != 4:

        raise ValueError(
            "Expected spatial shape B,H,W,C."
        )

    batch, height, width, channels = (
        spatial.shape
    )

    return spatial.reshape(
        batch,
        height * width,
        channels
    )


# ============================================================
# 4. WINDOW PARTITION
# ============================================================

def window_partition(
    x,
    window_size,
    pad_if_needed=True
):

    if x.ndim != 4:

        raise ValueError(
            "Expected input shape B,H,W,C."
        )

    if (
        not isinstance(window_size, int)
        or isinstance(window_size, bool)
        or window_size <= 0
    ):

        raise ValueError(
            "Window size must be a positive integer."
        )

    batch, height, width, channels = x.shape

    if min(batch, height, width, channels) <= 0:

        raise ValueError(
            "Input dimensions must be nonempty."
        )

    # Calculate required padding.

    pad_bottom = (
        window_size - height % window_size
    ) % window_size

    pad_right = (
        window_size - width % window_size
    ) % window_size

    if (
        not pad_if_needed
        and (pad_bottom or pad_right)
    ):

        raise ValueError(
            "Spatial dimensions must be divisible "
            "by the window size."
        )

    # Pad the bottom and right spatial boundaries.
    # Input layout is B,H,W,C.

    if pad_bottom or pad_right:

        x = F.pad(
            x,
            (
                0, 0,
                0, pad_right,
                0, pad_bottom
            ),
            mode="constant",
            value=0
        )

    padded_height = height + pad_bottom
    padded_width = width + pad_right

    windows_height = (
        padded_height // window_size
    )

    windows_width = (
        padded_width // window_size
    )

    # B,H,W,C
    # -> B,H/M,M,W/M,M,C

    x = x.reshape(
        batch,
        windows_height,
        window_size,
        windows_width,
        window_size,
        channels
    )

    # Group spatial window coordinates together.

    x = x.permute(
        0, 1, 3, 2, 4, 5
    )

    # B,H/M,W/M,M,M,C
    # -> B*num_windows,M,M,C

    windows = x.contiguous().reshape(
        -1,
        window_size,
        window_size,
        channels
    )

    metadata = WindowMetadata(
        batch_size=batch,
        original_height=height,
        original_width=width,
        padded_height=padded_height,
        padded_width=padded_width,
        channels=channels,
        window_size=window_size,
        pad_bottom=pad_bottom,
        pad_right=pad_right
    )

    return windows, metadata


# ============================================================
# 5. WINDOW REVERSE
# ============================================================

def window_reverse(windows, metadata):

    if windows.ndim != 4:

        raise ValueError(
            "Expected windows shape BnW,M,M,C."
        )

    window_size = metadata.window_size

    expected_shape = (
        metadata.total_windows,
        window_size,
        window_size,
        metadata.channels
    )

    if tuple(windows.shape) != expected_shape:

        raise ValueError(
            f"Expected windows shape "
            f"{expected_shape}, "
            f"received {tuple(windows.shape)}."
        )

    windows_height = (
        metadata.padded_height // window_size
    )

    windows_width = (
        metadata.padded_width // window_size
    )

    # Reconstruct window grid.

    x = windows.reshape(
        metadata.batch_size,
        windows_height,
        windows_width,
        window_size,
        window_size,
        metadata.channels
    )

    # Restore original spatial ordering.

    x = x.permute(
        0, 1, 3, 2, 4, 5
    )

    x = x.contiguous().reshape(
        metadata.batch_size,
        metadata.padded_height,
        metadata.padded_width,
        metadata.channels
    )

    # Remove any padding introduced earlier.

    x = x[
        :,
        :metadata.original_height,
        :metadata.original_width,
        :
    ]

    return x.contiguous()


# ============================================================
# 6. WINDOW TOKEN CONVERSION
# ============================================================

def windows_to_tokens(windows):

    if windows.ndim != 4:

        raise ValueError(
            "Expected windows shape BnW,M,M,C."
        )

    total_windows, height, width, channels = (
        windows.shape
    )

    if height != width:

        raise ValueError(
            "Expected square windows."
        )

    return windows.reshape(
        total_windows,
        height * width,
        channels
    )


def tokens_to_windows(tokens, window_size):

    if tokens.ndim != 3:

        raise ValueError(
            "Expected window tokens BnW,N,C."
        )

    if (
        not isinstance(window_size, int)
        or isinstance(window_size, bool)
        or window_size <= 0
    ):

        raise ValueError(
            "Window size must be a positive integer."
        )

    total_windows, num_tokens, channels = (
        tokens.shape
    )

    if num_tokens != window_size ** 2:

        raise ValueError(
            "Invalid number of tokens per window."
        )

    return tokens.reshape(
        total_windows,
        window_size,
        window_size,
        channels
    )


# ============================================================
# 7. GENERAL UTILITIES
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


def tensor_memory_mib(tensor):

    return (
        tensor.numel()
        * tensor.element_size()
        / 1024**2
    )


# ============================================================
# 8. BASIC PARTITION VALIDATION
# ============================================================

def validate_partition(device):

    print_header(
        "WINDOW PARTITION VALIDATION"
    )

    spatial = torch.randn(
        BATCH_SIZE,
        GRID_SIZE,
        GRID_SIZE,
        EMBED_DIM,
        device=device
    )

    windows, metadata = window_partition(
        spatial,
        WINDOW_SIZE
    )

    expected_shape = (
        32, 4, 4, 96
    )

    assert tuple(windows.shape) == expected_shape

    assert metadata.windows_per_image == 16

    assert metadata.total_windows == 32

    assert metadata.tokens_per_window == 16

    assert windows.numel() == spatial.numel()

    validate_finite(windows, "windows")

    print(
        "Input Spatial Shape:",
        tuple(spatial.shape)
    )

    print(
        "Window Size:",
        metadata.window_size
    )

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
        "Partitioned Shape:",
        tuple(windows.shape)
    )

    print(
        "Input Tensor Memory:",
        f"{tensor_memory_mib(spatial):.6f} MiB"
    )

    print(
        "Window Tensor Memory:",
        f"{tensor_memory_mib(windows):.6f} MiB"
    )

    print("Partition Validation: PASSED")


# ============================================================
# 9. SPATIAL ORDERING VALIDATION
# ============================================================

def validate_spatial_ordering(device):

    print_header(
        "SPATIAL ORDERING VALIDATION"
    )

    # Use known sequential values to verify
    # that windows contain correct spatial regions.

    spatial = torch.arange(
        64,
        device=device
    ).reshape(
        1, 8, 8, 1
    )

    windows, metadata = window_partition(
        spatial,
        window_size=4
    )

    expected_windows = torch.stack([
        spatial[0, 0:4, 0:4, :],
        spatial[0, 0:4, 4:8, :],
        spatial[0, 4:8, 0:4, :],
        spatial[0, 4:8, 4:8, :]
    ])

    assert torch.equal(
        windows,
        expected_windows
    )

    print("Original Spatial Grid:")

    print(
        spatial[0, :, :, 0].cpu()
    )

    for index in range(
        metadata.total_windows
    ):

        print(f"\nWindow {index + 1}:")

        print(
            windows[index, :, :, 0].cpu()
        )

    print(
        "\nSpatial Ordering Validation: PASSED"
    )


# ============================================================
# 10. WINDOW REVERSE VALIDATION
# ============================================================

def validate_reverse(device):

    print_header(
        "WINDOW REVERSE VALIDATION"
    )

    spatial = torch.randn(
        BATCH_SIZE,
        GRID_SIZE,
        GRID_SIZE,
        EMBED_DIM,
        device=device
    )

    windows, metadata = window_partition(
        spatial,
        WINDOW_SIZE
    )

    reconstructed = window_reverse(
        windows,
        metadata
    )

    assert reconstructed.shape == spatial.shape

    assert torch.equal(
        reconstructed,
        spatial
    )

    difference = (
        reconstructed - spatial
    ).abs().max().item()

    print(
        "Original Shape:",
        tuple(spatial.shape)
    )

    print(
        "Reconstructed Shape:",
        tuple(reconstructed.shape)
    )

    print(
        "Maximum Reconstruction Difference:",
        difference
    )

    print(
        "Exact Reconstruction:",
        torch.equal(
            spatial,
            reconstructed
        )
    )

    print("Reverse Validation: PASSED")


# ============================================================
# 11. TOKEN CONVERSION VALIDATION
# ============================================================

def validate_token_conversion(device):

    print_header(
        "WINDOW TOKEN CONVERSION VALIDATION"
    )

    original_tokens = torch.randn(
        BATCH_SIZE,
        GRID_SIZE ** 2,
        EMBED_DIM,
        device=device
    )

    spatial = tokens_to_spatial(
        original_tokens,
        (GRID_SIZE, GRID_SIZE)
    )

    windows, metadata = window_partition(
        spatial,
        WINDOW_SIZE
    )

    window_tokens = windows_to_tokens(
        windows
    )

    assert tuple(window_tokens.shape) == (
        32, 16, 96
    )

    restored_windows = tokens_to_windows(
        window_tokens,
        WINDOW_SIZE
    )

    assert torch.equal(
        windows,
        restored_windows
    )

    restored_spatial = window_reverse(
        restored_windows,
        metadata
    )

    restored_tokens = spatial_to_tokens(
        restored_spatial
    )

    assert torch.equal(
        original_tokens,
        restored_tokens
    )

    print(
        "Original Tokens:",
        tuple(original_tokens.shape)
    )

    print(
        "Spatial Representation:",
        tuple(spatial.shape)
    )

    print(
        "Window Tokens:",
        tuple(window_tokens.shape)
    )

    print(
        "Restored Tokens:",
        tuple(restored_tokens.shape)
    )

    print(
        "Maximum Difference:",
        (
            original_tokens - restored_tokens
        ).abs().max().item()
    )

    print(
        "Token Conversion Validation: PASSED"
    )


# ============================================================
# 12. AUTOMATIC PADDING VALIDATION
# ============================================================

def validate_padding(device):

    print_header(
        "AUTOMATIC WINDOW PADDING VALIDATION"
    )

    configurations = [
        (15, 17, 4),
        (7, 9, 4),
        (5, 5, 4),
        (2, 3, 4)
    ]

    for height, width, window_size in configurations:

        spatial = torch.randn(
            BATCH_SIZE,
            height,
            width,
            EMBED_DIM,
            device=device
        )

        windows, metadata = window_partition(
            spatial,
            window_size,
            pad_if_needed=True
        )

        reconstructed = window_reverse(
            windows,
            metadata
        )

        assert torch.equal(
            reconstructed,
            spatial
        )

        assert (
            metadata.padded_height % window_size
            == 0
        )

        assert (
            metadata.padded_width % window_size
            == 0
        )

        print(
            f"\nOriginal Resolution: "
            f"{height}x{width}"
        )

        print(
            f"Padded Resolution: "
            f"{metadata.padded_height}x"
            f"{metadata.padded_width}"
        )

        print(
            "Bottom Padding:",
            metadata.pad_bottom
        )

        print(
            "Right Padding:",
            metadata.pad_right
        )

        print(
            "Total Windows:",
            metadata.total_windows
        )

        print("Exact Reconstruction: True")

    print(
        "\nPadding Validation: PASSED"
    )


# ============================================================
# 13. GRADIENT PROPAGATION VALIDATION
# ============================================================

def validate_gradients(device):

    print_header(
        "WINDOW GRADIENT VALIDATION"
    )

    # Test a complete partition/reverse round trip,
    # including automatic padding.

    spatial = torch.randn(
        BATCH_SIZE,
        15,
        17,
        EMBED_DIM,
        device=device,
        requires_grad=True
    )

    windows, metadata = window_partition(
        spatial,
        WINDOW_SIZE
    )

    window_tokens = windows_to_tokens(
        windows
    )

    restored_windows = tokens_to_windows(
        window_tokens,
        WINDOW_SIZE
    )

    reconstructed = window_reverse(
        restored_windows,
        metadata
    )

    loss = reconstructed.square().sum()

    loss.backward()

    assert spatial.grad is not None

    expected_gradient = (
        2 * spatial.detach()
    )

    torch.testing.assert_close(
        spatial.grad,
        expected_gradient,
        rtol=0,
        atol=0
    )

    validate_finite(
        spatial.grad,
        "spatial gradients"
    )

    maximum_difference = (
        spatial.grad - expected_gradient
    ).abs().max().item()

    print(
        "Input Gradient Shape:",
        tuple(spatial.grad.shape)
    )

    print(
        "Gradient Elements:",
        f"{spatial.grad.numel():,}"
    )

    print(
        "Maximum Gradient Difference:",
        maximum_difference
    )

    print(
        "Gradient Norm:",
        spatial.grad.norm().item()
    )

    print("Gradient Validation: PASSED")


# ============================================================
# 14. HIERARCHICAL CONFIGURATIONS
# ============================================================

def validate_configurations(device):

    print_header(
        "HIERARCHICAL WINDOW CONFIGURATIONS"
    )

    configurations = [
        (16, 96, 4),
        (8, 192, 4),
        (4, 384, 4),
        (2, 768, 2)
    ]

    print(
        f"{'Grid':<10}"
        f"{'Channels':<12}"
        f"{'Window':<10}"
        f"{'Windows/Image':<18}"
        f"{'Tokens/Window':<15}"
    )

    print("-" * 65)

    for resolution, channels, window_size in configurations:

        spatial = torch.randn(
            BATCH_SIZE,
            resolution,
            resolution,
            channels,
            device=device
        )

        windows, metadata = window_partition(
            spatial,
            window_size
        )

        reconstructed = window_reverse(
            windows,
            metadata
        )

        assert torch.equal(
            spatial,
            reconstructed
        )

        grid = (
            f"{resolution}x{resolution}"
        )

        print(
            f"{grid:<10}"
            f"{channels:<12}"
            f"{window_size:<10}"
            f"{metadata.windows_per_image:<18}"
            f"{metadata.tokens_per_window:<15}"
        )

    print(
        "\nConfiguration Validation: PASSED"
    )


# ============================================================
# 15. ATTENTION INTEGRATION VALIDATION
# ============================================================

def validate_attention_integration(device):

    print_header(
        "PATCH WINDOW ATTENTION INTEGRATION"
    )

    patch_embedding = PatchEmbedding(
        image_size=IMAGE_SIZE,
        patch_size=2,
        in_channels=3,
        embed_dim=EMBED_DIM
    ).to(device)

    attention = MultiHeadSelfAttention(
        dim=EMBED_DIM,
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

    # Patch embedding.

    tokens, resolution = patch_embedding(
        images
    )

    # Restore spatial token grid.

    spatial = tokens_to_spatial(
        tokens,
        resolution
    )

    # Partition spatial grid.

    windows, metadata = window_partition(
        spatial,
        WINDOW_SIZE
    )

    # Convert each window into a token sequence.

    window_tokens = windows_to_tokens(
        windows
    )

    # Apply existing attention independently
    # to each window.

    attended_tokens, probabilities = attention(
        window_tokens,
        return_attention=True
    )

    assert tuple(probabilities.shape) == (
        32, 3, 16, 16
    )

    # Reconstruct the spatial grid.

    attended_windows = tokens_to_windows(
        attended_tokens,
        WINDOW_SIZE
    )

    attended_spatial = window_reverse(
        attended_windows,
        metadata
    )

    output = spatial_to_tokens(
        attended_spatial
    )

    assert output.shape == tokens.shape

    validate_finite(
        output,
        "attention output"
    )

    targets = torch.randn_like(output)

    loss = F.mse_loss(
        output,
        targets
    )

    validate_finite(loss, "loss")

    loss.backward()

    total_parameters = 0
    gradient_elements = 0

    for module in [
        patch_embedding,
        attention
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

    assert gradient_elements == total_parameters

    assert images.grad is not None

    validate_finite(
        images.grad,
        "image gradients"
    )

    assert images.grad.norm().item() > 0

    print(
        "Input Image Shape:",
        tuple(images.shape)
    )

    print(
        "Patch Token Shape:",
        tuple(tokens.shape)
    )

    print(
        "Spatial Shape:",
        tuple(spatial.shape)
    )

    print(
        "Window Shape:",
        tuple(windows.shape)
    )

    print(
        "Window Token Shape:",
        tuple(window_tokens.shape)
    )

    print(
        "Attention Matrix Shape:",
        tuple(probabilities.shape)
    )

    print(
        "Attention Matrix Memory:",
        f"{tensor_memory_mib(probabilities):.6f} MiB"
    )

    print(
        "Reconstructed Output:",
        tuple(output.shape)
    )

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
        loss.item()
    )

    print("Gradient Coverage: 100%")

    print("Integration Validation: PASSED")


# ============================================================
# 16. WINDOW ISOLATION VALIDATION
# ============================================================

def validate_window_isolation(device):

    print_header(
        "WINDOW ATTENTION ISOLATION VALIDATION"
    )

    attention = MultiHeadSelfAttention(
        dim=EMBED_DIM,
        num_heads=NUM_HEADS
    ).to(device)

    attention.eval()

    spatial = torch.randn(
        1,
        GRID_SIZE,
        GRID_SIZE,
        EMBED_DIM,
        device=device
    )

    windows, metadata = window_partition(
        spatial,
        WINDOW_SIZE
    )

    tokens = windows_to_tokens(
        windows
    )

    modified_tokens = tokens.clone()

    # Change only the first window.

    modified_tokens[0] += 5.0

    with torch.inference_mode():

        original_output = attention(tokens)

        modified_output = attention(
            modified_tokens
        )

    changed_window_difference = (
        original_output[0]
        - modified_output[0]
    ).abs().max().item()

    unchanged_window_difference = (
        original_output[1:]
        - modified_output[1:]
    ).abs().max().item()

    assert changed_window_difference > 0

    torch.testing.assert_close(
        original_output[1:],
        modified_output[1:],
        rtol=0,
        atol=0
    )

    print(
        "Modified Window Difference:",
        changed_window_difference
    )

    print(
        "Other Windows Maximum Difference:",
        unchanged_window_difference
    )

    print(
        "Window Isolation Validation: PASSED"
    )


# ============================================================
# 17. THEORETICAL ATTENTION ANALYSIS
# ============================================================

def analyze_attention_complexity():

    print_header(
        "GLOBAL VS WINDOW ATTENTION ANALYSIS"
    )

    total_tokens = GRID_SIZE ** 2

    global_scores = (
        BATCH_SIZE
        * NUM_HEADS
        * total_tokens ** 2
    )

    print(
        "Global Attention Scores:",
        f"{global_scores:,}"
    )

    print(
        "Global Attention Memory:",
        f"{global_scores * 4 / 1024**2:.6f} MiB"
    )

    print()

    print(
        f"{'Window':<10}"
        f"{'Windows':<12}"
        f"{'Scores':<15}"
        f"{'Memory MiB':<15}"
        f"{'Reduction':<12}"
    )

    print("-" * 65)

    for window_size in [2, 4, 8, 16]:

        windows_per_image = (
            GRID_SIZE // window_size
        ) ** 2

        tokens_per_window = (
            window_size ** 2
        )

        scores = (
            BATCH_SIZE
            * NUM_HEADS
            * windows_per_image
            * tokens_per_window ** 2
        )

        memory = (
            scores * 4 / 1024**2
        )

        reduction = (
            global_scores / scores
        )

        print(
            f"{window_size:<10}"
            f"{windows_per_image:<12}"
            f"{scores:<15,}"
            f"{memory:<15.6f}"
            f"{reduction:<12.2f}x"
        )

    print(
        "\nComplexity Analysis: COMPLETED"
    )


# ============================================================
# 18. INVALID INPUT VALIDATION
# ============================================================

def validate_invalid_inputs(device):

    print_header(
        "INVALID WINDOW INPUT VALIDATION"
    )

    spatial = torch.randn(
        2, 16, 16, 96,
        device=device
    )

    windows, metadata = window_partition(
        spatial,
        WINDOW_SIZE
    )

    cases = [
        (
            "Invalid tensor rank",
            lambda: window_partition(
                spatial[0], 4
            )
        ),
        (
            "Zero window size",
            lambda: window_partition(
                spatial, 0
            )
        ),
        (
            "Negative window size",
            lambda: window_partition(
                spatial, -4
            )
        ),
        (
            "Non-divisible resolution",
            lambda: window_partition(
                spatial, 3,
                pad_if_needed=False
            )
        ),
        (
            "Invalid window count",
            lambda: window_reverse(
                windows[:-1],
                metadata
            )
        ),
        (
            "Invalid spatial token count",
            lambda: tokens_to_spatial(
                torch.randn(
                    2, 255, 96,
                    device=device
                ),
                (16, 16)
            )
        ),
        (
            "Invalid window token count",
            lambda: tokens_to_windows(
                torch.randn(
                    32, 15, 96,
                    device=device
                ),
                4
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
# 19. GPU MEMORY ANALYSIS
# ============================================================

def print_gpu_memory(device):

    if device.type != "cuda":

        return

    torch.cuda.synchronize(device)

    print_header(
        "GPU MEMORY ANALYSIS"
    )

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
# 20. MAIN EXECUTION
# ============================================================

def main():

    torch.manual_seed(SEED)

    device = torch.device(
        "cuda:0"
        if torch.cuda.is_available()
        else "cpu"
    )

    if device.type == "cuda":

        # Initialize CUDA before resetting
        # allocator statistics.

        torch.cuda.init()

        torch.cuda.set_device(0)

        torch.cuda.manual_seed_all(SEED)

        warmup_tensor = torch.zeros(
            1,
            device=device
        )

        torch.cuda.synchronize(device)

        del warmup_tensor

        torch.cuda.empty_cache()

        torch.cuda.reset_peak_memory_stats(0)

    print_header(
        "SWIN WINDOW PARTITION AND REVERSE"
    )

    print("PyTorch:", torch.__version__)

    print("Device:", device)

    if device.type == "cuda":

        print(
            "GPU:",
            torch.cuda.get_device_name(device)
        )

    validate_partition(device)

    validate_spatial_ordering(device)

    validate_reverse(device)

    validate_token_conversion(device)

    validate_padding(device)

    validate_gradients(device)

    validate_configurations(device)

    validate_attention_integration(device)

    validate_window_isolation(device)

    analyze_attention_complexity()

    validate_invalid_inputs(device)

    print_gpu_memory(device)

    print_header(
        "WINDOW PARTITION FINAL SUMMARY"
    )

    print("Architecture: Swin Transformer")

    print("Spatial Grid: 16 x 16")

    print("Window Size: 4 x 4")

    print("Windows Per Image: 16")

    print("Tokens Per Window: 16")

    print("Total Windows: 32")

    print("Additional Trainable Parameters: 0")

    print("Partition Validation: PASSED")

    print("Spatial Ordering Validation: PASSED")

    print("Reverse Validation: PASSED")

    print("Token Conversion Validation: PASSED")

    print("Padding Validation: PASSED")

    print("Gradient Validation: PASSED")

    print("Configuration Validation: PASSED")

    print("Integration Validation: PASSED")

    print("Window Isolation Validation: PASSED")

    print("Input Validation: PASSED")

    print(
        "\nTITAN - WINDOW PARTITION AND "
        "REVERSE IMPLEMENTATION COMPLETED"
    )


if __name__ == "__main__":

    main()
