
# ============================================================
# PROJECT TITAN
# Phase 8.1 - Swin Transformer Patch Embedding
# ============================================================

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# 1. CONFIGURATION
# ============================================================

SEED = 42

IMAGE_SIZE = 32

PATCH_SIZE = 2

IN_CHANNELS = 3

EMBED_DIM = 96

BATCH_SIZE = 2

EXPECTED_PARAMETERS = 1440


# ============================================================
# 2. PATCH EMBEDDING MODULE
# ============================================================

class PatchEmbedding(nn.Module):

    def __init__(
        self,
        image_size=32,
        patch_size=2,
        in_channels=3,
        embed_dim=96,
        normalize=True
    ):

        super().__init__()

        if min(
            image_size,
            patch_size,
            in_channels,
            embed_dim
        ) <= 0:

            raise ValueError(
                "Configuration values must be positive."
            )

        if image_size % patch_size != 0:

            raise ValueError(
                "Image size must be divisible "
                "by patch size."
            )

        self.image_size = image_size

        self.patch_size = patch_size

        self.in_channels = in_channels

        self.embed_dim = embed_dim

        self.grid_size = (
            image_size // patch_size,
            image_size // patch_size
        )

        self.num_patches = (
            self.grid_size[0]
            * self.grid_size[1]
        )

        self.projection = nn.Conv2d(
            in_channels=in_channels,
            out_channels=embed_dim,
            kernel_size=patch_size,
            stride=patch_size,
            padding=0,
            bias=True
        )

        self.norm = (
            nn.LayerNorm(
                embed_dim,
                eps=1e-6
            )
            if normalize
            else nn.Identity()
        )

        self.initialize_weights()

    def initialize_weights(self):

        nn.init.trunc_normal_(
            self.projection.weight,
            std=0.02
        )

        nn.init.zeros_(
            self.projection.bias
        )

        if isinstance(
            self.norm,
            nn.LayerNorm
        ):

            nn.init.ones_(
                self.norm.weight
            )

            nn.init.zeros_(
                self.norm.bias
            )

    def forward(self, x):

        if x.ndim != 4:

            raise ValueError(
                "Expected input shape B,C,H,W."
            )

        batch, channels, height, width = (
            x.shape
        )

        if channels != self.in_channels:

            raise ValueError(
                "Invalid input channel count."
            )

        if (
            height != self.image_size
            or width != self.image_size
        ):

            raise ValueError(
                f"Expected image resolution "
                f"{self.image_size} x "
                f"{self.image_size}."
            )

        # B,C,H,W -> B,D,H/P,W/P

        x = self.projection(x)

        grid_height, grid_width = (
            x.shape[-2:]
        )

        # B,D,H/P,W/P -> B,N,D

        x = x.flatten(2).transpose(1, 2)

        x = self.norm(x)

        return x, (
            grid_height,
            grid_width
        )


# ============================================================
# 3. GENERAL UTILITIES
# ============================================================

def print_header(title):

    print("\n" + "=" * 80)

    print(f"TITAN - {title}")

    print("=" * 80)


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


def validate_finite(tensor, name):

    if not torch.isfinite(tensor).all().item():

        raise RuntimeError(
            f"Non-finite values detected: {name}"
        )


# ============================================================
# 4. PARAMETER VALIDATION
# ============================================================

def validate_parameters(model):

    print_header(
        "PATCH EMBEDDING PARAMETER ANALYSIS"
    )

    projection_parameters, _ = (
        count_parameters(model.projection)
    )

    normalization_parameters, _ = (
        count_parameters(model.norm)
    )

    total, trainable = (
        count_parameters(model)
    )

    expected_projection = (
        model.embed_dim
        * model.in_channels
        * model.patch_size ** 2
        + model.embed_dim
    )

    expected_normalization = (
        2 * model.embed_dim
        if isinstance(
            model.norm,
            nn.LayerNorm
        )
        else 0
    )

    expected_total = (
        expected_projection
        + expected_normalization
    )

    assert projection_parameters == (
        expected_projection
    )

    assert normalization_parameters == (
        expected_normalization
    )

    assert total == expected_total

    assert total == EXPECTED_PARAMETERS

    assert trainable == total

    print(
        "Projection Parameters:",
        f"{projection_parameters:,}"
    )

    print(
        "Normalization Parameters:",
        f"{normalization_parameters:,}"
    )

    print(
        "Total Parameters:",
        f"{total:,}"
    )

    print(
        "Trainable Parameters:",
        f"{trainable:,}"
    )

    print(
        "FP32 Parameter Memory:",
        f"{total * 4 / 1024:.4f} KiB"
    )

    print("Parameter Validation: PASSED")


# ============================================================
# 5. PATCH EXTRACTION VALIDATION
# ============================================================

def validate_patch_extraction(
    model,
    device
):

    print_header(
        "PATCH EXTRACTION VALIDATION"
    )

    images = torch.randn(
        BATCH_SIZE,
        IN_CHANNELS,
        IMAGE_SIZE,
        IMAGE_SIZE,
        device=device
    )

    with torch.no_grad():

        # Extract patches explicitly.

        patches = F.unfold(
            images,
            kernel_size=model.patch_size,
            stride=model.patch_size
        )

        patches = patches.transpose(1, 2)

        # Convert convolution weights
        # into equivalent linear weights.

        weights = (
            model.projection.weight
            .flatten(1)
        )

        reference = F.linear(
            patches,
            weights,
            model.projection.bias
        )

        projected = model.projection(
            images
        )

        projected = (
            projected.flatten(2)
            .transpose(1, 2)
        )

        torch.testing.assert_close(
            projected,
            reference,
            rtol=1e-4,
            atol=1e-6
        )

        difference = (
            projected - reference
        ).abs().max().item()

    print(
        "Input Shape:",
        tuple(images.shape)
    )

    print(
        "Explicit Patch Shape:",
        tuple(patches.shape)
    )

    print(
        "Flattened Values Per Patch:",
        patches.shape[-1]
    )

    print(
        "Projected Token Shape:",
        tuple(projected.shape)
    )

    print(
        "Maximum Projection Difference:",
        difference
    )

    print(
        "Convolution/Linear Equivalence: PASSED"
    )


# ============================================================
# 6. FORWARD PROPAGATION VALIDATION
# ============================================================

def validate_forward(model, device):

    print_header(
        "PATCH EMBEDDING FORWARD VALIDATION"
    )

    model.eval()

    images = torch.randn(
        BATCH_SIZE,
        IN_CHANNELS,
        IMAGE_SIZE,
        IMAGE_SIZE,
        device=device
    )

    with torch.inference_mode():

        tokens, resolution = model(
            images
        )

    expected_shape = (
        BATCH_SIZE,
        model.num_patches,
        EMBED_DIM
    )

    assert tuple(tokens.shape) == (
        expected_shape
    )

    assert resolution == (16, 16)

    validate_finite(tokens, "tokens")

    token_memory = (
        tokens.numel()
        * tokens.element_size()
        / 1024
    )

    print(
        "Input Shape:",
        tuple(images.shape)
    )

    print("Patch Size:", PATCH_SIZE)

    print(
        "Spatial Grid:",
        resolution
    )

    print(
        "Number of Tokens:",
        model.num_patches
    )

    print(
        "Embedding Dimension:",
        EMBED_DIM
    )

    print(
        "Output Shape:",
        tuple(tokens.shape)
    )

    print("Output Device:", tokens.device)

    print("Output Dtype:", tokens.dtype)

    print(
        "Output Memory:",
        f"{token_memory:.4f} KiB"
    )

    print("Forward Validation: PASSED")


# ============================================================
# 7. LAYER NORMALIZATION VALIDATION
# ============================================================

def validate_normalization(
    model,
    device
):

    print_header(
        "TOKEN NORMALIZATION VALIDATION"
    )

    images = torch.randn(
        BATCH_SIZE,
        IN_CHANNELS,
        IMAGE_SIZE,
        IMAGE_SIZE,
        device=device
    )

    with torch.no_grad():

        tokens, _ = model(images)

        token_means = tokens.mean(
            dim=-1
        )

        token_variances = tokens.var(
            dim=-1,
            unbiased=False
        )

        maximum_mean = (
            token_means.abs()
            .max()
            .item()
        )

        average_variance = (
            token_variances.mean()
            .item()
        )

    assert maximum_mean < 1e-5

    assert abs(
        average_variance - 1.0
    ) < 0.01

    print(
        "Maximum Absolute Token Mean:",
        f"{maximum_mean:.10f}"
    )

    print(
        "Average Token Variance:",
        f"{average_variance:.8f}"
    )

    print(
        "Normalization Validation: PASSED"
    )


# ============================================================
# 8. BACKWARD PROPAGATION VALIDATION
# ============================================================

def validate_backward(model, device):

    print_header(
        "PATCH EMBEDDING BACKWARD VALIDATION"
    )

    model.train()

    model.zero_grad(
        set_to_none=True
    )

    images = torch.randn(
        BATCH_SIZE,
        IN_CHANNELS,
        IMAGE_SIZE,
        IMAGE_SIZE,
        device=device,
        requires_grad=True
    )

    tokens, _ = model(images)

    targets = torch.randn_like(
        tokens
    )

    loss = F.mse_loss(
        tokens,
        targets
    )

    validate_finite(loss, "loss")

    loss.backward()

    gradient_elements = 0

    gradient_norms = []

    for name, parameter in (
        model.named_parameters()
    ):

        if parameter.grad is None:

            raise RuntimeError(
                f"Missing gradient: {name}"
            )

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
            f"{name:<25}",
            tuple(parameter.grad.shape)
        )

    assert gradient_elements == (
        EXPECTED_PARAMETERS
    )

    assert images.grad is not None

    validate_finite(
        images.grad,
        "input gradients"
    )

    global_norm = (
        torch.stack(gradient_norms)
        .sum()
        .sqrt()
        .item()
    )

    input_norm = (
        images.grad.norm().item()
    )

    assert global_norm > 0

    assert input_norm > 0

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
        f"{input_norm:.8f}"
    )

    print(
        "Gradient Coverage: 100%"
    )

    print(
        "Backward Validation: PASSED"
    )

    model.zero_grad(
        set_to_none=True
    )


# ============================================================
# 9. MULTIPLE RESOLUTION VALIDATION
# ============================================================

def validate_configurations(device):

    print_header(
        "MULTIPLE PATCH CONFIGURATIONS"
    )

    configurations = [
        (32, 2, 96),
        (32, 4, 96),
        (64, 4, 96),
        (128, 4, 96),
        (224, 4, 96)
    ]

    print(
        f"{'Image':<10}"
        f"{'Patch':<10}"
        f"{'Grid':<12}"
        f"{'Tokens':<10}"
        f"{'Parameters':<12}"
    )

    print("-" * 60)

    for image_size, patch_size, embed_dim in (
        configurations
    ):

        model = PatchEmbedding(
            image_size=image_size,
            patch_size=patch_size,
            embed_dim=embed_dim
        ).to(device)

        images = torch.randn(
            1,
            3,
            image_size,
            image_size,
            device=device
        )

        with torch.inference_mode():

            tokens, resolution = model(
                images
            )

        expected_tokens = (
            image_size // patch_size
        ) ** 2

        assert tuple(tokens.shape) == (
            1,
            expected_tokens,
            embed_dim
        )

        validate_finite(
            tokens,
            "configuration output"
        )

        total, _ = count_parameters(
            model
        )

        grid = (
            f"{resolution[0]}"
            f"x{resolution[1]}"
        )

        print(
            f"{image_size:<10}"
            f"{patch_size:<10}"
            f"{grid:<12}"
            f"{expected_tokens:<10}"
            f"{total:<12,}"
        )

        del model
        del images
        del tokens

    print(
        "\nConfiguration Validation: PASSED"
    )


# ============================================================
# 10. INPUT VALIDATION
# ============================================================

def validate_invalid_inputs(
    model,
    device
):

    print_header(
        "INVALID INPUT VALIDATION"
    )

    invalid_shapes = [
        (2, 32, 32),
        (2, 1, 32, 32),
        (2, 3, 31, 32),
        (2, 3, 64, 64)
    ]

    for shape in invalid_shapes:

        images = torch.randn(
            *shape,
            device=device
        )

        try:

            model(images)

        except ValueError as error:

            print(
                f"{shape}: REJECTED"
            )

            print(
                f"  Reason: {error}"
            )

        else:

            raise RuntimeError(
                "Invalid input was accepted."
            )

    print(
        "\nInput Validation: PASSED"
    )


# ============================================================
# 11. GPU MEMORY ANALYSIS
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

    allocated = (
        torch.cuda.memory_allocated(device)
    )

    reserved = (
        torch.cuda.memory_reserved(device)
    )

    peak_allocated = (
        torch.cuda.max_memory_allocated(
            device
        )
    )

    peak_reserved = (
        torch.cuda.max_memory_reserved(
            device
        )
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
        f"{allocated / 1024**2:.4f} MiB"
    )

    print(
        "Reserved VRAM:",
        f"{reserved / 1024**2:.4f} MiB"
    )

    print(
        "Peak Allocated VRAM:",
        f"{peak_allocated / 1024**2:.4f} MiB"
    )

    print(
        "Peak Reserved VRAM:",
        f"{peak_reserved / 1024**2:.4f} MiB"
    )


# ============================================================
# 12. MAIN EXECUTION
# ============================================================

def main():

    torch.manual_seed(SEED)

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(SEED)

    device = torch.device(
        "cuda:0"
        if torch.cuda.is_available()
        else "cpu"
    )

    print_header(
        "SWIN TRANSFORMER PATCH EMBEDDING"
    )

    print("PyTorch:", torch.__version__)

    print("Device:", device)

    if device.type == "cuda":

        print(
            "GPU:",
            torch.cuda.get_device_name(device)
        )

        torch.cuda.reset_peak_memory_stats(
            device
        )

    model = PatchEmbedding(
        image_size=IMAGE_SIZE,
        patch_size=PATCH_SIZE,
        in_channels=IN_CHANNELS,
        embed_dim=EMBED_DIM,
        normalize=True
    ).to(device)

    validate_parameters(model)

    validate_patch_extraction(
        model,
        device
    )

    validate_forward(
        model,
        device
    )

    validate_normalization(
        model,
        device
    )

    validate_backward(
        model,
        device
    )

    validate_configurations(device)

    validate_invalid_inputs(
        model,
        device
    )

    print_gpu_memory(device)

    print_header(
        "PATCH EMBEDDING FINAL SUMMARY"
    )

    print("Architecture: Swin Transformer")

    print("Image Resolution: 32 x 32")

    print("Patch Size: 2 x 2")

    print("Patch Grid: 16 x 16")

    print("Total Tokens: 256")

    print("Embedding Dimension: 96")

    print("Total Parameters: 1,440")

    print("Parameter Validation: PASSED")

    print("Patch Extraction: PASSED")

    print("Forward Validation: PASSED")

    print("Normalization Validation: PASSED")

    print("Backward Validation: PASSED")

    print("Configuration Validation: PASSED")

    print("Input Validation: PASSED")

    print(
        "\nTITAN - SWIN TRANSFORMER "
        "PATCH EMBEDDING COMPLETED"
    )


if __name__ == "__main__":

    main()
