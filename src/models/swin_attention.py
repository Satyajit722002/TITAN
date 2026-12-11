
# ============================================================
# PROJECT TITAN
# Phase 8.2 - Multi-Head Self-Attention and QKV
# ============================================================

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from swin_patch_embedding import PatchEmbedding


# ============================================================
# 1. CONFIGURATION
# ============================================================

SEED = 42

BATCH_SIZE = 2

NUM_TOKENS = 256

EMBED_DIM = 96

NUM_HEADS = 3

EXPECTED_PARAMETERS = 37_248


# ============================================================
# 2. MULTI-HEAD SELF-ATTENTION
# ============================================================

class MultiHeadSelfAttention(nn.Module):

    def __init__(
        self,
        dim=96,
        num_heads=3,
        qkv_bias=True,
        attention_dropout=0.0,
        projection_dropout=0.0
    ):

        super().__init__()

        if dim <= 0 or num_heads <= 0:

            raise ValueError(
                "Dimension and head count must be positive."
            )

        if dim % num_heads != 0:

            raise ValueError(
                "Embedding dimension must be divisible "
                "by the number of attention heads."
            )

        self.dim = dim

        self.num_heads = num_heads

        self.head_dim = dim // num_heads

        self.scale = self.head_dim ** -0.5

        # Combined Query, Key and Value projection.

        self.qkv = nn.Linear(
            dim,
            dim * 3,
            bias=qkv_bias
        )

        self.attention_dropout = nn.Dropout(
            attention_dropout
        )

        self.projection = nn.Linear(
            dim,
            dim
        )

        self.projection_dropout = nn.Dropout(
            projection_dropout
        )

        self.initialize_weights()

    def initialize_weights(self):

        for module in [
            self.qkv,
            self.projection
        ]:

            nn.init.trunc_normal_(
                module.weight,
                std=0.02
            )

            if module.bias is not None:

                nn.init.zeros_(module.bias)

    def project_qkv(self, x):

        if x.ndim != 3:

            raise ValueError(
                "Expected input shape B,N,C."
            )

        batch, tokens, channels = x.shape

        if channels != self.dim:

            raise ValueError(
                f"Expected embedding dimension "
                f"{self.dim}, received {channels}."
            )

        if batch == 0 or tokens == 0:

            raise ValueError(
                "Batch and token dimensions must be nonempty."
            )

        # B,N,C -> B,N,3C

        qkv = self.qkv(x)

        # B,N,3C -> B,N,3,H,D

        qkv = qkv.reshape(
            batch,
            tokens,
            3,
            self.num_heads,
            self.head_dim
        )

        # B,N,3,H,D -> 3,B,H,N,D

        qkv = qkv.permute(
            2, 0, 3, 1, 4
        )

        query, key, value = qkv.unbind(0)

        return query, key, value

    def compute_attention(
        self,
        query,
        key,
        value
    ):

        # Scaled dot-product similarity.

        scores = (
            query * self.scale
        ) @ key.transpose(-2, -1)

        # Normalize over the key-token dimension.

        probabilities = scores.softmax(
            dim=-1
        )

        attention = self.attention_dropout(
            probabilities
        )

        # Weighted combination of value vectors.

        context = attention @ value

        return context, probabilities

    def forward(
        self,
        x,
        return_attention=False
    ):

        query, key, value = (
            self.project_qkv(x)
        )

        context, probabilities = (
            self.compute_attention(
                query,
                key,
                value
            )
        )

        batch, _, tokens, _ = context.shape

        # B,H,N,D -> B,N,H,D -> B,N,C

        context = (
            context.transpose(1, 2)
            .reshape(batch, tokens, self.dim)
        )

        output = self.projection(context)

        output = self.projection_dropout(
            output
        )

        if return_attention:

            return output, probabilities

        return output


# ============================================================
# 3. GENERAL UTILITIES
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


def to_mib(value):

    return value / 1024**2


# ============================================================
# 4. PARAMETER VALIDATION
# ============================================================

def validate_parameters(model):

    print_header(
        "ATTENTION PARAMETER ANALYSIS"
    )

    qkv_parameters = count_parameters(
        model.qkv
    )

    projection_parameters = count_parameters(
        model.projection
    )

    total = count_parameters(model)

    expected_qkv = (
        3 * model.dim ** 2
        + (
            3 * model.dim
            if model.qkv.bias is not None
            else 0
        )
    )

    expected_projection = (
        model.dim ** 2 + model.dim
    )

    assert qkv_parameters == expected_qkv

    assert projection_parameters == (
        expected_projection
    )

    assert total == EXPECTED_PARAMETERS

    print("Embedding Dimension:", model.dim)

    print("Attention Heads:", model.num_heads)

    print("Head Dimension:", model.head_dim)

    print(
        "Scaling Factor:",
        f"{model.scale:.10f}"
    )

    print(
        "QKV Parameters:",
        f"{qkv_parameters:,}"
    )

    print(
        "Output Projection Parameters:",
        f"{projection_parameters:,}"
    )

    print(
        "Total Parameters:",
        f"{total:,}"
    )

    print(
        "FP32 Parameter Memory:",
        f"{total * 4 / 1024:.4f} KiB"
    )

    print("Parameter Validation: PASSED")


# ============================================================
# 5. QKV PROJECTION VALIDATION
# ============================================================

def validate_qkv(model, device):

    print_header(
        "QUERY KEY VALUE VALIDATION"
    )

    model.eval()

    tokens = torch.randn(
        BATCH_SIZE,
        NUM_TOKENS,
        EMBED_DIM,
        device=device
    )

    with torch.no_grad():

        query, key, value = (
            model.project_qkv(tokens)
        )

        expected_shape = (
            BATCH_SIZE,
            NUM_HEADS,
            NUM_TOKENS,
            EMBED_DIM // NUM_HEADS
        )

        assert tuple(query.shape) == (
            expected_shape
        )

        assert tuple(key.shape) == (
            expected_shape
        )

        assert tuple(value.shape) == (
            expected_shape
        )

        # Verify combined projection against
        # three independent linear projections.

        weights = model.qkv.weight.chunk(
            3,
            dim=0
        )

        biases = (
            model.qkv.bias.chunk(3)
            if model.qkv.bias is not None
            else (None, None, None)
        )

        maximum_difference = 0.0

        for name, actual, weight, bias in zip(
            ["Query", "Key", "Value"],
            [query, key, value],
            weights,
            biases
        ):

            reference = F.linear(
                tokens,
                weight,
                bias
            )

            reference = reference.reshape(
                BATCH_SIZE,
                NUM_TOKENS,
                NUM_HEADS,
                model.head_dim
            ).transpose(1, 2)

            torch.testing.assert_close(
                actual,
                reference,
                rtol=1e-4,
                atol=1e-6
            )

            validate_finite(actual, name)

            difference = (
                actual - reference
            ).abs().max().item()

            maximum_difference = max(
                maximum_difference,
                difference
            )

    print("Input Shape:", tuple(tokens.shape))

    print("Query Shape:", tuple(query.shape))

    print("Key Shape:", tuple(key.shape))

    print("Value Shape:", tuple(value.shape))

    print(
        "Maximum Projection Difference:",
        maximum_difference
    )

    print("QKV Validation: PASSED")


# ============================================================
# 6. ATTENTION PROBABILITY VALIDATION
# ============================================================

def validate_attention(model, device):

    print_header(
        "ATTENTION PROBABILITY VALIDATION"
    )

    model.eval()

    tokens = torch.randn(
        BATCH_SIZE,
        NUM_TOKENS,
        EMBED_DIM,
        device=device
    )

    with torch.inference_mode():

        output, attention = model(
            tokens,
            return_attention=True
        )

        expected_attention_shape = (
            BATCH_SIZE,
            NUM_HEADS,
            NUM_TOKENS,
            NUM_TOKENS
        )

        assert tuple(attention.shape) == (
            expected_attention_shape
        )

        assert tuple(output.shape) == (
            BATCH_SIZE,
            NUM_TOKENS,
            EMBED_DIM
        )

        validate_finite(
            attention,
            "attention probabilities"
        )

        validate_finite(
            output,
            "attention output"
        )

        assert attention.min().item() >= 0

        assert attention.max().item() <= 1

        row_sums = attention.sum(dim=-1)

        torch.testing.assert_close(
            row_sums,
            torch.ones_like(row_sums),
            rtol=1e-5,
            atol=1e-6
        )

        maximum_error = (
            row_sums - 1
        ).abs().max().item()

        attention_memory = to_mib(
            attention.numel()
            * attention.element_size()
        )

    print(
        "Attention Matrix Shape:",
        tuple(attention.shape)
    )

    print(
        "Minimum Probability:",
        attention.min().item()
    )

    print(
        "Maximum Probability:",
        attention.max().item()
    )

    print(
        "Maximum Probability Sum Error:",
        maximum_error
    )

    print(
        "Attention Matrix Memory:",
        f"{attention_memory:.4f} MiB"
    )

    print(
        "Output Shape:",
        tuple(output.shape)
    )

    print(
        "Output Device:",
        output.device
    )

    print(
        "Output Dtype:",
        output.dtype
    )

    print("Attention Validation: PASSED")


# ============================================================
# 7. PYTORCH REFERENCE VALIDATION
# ============================================================

def validate_reference(model, device):

    print_header(
        "PYTORCH REFERENCE EQUIVALENCE"
    )

    model.eval()

    reference = nn.MultiheadAttention(
        embed_dim=model.dim,
        num_heads=model.num_heads,
        dropout=0.0,
        bias=True,
        batch_first=True
    ).to(device)

    reference.eval()

    with torch.no_grad():

        reference.in_proj_weight.copy_(
            model.qkv.weight
        )

        reference.in_proj_bias.copy_(
            model.qkv.bias
        )

        reference.out_proj.weight.copy_(
            model.projection.weight
        )

        reference.out_proj.bias.copy_(
            model.projection.bias
        )

        tokens = torch.randn(
            BATCH_SIZE,
            NUM_TOKENS,
            EMBED_DIM,
            device=device
        )

        actual_output, actual_attention = (
            model(
                tokens,
                return_attention=True
            )
        )

        reference_output, reference_attention = (
            reference(
                tokens,
                tokens,
                tokens,
                need_weights=True,
                average_attn_weights=False
            )
        )

        torch.testing.assert_close(
            actual_output,
            reference_output,
            rtol=1e-4,
            atol=1e-6
        )

        torch.testing.assert_close(
            actual_attention,
            reference_attention,
            rtol=1e-4,
            atol=1e-6
        )

        output_difference = (
            actual_output - reference_output
        ).abs().max().item()

        attention_difference = (
            actual_attention - reference_attention
        ).abs().max().item()

    print(
        "Maximum Output Difference:",
        output_difference
    )

    print(
        "Maximum Attention Difference:",
        attention_difference
    )

    print(
        "PyTorch Reference Equivalence: PASSED"
    )


# ============================================================
# 8. BACKWARD PROPAGATION VALIDATION
# ============================================================

def validate_backward(model, device):

    print_header(
        "ATTENTION BACKWARD VALIDATION"
    )

    model.train()

    model.zero_grad(
        set_to_none=True
    )

    tokens = torch.randn(
        BATCH_SIZE,
        NUM_TOKENS,
        EMBED_DIM,
        device=device,
        requires_grad=True
    )

    output = model(tokens)

    targets = torch.randn_like(output)

    loss = F.mse_loss(
        output,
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

    assert tokens.grad is not None

    validate_finite(
        tokens.grad,
        "input gradients"
    )

    # Validate individual Q, K and V weight gradients.

    qkv_gradients = (
        model.qkv.weight.grad.chunk(3, dim=0)
    )

    for name, gradient in zip(
        ["Query", "Key", "Value"],
        qkv_gradients
    ):

        norm = gradient.norm().item()

        assert norm > 0

        print(
            f"{name} Weight Gradient Norm:",
            f"{norm:.8f}"
        )

    global_norm = (
        torch.stack(gradient_norms)
        .sum()
        .sqrt()
        .item()
    )

    input_norm = tokens.grad.norm().item()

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

    print("Gradient Coverage: 100%")

    print("Backward Validation: PASSED")

    model.zero_grad(
        set_to_none=True
    )


# ============================================================
# 9. DROPOUT AND EVALUATION VALIDATION
# ============================================================

def validate_dropout(device):

    print_header(
        "DROPOUT AND EVALUATION VALIDATION"
    )

    model = MultiHeadSelfAttention(
        dim=EMBED_DIM,
        num_heads=NUM_HEADS,
        attention_dropout=0.2,
        projection_dropout=0.2
    ).to(device)

    tokens = torch.randn(
        BATCH_SIZE,
        NUM_TOKENS,
        EMBED_DIM,
        device=device
    )

    model.train()

    with torch.no_grad():

        train_output_one = model(tokens)

        train_output_two = model(tokens)

    assert not torch.equal(
        train_output_one,
        train_output_two
    )

    model.eval()

    with torch.inference_mode():

        eval_output_one = model(tokens)

        eval_output_two = model(tokens)

    torch.testing.assert_close(
        eval_output_one,
        eval_output_two,
        rtol=1e-5,
        atol=1e-6
    )

    train_difference = (
        train_output_one - train_output_two
    ).abs().max().item()

    eval_difference = (
        eval_output_one - eval_output_two
    ).abs().max().item()

    print(
        "Training Output Difference:",
        train_difference
    )

    print(
        "Evaluation Output Difference:",
        eval_difference
    )

    print("Dropout Validation: PASSED")

    print("Evaluation Validation: PASSED")


# ============================================================
# 10. HIERARCHICAL CONFIGURATION VALIDATION
# ============================================================

def validate_configurations(device):

    print_header(
        "HIERARCHICAL ATTENTION CONFIGURATIONS"
    )

    configurations = [
        (96, 3, 256),
        (192, 6, 64),
        (384, 12, 16),
        (768, 24, 4)
    ]

    print(
        f"{'Dimension':<12}"
        f"{'Heads':<10}"
        f"{'Head Dim':<12}"
        f"{'Tokens':<10}"
        f"{'Parameters':<15}"
    )

    print("-" * 65)

    for dim, heads, tokens in configurations:

        model = MultiHeadSelfAttention(
            dim=dim,
            num_heads=heads
        ).to(device)

        model.eval()

        inputs = torch.randn(
            1,
            tokens,
            dim,
            device=device
        )

        with torch.inference_mode():

            outputs = model(inputs)

        assert outputs.shape == inputs.shape

        validate_finite(
            outputs,
            "configuration output"
        )

        total = count_parameters(model)

        assert total == (
            4 * dim ** 2 + 4 * dim
        )

        print(
            f"{dim:<12}"
            f"{heads:<10}"
            f"{model.head_dim:<12}"
            f"{tokens:<10}"
            f"{total:<15,}"
        )

        del model, inputs, outputs

    print(
        "\nConfiguration Validation: PASSED"
    )


# ============================================================
# 11. PATCH EMBEDDING INTEGRATION
# ============================================================

def validate_patch_integration(device):

    print_header(
        "PATCH EMBEDDING ATTENTION INTEGRATION"
    )

    patch_embedding = PatchEmbedding(
        image_size=32,
        patch_size=2,
        in_channels=3,
        embed_dim=96
    ).to(device)

    attention = MultiHeadSelfAttention(
        dim=96,
        num_heads=3
    ).to(device)

    patch_embedding.train()

    attention.train()

    images = torch.randn(
        BATCH_SIZE,
        3,
        32,
        32,
        device=device,
        requires_grad=True
    )

    tokens, resolution = patch_embedding(
        images
    )

    outputs = attention(tokens)

    targets = torch.randn_like(outputs)

    loss = F.mse_loss(
        outputs,
        targets
    )

    validate_finite(loss, "integration loss")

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

    assert gradient_elements == (
        total_parameters
    )

    assert images.grad is not None

    validate_finite(
        images.grad,
        "image gradients"
    )

    assert images.grad.norm().item() > 0

    print("Input Shape:", tuple(images.shape))

    print("Patch Resolution:", resolution)

    print("Patch Tokens:", tuple(tokens.shape))

    print("Attention Output:", tuple(outputs.shape))

    print(
        "Combined Parameters:",
        f"{total_parameters:,}"
    )

    print(
        "Combined Gradient Elements:",
        f"{gradient_elements:,}"
    )

    print(
        "Integration Loss:",
        f"{loss.item():.8f}"
    )

    print(
        "Image Gradient Norm:",
        f"{images.grad.norm().item():.8f}"
    )

    print("Gradient Coverage: 100%")

    print("Integration Validation: PASSED")


# ============================================================
# 12. INVALID INPUT VALIDATION
# ============================================================

def validate_invalid_inputs(model, device):

    print_header(
        "INVALID INPUT VALIDATION"
    )

    invalid_shapes = [
        (2, 96),
        (2, 256, 48),
        (2, 3, 32, 32),
        (2, 0, 96)
    ]

    for shape in invalid_shapes:

        inputs = torch.randn(
            *shape,
            device=device
        )

        try:

            model(inputs)

        except ValueError:

            print(f"{shape}: REJECTED")

        else:

            raise RuntimeError(
                "Invalid input was accepted."
            )

    try:

        MultiHeadSelfAttention(
            dim=96,
            num_heads=5
        )

    except ValueError:

        print(
            "96 dimensions / 5 heads: REJECTED"
        )

    else:

        raise RuntimeError(
            "Invalid head configuration accepted."
        )

    print("Input Validation: PASSED")


# ============================================================
# 13. GPU MEMORY ANALYSIS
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
        f"{to_mib(total_memory):.4f} MiB"
    )

    print(
        "Free VRAM:",
        f"{to_mib(free_memory):.4f} MiB"
    )

    print(
        "Allocated VRAM:",
        f"{to_mib(torch.cuda.memory_allocated(device)):.4f} MiB"
    )

    print(
        "Reserved VRAM:",
        f"{to_mib(torch.cuda.memory_reserved(device)):.4f} MiB"
    )

    print(
        "Peak Allocated VRAM:",
        f"{to_mib(torch.cuda.max_memory_allocated(device)):.4f} MiB"
    )

    print(
        "Peak Reserved VRAM:",
        f"{to_mib(torch.cuda.max_memory_reserved(device)):.4f} MiB"
    )


# ============================================================
# 14. MAIN EXECUTION
# ============================================================

def main():

    torch.manual_seed(SEED)

    device = torch.device(
        "cuda:0"
        if torch.cuda.is_available()
        else "cpu"
    )

    if device.type == "cuda":

        # Explicitly initialize CUDA.
        torch.cuda.init()

        torch.cuda.set_device(0)

        device = torch.device("cuda:0")

        torch.cuda.manual_seed_all(SEED)

        torch.backends.cuda.matmul.allow_tf32 = False

        torch.backends.cudnn.allow_tf32 = False

        # Initialize the CUDA memory allocator.
        warmup_tensor = torch.zeros(
            1,
            device=device
        )

        torch.cuda.synchronize(device)

        del warmup_tensor

        torch.cuda.empty_cache()

        # Reset memory statistics after initialization.
        torch.cuda.reset_peak_memory_stats(0)

    print_header(
        "SWIN MULTI-HEAD SELF-ATTENTION"
    )

    print("PyTorch:", torch.__version__)

    print("Device:", device)

    if device.type == "cuda":

        print(
            "GPU:",
            torch.cuda.get_device_name(device)
        )

    model = MultiHeadSelfAttention(
        dim=EMBED_DIM,
        num_heads=NUM_HEADS,
        qkv_bias=True,
        attention_dropout=0.0,
        projection_dropout=0.0
    ).to(device)

    validate_parameters(model)

    validate_qkv(model, device)

    validate_attention(model, device)

    validate_reference(model, device)

    validate_backward(model, device)

    validate_dropout(device)

    validate_configurations(device)

    validate_patch_integration(device)

    validate_invalid_inputs(model, device)

    print_gpu_memory(device)

    print_header(
        "MULTI-HEAD SELF-ATTENTION FINAL SUMMARY"
    )

    print("Architecture: Swin Transformer")

    print("Embedding Dimension: 96")

    print("Attention Heads: 3")

    print("Head Dimension: 32")

    print("Total Parameters: 37,248")

    print("Combined Pipeline Parameters: 38,688")

    print("Parameter Validation: PASSED")

    print("QKV Validation: PASSED")

    print("Attention Validation: PASSED")

    print("PyTorch Reference Equivalence: PASSED")

    print("Backward Validation: PASSED")

    print("Dropout Validation: PASSED")

    print("Evaluation Validation: PASSED")

    print("Configuration Validation: PASSED")

    print("Integration Validation: PASSED")

    print("Input Validation: PASSED")

    print(
        "\nTITAN - MULTI-HEAD SELF-ATTENTION "
        "IMPLEMENTATION COMPLETED"
    )


if __name__ == "__main__":

    main()
