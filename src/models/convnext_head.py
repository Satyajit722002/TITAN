
# ============================================================
# PROJECT TITAN
# Phase 7.4 - Classification Head and Weight Initialization
# ============================================================

import math

import torch
import torch.nn as nn

from convnext_blocks import (
    ConvNeXtBlock,
    count_parameters
)

from convnext_layers import LayerNorm2d

from convnext_backbone import ConvNeXtBackbone


# ============================================================
# 1. GLOBAL AVERAGE POOLING
# ============================================================

class GlobalAveragePooling(nn.Module):

    def __init__(self):

        super().__init__()

    def forward(self, x):

        if x.ndim != 4:
            raise ValueError(
                "Expected NCHW feature tensor."
            )

        # Average across spatial dimensions
        # NCHW -> NC

        return x.mean(dim=(-2, -1))


# ============================================================
# 2. CONVNEXT CLASSIFICATION HEAD
# ============================================================

class ConvNeXtHead(nn.Module):

    def __init__(
        self,
        in_features=768,
        num_classes=100
    ):

        super().__init__()

        if in_features <= 0:
            raise ValueError("Invalid feature dimension.")

        if num_classes <= 0:
            raise ValueError("Invalid number of classes.")

        self.in_features = in_features
        self.num_classes = num_classes

        self.pool = GlobalAveragePooling()

        self.norm = nn.LayerNorm(
            in_features,
            eps=1e-6
        )

        self.classifier = nn.Linear(
            in_features,
            num_classes
        )

    def forward_features(self, x):

        if x.ndim != 4:
            raise ValueError("Expected NCHW features.")

        if x.shape[1] != self.in_features:
            raise ValueError("Feature channel mismatch.")

        x = self.pool(x)

        x = self.norm(x)

        return x

    def forward(self, x):

        x = self.forward_features(x)

        logits = self.classifier(x)

        return logits


# ============================================================
# 3. WEIGHT INITIALIZATION
# ============================================================

@torch.no_grad()
def initialize_convnext_weights(
    module,
    std=0.02
):

    if isinstance(
        module,
        (nn.Conv2d, nn.Linear)
    ):

        nn.init.trunc_normal_(
            module.weight,
            mean=0.0,
            std=std
        )

        if module.bias is not None:

            nn.init.zeros_(module.bias)

    elif isinstance(
        module,
        (nn.LayerNorm, LayerNorm2d)
    ):

        if module.weight is not None:

            nn.init.ones_(module.weight)

        if module.bias is not None:

            nn.init.zeros_(module.bias)


@torch.no_grad()
def initialize_model(
    model,
    std=0.02
):

    if std <= 0:
        raise ValueError(
            "Initialization std must be positive."
        )

    model.apply(
        lambda module: initialize_convnext_weights(
            module,
            std=std
        )
    )

    # LayerScale parameters remain unchanged.


@torch.no_grad()
def scale_classifier(
    head,
    head_init_scale=1.0
):

    if not math.isfinite(head_init_scale):
        raise ValueError("Invalid classifier scale.")

    if head_init_scale < 0:
        raise ValueError("Invalid classifier scale.")

    head.classifier.weight.mul_(
        head_init_scale
    )

    if head.classifier.bias is not None:

        head.classifier.bias.mul_(
            head_init_scale
        )


# ============================================================
# 4. GLOBAL AVERAGE POOLING VALIDATION
# ============================================================

def validate_global_average_pooling(device):

    print("\n" + "=" * 65)
    print("TITAN - GLOBAL AVERAGE POOLING VALIDATION")
    print("=" * 65)

    pooling = GlobalAveragePooling().to(device)

    x = torch.arange(
        1,
        17,
        dtype=torch.float32,
        device=device
    ).reshape(1, 1, 4, 4)

    output = pooling(x)

    expected = torch.tensor(
        [[8.5]],
        device=device
    )

    torch.testing.assert_close(
        output,
        expected
    )

    print("Input Shape:", tuple(x.shape))
    print("Output Shape:", tuple(output.shape))
    print("Expected Average:", expected.item())
    print("Calculated Average:", output.item())

    # Multi-channel numerical comparison

    x = torch.randn(
        2, 768, 4, 4,
        device=device
    )

    custom_output = pooling(x)

    reference_output = nn.functional.adaptive_avg_pool2d(
        x,
        output_size=1
    ).flatten(1)

    torch.testing.assert_close(
        custom_output,
        reference_output,
        rtol=1e-5,
        atol=1e-6
    )

    print(
        "Multi-channel Output Shape:",
        tuple(custom_output.shape)
    )

    print("Reference Comparison: PASSED")
    print("Global Average Pooling: PASSED")


# ============================================================
# 5. INITIALIZATION VALIDATION
# ============================================================

def validate_initialization(
    model,
    name,
    expected_std=0.02
):

    print("\n" + "=" * 65)
    print(f"TITAN - {name.upper()} INITIALIZATION")
    print("=" * 65)

    initialized_weights = 0
    initialized_biases = 0
    normalization_layers = 0
    layer_scale_parameters = 0

    weight_sum = 0.0
    weight_squared_sum = 0.0
    weight_elements = 0

    for module_name, module in model.named_modules():

        if isinstance(
            module,
            (nn.Conv2d, nn.Linear)
        ):

            weight = module.weight.detach()

            if not torch.isfinite(weight).all().item():

                raise RuntimeError(
                    f"Invalid weights: {module_name}"
                )

            weight_sum += weight.sum().item()

            weight_squared_sum += (
                weight.square().sum().item()
            )

            weight_elements += weight.numel()

            initialized_weights += 1

            if module.bias is not None:

                if torch.count_nonzero(
                    module.bias
                ).item() != 0:

                    raise RuntimeError(
                        f"Nonzero bias: {module_name}"
                    )

                initialized_biases += 1

        elif isinstance(
            module,
            (nn.LayerNorm, LayerNorm2d)
        ):

            if module.weight is not None:

                torch.testing.assert_close(
                    module.weight.detach(),
                    torch.ones_like(module.weight),
                    rtol=0,
                    atol=0
                )

            if module.bias is not None:

                torch.testing.assert_close(
                    module.bias.detach(),
                    torch.zeros_like(module.bias),
                    rtol=0,
                    atol=0
                )

            normalization_layers += 1

        elif isinstance(module, ConvNeXtBlock):

            if module.gamma is not None:

                torch.testing.assert_close(
                    module.gamma.detach(),
                    torch.full_like(
                        module.gamma,
                        1e-6
                    ),
                    rtol=0,
                    atol=0
                )

                layer_scale_parameters += (
                    module.gamma.numel()
                )

    if weight_elements == 0:

        raise RuntimeError(
            "No initialized weights found."
        )

    global_mean = weight_sum / weight_elements

    global_variance = (
        weight_squared_sum / weight_elements
        - global_mean**2
    )

    global_std = math.sqrt(
        max(global_variance, 0.0)
    )

    if abs(global_mean) > 0.001:

        raise RuntimeError(
            "Unexpected initialization mean."
        )

    if abs(global_std - expected_std) > 0.001:

        raise RuntimeError(
            "Unexpected initialization std."
        )

    print("Initialized Weight Tensors:", initialized_weights)
    print("Initialized Bias Tensors:", initialized_biases)
    print("Normalization Layers:", normalization_layers)

    print(
        "LayerScale Parameters:",
        f"{layer_scale_parameters:,}"
    )

    print(
        "Initialized Weight Elements:",
        f"{weight_elements:,}"
    )

    print(
        "Global Weight Mean:",
        f"{global_mean:.8f}"
    )

    print(
        "Global Weight Std:",
        f"{global_std:.8f}"
    )

    print("Expected Weight Std:", expected_std)

    print("Weight Distribution: PASSED")
    print("Bias Initialization: PASSED")
    print("Normalization Initialization: PASSED")

    if layer_scale_parameters > 0:

        print("LayerScale Preservation: PASSED")

    print("Weight Initialization Validation: PASSED")


# ============================================================
# 6. CLASSIFICATION HEAD VALIDATION
# ============================================================

def validate_classification_head(head, device):

    print("\n" + "=" * 65)
    print("TITAN - CLASSIFICATION HEAD VALIDATION")
    print("=" * 65)

    head.eval()

    x = torch.randn(
        2, 768, 4, 4,
        device=device
    )

    with torch.inference_mode():

        pooled = head.pool(x)

        normalized = head.norm(pooled)

        logits = head(x)

    print("Input Features:", tuple(x.shape))
    print("Pooled Features:", tuple(pooled.shape))
    print("Normalized Features:", tuple(normalized.shape))
    print("Classification Logits:", tuple(logits.shape))
    print("Output Device:", logits.device)
    print("Output Dtype:", logits.dtype)

    if tuple(pooled.shape) != (2, 768):

        raise RuntimeError(
            "Invalid pooled feature shape."
        )

    if tuple(logits.shape) != (2, 100):

        raise RuntimeError(
            "Invalid classification output."
        )

    if not torch.isfinite(logits).all().item():

        raise RuntimeError(
            "Invalid classification logits."
        )

    total, trainable = count_parameters(head)

    expected_parameters = (
        2 * 768
        + 768 * 100
        + 100
    )

    print("Total Parameters:", f"{total:,}")
    print("Trainable Parameters:", f"{trainable:,}")

    print(
        "Expected Parameters:",
        f"{expected_parameters:,}"
    )

    if total != expected_parameters:

        raise RuntimeError(
            "Classification parameter mismatch."
        )

    if trainable != total:

        raise RuntimeError(
            "Unexpected frozen parameters."
        )

    print("Output Shape Validation: PASSED")
    print("Parameter Validation: PASSED")
    print("Classification Head Validation: PASSED")


# ============================================================
# 7. VARIABLE SPATIAL RESOLUTION VALIDATION
# ============================================================

def validate_spatial_resolution(head, device):

    print("\n" + "=" * 65)
    print("TITAN - VARIABLE SPATIAL RESOLUTION")
    print("=" * 65)

    head.eval()

    resolutions = [
        (1, 1),
        (2, 2),
        (4, 4),
        (7, 7),
        (8, 8),
        (4, 6)
    ]

    with torch.inference_mode():

        for height, width in resolutions:

            x = torch.randn(
                2, 768, height, width,
                device=device
            )

            logits = head(x)

            if tuple(logits.shape) != (2, 100):

                raise RuntimeError(
                    "Invalid variable-resolution output."
                )

            if not torch.isfinite(logits).all().item():

                raise RuntimeError(
                    "Non-finite classification output."
                )

            print(
                f"Input: {str(tuple(x.shape)):<20}"
                f"Output: {tuple(logits.shape)}"
            )

    print("Variable Resolution Validation: PASSED")


# ============================================================
# 8. CLASSIFICATION LOSS AND GRADIENT VALIDATION
# ============================================================

def validate_classification_gradients(
    head,
    device
):

    print("\n" + "=" * 65)
    print("TITAN - CLASSIFICATION LOSS AND GRADIENTS")
    print("=" * 65)

    head.train()

    head.zero_grad(set_to_none=True)

    x = torch.randn(
        2, 768, 4, 4,
        device=device,
        requires_grad=True
    )

    labels = torch.tensor(
        [19, 47],
        dtype=torch.long,
        device=device
    )

    logits = head(x)

    criterion = nn.CrossEntropyLoss()

    loss = criterion(
        logits,
        labels
    )

    if not torch.isfinite(loss).item():

        raise RuntimeError(
            "Invalid classification loss."
        )

    loss.backward()

    if x.grad is None:

        raise RuntimeError(
            "Missing input feature gradients."
        )

    if not torch.isfinite(x.grad).all().item():

        raise RuntimeError(
            "Invalid input feature gradients."
        )

    gradient_elements = 0
    gradient_squared_norm = 0.0

    for name, parameter in head.named_parameters():

        if parameter.grad is None:

            raise RuntimeError(
                f"Missing gradient: {name}"
            )

        if not torch.isfinite(
            parameter.grad
        ).all().item():

            raise RuntimeError(
                f"Invalid gradient: {name}"
            )

        gradient_elements += parameter.grad.numel()

        gradient_squared_norm += (
            parameter.grad.detach()
            .square()
            .sum()
            .item()
        )

    _, trainable = count_parameters(head)

    if gradient_elements != trainable:

        raise RuntimeError(
            "Classification gradient coverage mismatch."
        )

    with torch.no_grad():

        probabilities = torch.softmax(
            logits,
            dim=1
        )

        probability_sums = probabilities.sum(
            dim=1
        )

        torch.testing.assert_close(
            probability_sums,
            torch.ones_like(probability_sums)
        )

        predictions = logits.argmax(
            dim=1
        )

    print("Target Labels:", labels.tolist())
    print("Predicted Labels:", predictions.tolist())
    print("Cross Entropy Loss:", loss.item())

    print(
        "Uniform Prediction Loss:",
        math.log(head.num_classes)
    )

    print(
        "Probability Sums:",
        probability_sums.tolist()
    )

    print(
        "Gradient Elements:",
        f"{gradient_elements:,}"
    )

    print(
        "Global Gradient L2 Norm:",
        f"{math.sqrt(gradient_squared_norm):.8f}"
    )

    print(
        "Input Gradient Norm:",
        f"{x.grad.norm().item():.8f}"
    )

    print("Cross Entropy Validation: PASSED")
    print("Softmax Probability Validation: PASSED")
    print("Backward Propagation: PASSED")
    print("Gradient Coverage: PASSED")

    head.zero_grad(set_to_none=True)


# ============================================================
# 9. BACKBONE INITIALIZATION VALIDATION
# ============================================================

def validate_backbone_initialization(device):

    print("\n" + "=" * 65)
    print("TITAN - BACKBONE WEIGHT INITIALIZATION")
    print("=" * 65)

    backbone = ConvNeXtBackbone(
        drop_path_rate=0.1,
        layer_scale_init_value=1e-6,
        stem_type="cifar"
    )

    # Initialize on CPU before GPU transfer

    initialize_model(
        backbone,
        std=0.02
    )

    backbone = backbone.to(device)

    validate_initialization(
        backbone,
        name="ConvNeXt Backbone",
        expected_std=0.02
    )

    backbone.eval()

    x = torch.randn(
        2, 3, 32, 32,
        device=device
    )

    with torch.inference_mode():

        output = backbone(x)

    if tuple(output.shape) != (2, 768, 4, 4):

        raise RuntimeError(
            "Invalid initialized backbone output."
        )

    if not torch.isfinite(output).all().item():

        raise RuntimeError(
            "Invalid initialized backbone features."
        )

    print("\nInitialized Backbone Output:")

    print("Feature Shape:", tuple(output.shape))

    print(
        "Feature Mean:",
        f"{output.mean().item():.8f}"
    )

    print(
        "Feature Std:",
        f"{output.std().item():.8f}"
    )

    print("Initialized Backbone Forward Pass: PASSED")

    total, _ = count_parameters(backbone)

    return total


# ============================================================
# 10. CLASSIFIER INITIALIZATION SCALE VALIDATION
# ============================================================

def validate_classifier_scale(device):

    print("\n" + "=" * 65)
    print("TITAN - CLASSIFIER SCALE VALIDATION")
    print("=" * 65)

    head = ConvNeXtHead().to(device)

    initialize_model(head)

    original_weights = (
        head.classifier.weight.detach().clone()
    )

    scale = 0.5

    scale_classifier(
        head,
        head_init_scale=scale
    )

    torch.testing.assert_close(
        head.classifier.weight.detach(),
        original_weights * scale
    )

    print("Test Classifier Scale:", scale)
    print("Classifier Scale Validation: PASSED")


# ============================================================
# 11. FINAL PARAMETER SUMMARY
# ============================================================

def print_final_summary(
    backbone_parameters,
    head
):

    print("\n" + "=" * 65)
    print("TITAN - COMPLETE MODEL PARAMETER PROJECTION")
    print("=" * 65)

    norm_parameters, _ = count_parameters(
        head.norm
    )

    classifier_parameters, _ = count_parameters(
        head.classifier
    )

    head_parameters, _ = count_parameters(head)

    total_parameters = (
        backbone_parameters
        + head_parameters
    )

    if total_parameters != 27_895_012:

        raise RuntimeError(
            "Projected model parameter mismatch."
        )

    print(
        "Backbone Parameters:",
        f"{backbone_parameters:,}"
    )

    print(
        "Global Average Pooling Parameters:",
        0
    )

    print(
        "Final LayerNorm Parameters:",
        f"{norm_parameters:,}"
    )

    print(
        "Linear Classifier Parameters:",
        f"{classifier_parameters:,}"
    )

    print(
        "Total Head Parameters:",
        f"{head_parameters:,}"
    )

    print(
        "Projected Complete Model Parameters:",
        f"{total_parameters:,}"
    )

    print(
        "Projected FP32 Parameter Memory:",
        f"{total_parameters * 4 / 1024**2:.4f} MiB"
    )

    print("Complete Model Assembly: Pending")


# ============================================================
# 12. MAIN EXECUTION
# ============================================================

def main():

    torch.manual_seed(42)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("=" * 65)
    print("TITAN - CLASSIFICATION AND INITIALIZATION ENGINE")
    print("=" * 65)

    print("PyTorch Version:", torch.__version__)
    print("CUDA Available:", torch.cuda.is_available())
    print("Selected Device:", device)

    if device.type == "cuda":

        print(
            "GPU:",
            torch.cuda.get_device_name(device)
        )

        torch.cuda.reset_peak_memory_stats(device)

    validate_global_average_pooling(device)

    head = ConvNeXtHead(
        in_features=768,
        num_classes=100
    )

    initialize_model(
        head,
        std=0.02
    )

    scale_classifier(
        head,
        head_init_scale=1.0
    )

    head = head.to(device)

    validate_initialization(
        head,
        name="Classification Head"
    )

    validate_classification_head(
        head,
        device
    )

    validate_spatial_resolution(
        head,
        device
    )

    validate_classification_gradients(
        head,
        device
    )

    validate_classifier_scale(device)

    backbone_parameters = (
        validate_backbone_initialization(device)
    )

    print_final_summary(
        backbone_parameters,
        head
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
    print("TITAN - CLASSIFICATION AND INITIALIZATION COMPLETED")
    print("=" * 65)


if __name__ == "__main__":

    main()
