
# ============================================================
# PROJECT TITAN
# Phase 8.9 - Complete Swin Transformer Tiny
# ============================================================

from pathlib import Path
import argparse
import json

import torch
import torch.nn as nn
import torch.nn.functional as F

from swin_hierarchy import (
    SwinBackbone,
    TINY_DEPTHS,
    TINY_DIMS,
    TINY_HEADS,
    expected_backbone_parameters
)

# ============================================================
# 1. CONFIGURATION
# ============================================================

SEED = 42
IMAGE_SIZE = 32
PATCH_SIZE = 2
NUM_CLASSES = 100
BATCH_SIZE = 2

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints" / "swin"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "models"


# ============================================================
# 2. COMPLETE SWIN TRANSFORMER
# ============================================================

class SwinTransformer(nn.Module):

    def __init__(
        self,
        image_size=32,
        patch_size=2,
        in_channels=3,
        num_classes=100,
        depths=TINY_DEPTHS,
        dims=TINY_DIMS,
        num_heads=TINY_HEADS,
        window_size=4,
        mlp_ratio=4.0,
        qkv_bias=True,
        dropout=0.0,
        attention_dropout=0.0,
        drop_path_rate=0.1,
        head_init_scale=1.0
    ):
        super().__init__()

        if num_classes <= 0:
            raise ValueError("Number of classes must be positive.")

        self.num_classes = num_classes
        self.num_features = dims[-1]

        self.config = {
            "image_size": image_size,
            "patch_size": patch_size,
            "in_channels": in_channels,
            "num_classes": num_classes,
            "depths": tuple(depths),
            "dims": tuple(dims),
            "num_heads": tuple(num_heads),
            "window_size": window_size,
            "mlp_ratio": mlp_ratio,
            "qkv_bias": qkv_bias,
            "dropout": dropout,
            "attention_dropout": attention_dropout,
            "drop_path_rate": drop_path_rate,
            "head_init_scale": head_init_scale
        }

        self.backbone = SwinBackbone(
            image_size=image_size,
            patch_size=patch_size,
            in_channels=in_channels,
            depths=depths,
            dims=dims,
            num_heads=num_heads,
            window_size=window_size,
            mlp_ratio=mlp_ratio,
            qkv_bias=qkv_bias,
            dropout=dropout,
            attention_dropout=attention_dropout,
            drop_path_rate=drop_path_rate
        )

        self.norm = nn.LayerNorm(
            self.num_features,
            eps=1e-5
        )

        self.head = nn.Linear(
            self.num_features,
            num_classes
        )

        self.apply(self.initialize_weights)

        with torch.no_grad():
            self.head.weight.mul_(head_init_scale)
            self.head.bias.mul_(head_init_scale)

    @staticmethod
    def initialize_weights(module):

        if isinstance(module, nn.Linear):
            nn.init.trunc_normal_(module.weight, std=0.02)

            if module.bias is not None:
                nn.init.zeros_(module.bias)

        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward_features(self, images):

        tokens, resolution = self.backbone(images)

        tokens = self.norm(tokens)

        return tokens, resolution

    def forward_embedding(self, images):

        tokens, _ = self.forward_features(images)

        # Global average pooling across spatial tokens.
        embedding = tokens.mean(dim=1)

        return embedding

    def forward(self, images):

        embedding = self.forward_embedding(images)

        # Return raw logits for CrossEntropyLoss.
        return self.head(embedding)

    def get_config(self):

        return dict(self.config)


# ============================================================
# 3. SWIN TINY FACTORY
# ============================================================

def swin_tiny(
    num_classes=100,
    image_size=32,
    patch_size=2,
    window_size=4,
    drop_path_rate=0.1,
    **kwargs
):
    return SwinTransformer(
        num_classes=num_classes,
        image_size=image_size,
        patch_size=patch_size,
        depths=TINY_DEPTHS,
        dims=TINY_DIMS,
        num_heads=TINY_HEADS,
        window_size=window_size,
        drop_path_rate=drop_path_rate,
        **kwargs
    )


# ============================================================
# 4. GENERAL UTILITIES
# ============================================================

def print_header(title):

    print("\n" + "=" * 80)
    print(f"TITAN - {title}")
    print("=" * 80)


def count_parameters(model):

    total = sum(p.numel() for p in model.parameters())

    trainable = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    return total, trainable


def validate_finite(tensor, name):

    if not torch.isfinite(tensor).all().item():
        raise RuntimeError(f"Non-finite values detected: {name}")


def expected_model_parameters():

    backbone = expected_backbone_parameters()

    normalization = 2 * TINY_DIMS[-1]

    classifier = (
        TINY_DIMS[-1] * NUM_CLASSES + NUM_CLASSES
    )

    return backbone + normalization + classifier


# ============================================================
# 5. PARAMETER VALIDATION
# ============================================================

def validate_parameters(model):

    print_header("SWIN TINY PARAMETER ANALYSIS")

    backbone, _ = count_parameters(model.backbone)
    normalization, _ = count_parameters(model.norm)
    classifier, _ = count_parameters(model.head)
    total, trainable = count_parameters(model)

    assert backbone == expected_backbone_parameters()
    assert normalization == 1_536
    assert classifier == 76_900
    assert total == expected_model_parameters()
    assert total == trainable

    print(f"Backbone Parameters: {backbone:,}")
    print(f"Normalization Parameters: {normalization:,}")
    print(f"Classifier Parameters: {classifier:,}")
    print(f"Total Parameters: {total:,}")
    print(f"Trainable Parameters: {trainable:,}")

    parameter_memory = total * 4 / 1024**2

    print(f"FP32 Parameter Memory: {parameter_memory:.4f} MiB")
    print(f"AdamW Tensor Storage Estimate: {parameter_memory * 4:.4f} MiB")

    print("Parameter Validation: PASSED")

    return total


# ============================================================
# 6. FEATURE EXTRACTION VALIDATION
# ============================================================

def validate_features(model, device, batch_size):

    print_header("FEATURE EXTRACTION")

    model.eval()

    images = torch.randn(
        batch_size, 3, 32, 32,
        device=device
    )

    with torch.inference_mode():

        tokens, resolution = model.forward_features(images)

        embedding = model.forward_embedding(images)

        logits = model(images)

        reference_embedding = tokens.mean(dim=1)

        reference_logits = model.head(reference_embedding)

    assert tokens.shape == (batch_size, 4, 768)
    assert resolution == (2, 2)
    assert embedding.shape == (batch_size, 768)
    assert logits.shape == (batch_size, 100)

    validate_finite(tokens, "feature tokens")
    validate_finite(embedding, "embedding")
    validate_finite(logits, "logits")

    torch.testing.assert_close(
        embedding,
        reference_embedding,
        rtol=1e-5,
        atol=1e-6
    )

    torch.testing.assert_close(
        logits,
        reference_logits,
        rtol=1e-5,
        atol=1e-6
    )

    print("Input Shape:", tuple(images.shape))
    print("Final Tokens:", tuple(tokens.shape))
    print("Final Resolution:", resolution)
    print("Pooled Embedding:", tuple(embedding.shape))
    print("Classification Logits:", tuple(logits.shape))
    print("Output Device:", logits.device)
    print("Output Dtype:", logits.dtype)

    print("Feature Extraction Validation: PASSED")


# ============================================================
# 7. CLASSIFICATION VALIDATION
# ============================================================

def validate_classification(model, device, batch_size):

    print_header("CLASSIFICATION OUTPUT")

    model.eval()

    images = torch.randn(
        batch_size, 3, 32, 32,
        device=device
    )

    labels = torch.randint(
        0, NUM_CLASSES,
        (batch_size,),
        device=device
    )

    with torch.inference_mode():

        logits = model(images)

        probabilities = logits.softmax(dim=-1)

        predictions = logits.argmax(dim=-1)

        top5_probabilities, top5_classes = (
            probabilities.topk(5, dim=-1)
        )

        loss = F.cross_entropy(logits, labels)

    torch.testing.assert_close(
        probabilities.sum(dim=-1),
        torch.ones(batch_size, device=device),
        rtol=1e-5,
        atol=1e-6
    )

    assert predictions.shape == (batch_size,)
    assert top5_classes.shape == (batch_size, 5)
    assert predictions.min().item() >= 0
    assert predictions.max().item() < NUM_CLASSES

    validate_finite(loss, "classification loss")

    print("Logits Shape:", tuple(logits.shape))
    print("Probability Shape:", tuple(probabilities.shape))
    print("Predicted Classes:", predictions.tolist())
    print("Top-5 Classes:", top5_classes.tolist())
    print("Top-5 Probabilities:", top5_probabilities.tolist())
    print("Synthetic Cross-Entropy Loss:", loss.item())

    print("Classification Validation: PASSED")


# ============================================================
# 8. GRADIENT VALIDATION
# ============================================================

def validate_gradients(model):

    gradient_elements = 0
    squared_norms = []

    for name, parameter in model.named_parameters():

        if not parameter.requires_grad:
            continue

        if parameter.grad is None:
            raise RuntimeError(f"Missing gradient: {name}")

        validate_finite(parameter.grad, name)

        gradient_elements += parameter.grad.numel()

        squared_norms.append(
            parameter.grad.detach().norm().square()
        )

    _, trainable = count_parameters(model)

    assert gradient_elements == trainable

    global_norm = torch.stack(
        squared_norms
    ).sum().sqrt().item()

    assert global_norm > 0

    return gradient_elements, global_norm


# ============================================================
# 9. TRAINING SMOKE TEST
# ============================================================

def validate_training(model, device, batch_size):

    print_header("END-TO-END TRAINING SMOKE TEST")

    model.train()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-4,
        weight_decay=0.05,
        foreach=False
    )

    criterion = nn.CrossEntropyLoss()

    images = torch.randn(
        batch_size, 3, 32, 32,
        device=device,
        requires_grad=True
    )

    labels = torch.randint(
        0, NUM_CLASSES,
        (batch_size,),
        device=device
    )

    tracked_parameters = {
        "patch_embedding": model.backbone.patch_embedding.projection.weight,
        "patch_merging": model.backbone.stages[0].downsample.reduction.weight,
        "classification_head": model.head.weight
    }

    before = {
        name: parameter.detach().clone()
        for name, parameter in tracked_parameters.items()
    }

    optimizer.zero_grad(set_to_none=True)

    logits = model(images)

    loss = criterion(logits, labels)

    validate_finite(loss, "training loss")

    loss.backward()

    elements, gradient_norm = validate_gradients(model)

    assert images.grad is not None

    validate_finite(images.grad, "image gradient")

    assert images.grad.norm().item() > 0

    optimizer.step()

    weight_updates = {}

    for name, parameter in tracked_parameters.items():

        difference = (
            parameter.detach() - before[name]
        ).abs().max().item()

        assert difference > 0, name

        weight_updates[name] = difference

        print(f"{name} Maximum Weight Update: {difference:.10f}")

    for name, parameter in model.named_parameters():
        validate_finite(parameter, name)

    print("Training Loss:", loss.item())
    print(f"Gradient Elements: {elements:,}")
    print("Global Gradient Norm:", gradient_norm)
    print("Image Gradient Norm:", images.grad.norm().item())
    print("Gradient Coverage: 100%")
    print("Optimizer Update Validation: PASSED")
    print("Training Smoke Test: PASSED")

    metrics = {
        "synthetic_loss": loss.item(),
        "gradient_elements": elements,
        "gradient_norm": gradient_norm,
        "weight_updates": weight_updates
    }

    optimizer.zero_grad(set_to_none=True)

    del optimizer

    return metrics


# ============================================================
# 10. EVALUATION DETERMINISM
# ============================================================

def validate_evaluation(model, device):

    print_header("EVALUATION DETERMINISM")

    model.eval()

    images = torch.randn(
        1, 3, 32, 32,
        device=device
    )

    with torch.inference_mode():

        first = model(images)

        second = model(images)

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
# 11. CHECKPOINT SAVE AND RESTORE
# ============================================================

def validate_checkpoint(model, device):

    print_header("CHECKPOINT SAVE AND RESTORE")

    CHECKPOINT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    path = CHECKPOINT_DIR / "swin_tiny_smoke_test.pt"

    checkpoint = {
        "architecture": "swin_tiny",
        "config": model.get_config(),
        "model_state_dict": model.state_dict(),
        "checkpoint_type": "synthetic_smoke_test"
    }

    torch.save(checkpoint, path)

    loaded = torch.load(
        path,
        map_location="cpu",
        weights_only=True
    )

    restored = SwinTransformer(
        **loaded["config"]
    )

    restored.load_state_dict(
        loaded["model_state_dict"],
        strict=True
    )

    restored = restored.to(device)

    model.eval()
    restored.eval()

    images = torch.randn(
        1, 3, 32, 32,
        device=device
    )

    with torch.inference_mode():

        original = model(images)

        reconstructed = restored(images)

    torch.testing.assert_close(
        original,
        reconstructed,
        rtol=1e-5,
        atol=1e-6
    )

    difference = (
        original - reconstructed
    ).abs().max().item()

    size_mib = path.stat().st_size / 1024**2

    print("Checkpoint:", path)
    print(f"Checkpoint Size: {size_mib:.4f} MiB")
    print("Maximum Restored Difference:", difference)
    print("Checkpoint Validation: PASSED")

    del restored, loaded, checkpoint

    return {
        "path": str(path),
        "size_mib": size_mib,
        "restored_difference": difference
    }


# ============================================================
# 12. INVALID INPUT VALIDATION
# ============================================================

def validate_invalid_inputs(model, device):

    print_header("INVALID INPUT VALIDATION")

    cases = [
        (
            "Invalid image resolution",
            lambda: model(
                torch.randn(1, 3, 31, 31, device=device)
            )
        ),
        (
            "Invalid input channels",
            lambda: model(
                torch.randn(1, 1, 32, 32, device=device)
            )
        ),
        (
            "Invalid class count",
            lambda: swin_tiny(num_classes=0)
        )
    ]

    for name, operation in cases:

        try:
            operation()

        except ValueError:
            print(f"{name}: REJECTED")

        else:
            raise RuntimeError(f"Invalid input accepted: {name}")

    print("Input Validation: PASSED")


# ============================================================
# 13. GPU MEMORY ANALYSIS
# ============================================================

def get_gpu_memory(device):

    if device.type != "cuda":
        return {}

    torch.cuda.synchronize(0)

    free, total = torch.cuda.mem_get_info(0)

    metrics = {
        "total_vram_mib": total / 1024**2,
        "free_vram_mib": free / 1024**2,
        "allocated_mib": torch.cuda.memory_allocated(0) / 1024**2,
        "reserved_mib": torch.cuda.memory_reserved(0) / 1024**2,
        "peak_allocated_mib": torch.cuda.max_memory_allocated(0) / 1024**2,
        "peak_reserved_mib": torch.cuda.max_memory_reserved(0) / 1024**2
    }

    print_header("GPU MEMORY ANALYSIS")

    for name, value in metrics.items():
        print(f"{name}: {value:.4f} MiB")

    return metrics


# ============================================================
# 14. MODEL REPORT
# ============================================================

def export_report(model, device, training, checkpoint, memory):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    total, trainable = count_parameters(model)

    report = {
        "architecture": "Swin Transformer Tiny",
        "dataset_configuration": "CIFAR-100",
        "validation_type": "synthetic_smoke_test",
        "pytorch_version": str(torch.__version__),
        "device": str(device),
        "gpu": (
            torch.cuda.get_device_name(0)
            if device.type == "cuda"
            else None
        ),
        "config": model.get_config(),
        "total_parameters": total,
        "trainable_parameters": trainable,
        "parameter_memory_mib": total * 4 / 1024**2,
        "training_validation": training,
        "checkpoint": checkpoint,
        "gpu_memory": memory,
        "validation_status": "PASSED"
    }

    path = OUTPUT_DIR / "swin_tiny_validation.json"

    with path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("Validation Report:", path)


# ============================================================
# 15. MAIN EXECUTION
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--batch-size",
        type=int,
        default=BATCH_SIZE
    )

    args = parser.parse_args()

    if args.batch_size <= 0:
        parser.error("Batch size must be positive.")

    torch.manual_seed(SEED)

    device = torch.device(
        "cuda:0" if torch.cuda.is_available() else "cpu"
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

    print_header("COMPLETE SWIN TRANSFORMER TINY")

    print("PyTorch:", torch.__version__)
    print("Device:", device)
    print("Batch Size:", args.batch_size)

    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    model = swin_tiny().to(device)

    validate_parameters(model)

    validate_features(model, device, args.batch_size)

    validate_classification(model, device, args.batch_size)

    training = validate_training(
        model, device, args.batch_size
    )

    validate_evaluation(model, device)

    checkpoint = validate_checkpoint(model, device)

    validate_invalid_inputs(model, device)

    memory = get_gpu_memory(device)

    export_report(
        model,
        device,
        training,
        checkpoint,
        memory
    )

    total, trainable = count_parameters(model)

    print_header("SWIN TINY FINAL SUMMARY")

    print("Architecture: Swin Transformer Tiny")
    print("Dataset Configuration: CIFAR-100")
    print(f"Total Parameters: {total:,}")
    print(f"Trainable Parameters: {trainable:,}")
    print("Transformer Blocks: 12")
    print("Patch Merging Layers: 3")
    print("Output Classes: 100")
    print("Parameter Validation: PASSED")
    print("Feature Extraction Validation: PASSED")
    print("Classification Validation: PASSED")
    print("Training Smoke Test: PASSED")
    print("Optimizer Update Validation: PASSED")
    print("Evaluation Validation: PASSED")
    print("Checkpoint Validation: PASSED")
    print("Input Validation: PASSED")

    print(
        "\nTITAN - SWIN TINY IMPLEMENTATION COMPLETED"
    )


if __name__ == "__main__":
    main()
