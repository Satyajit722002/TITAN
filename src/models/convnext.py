
# ============================================================
# PROJECT TITAN
# Phase 7.5 - Complete ConvNeXt Tiny Assembly
# ============================================================

import math
import gc
from pathlib import Path

import torch
import torch.nn as nn

from convnext_blocks import count_parameters

from convnext_backbone import (
    ConvNeXtBackbone,
    TINY_DEPTHS,
    TINY_DIMS
)

from convnext_head import (
    ConvNeXtHead,
    initialize_model,
    scale_classifier
)


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints" / "convnext"

CHECKPOINT_PATH = (
    CHECKPOINT_DIR / "convnext_tiny_smoke_test.pt"
)

SEED = 42

NUM_CLASSES = 100

IMAGE_SIZE = 32

BATCH_SIZE = 2

EXPECTED_PARAMETERS = 27_895_012


# ============================================================
# 2. COMPLETE CONVNEXT MODEL
# ============================================================

class ConvNeXt(nn.Module):

    def __init__(
        self,
        in_channels=3,
        num_classes=100,
        depths=TINY_DEPTHS,
        dims=TINY_DIMS,
        drop_path_rate=0.1,
        layer_scale_init_value=1e-6,
        stem_type="cifar",
        head_init_scale=1.0
    ):

        super().__init__()

        self.config = {
            "in_channels": in_channels,
            "num_classes": num_classes,
            "depths": tuple(depths),
            "dims": tuple(dims),
            "drop_path_rate": drop_path_rate,
            "layer_scale_init_value": (
                layer_scale_init_value
            ),
            "stem_type": stem_type,
            "head_init_scale": head_init_scale
        }

        self.num_classes = num_classes

        # Feature extraction backbone

        self.backbone = ConvNeXtBackbone(
            in_channels=in_channels,
            depths=depths,
            dims=dims,
            drop_path_rate=drop_path_rate,
            layer_scale_init_value=(
                layer_scale_init_value
            ),
            stem_type=stem_type
        )

        # Classification head

        self.head = ConvNeXtHead(
            in_features=dims[-1],
            num_classes=num_classes
        )

        # Initialize the entire architecture once

        initialize_model(
            self,
            std=0.02
        )

        scale_classifier(
            self.head,
            head_init_scale=head_init_scale
        )

    def forward_features(self, x):

        # NCHW feature maps

        return self.backbone(x)

    def forward_embedding(self, x):

        # NCHW -> NC normalized embeddings

        features = self.forward_features(x)

        return self.head.forward_features(
            features
        )

    def forward(self, x):

        # Raw classification logits

        features = self.forward_features(x)

        logits = self.head(features)

        return logits

    def get_config(self):

        return dict(self.config)


# ============================================================
# 3. CONVNEXT TINY MODEL FACTORY
# ============================================================

def convnext_tiny(
    num_classes=100,
    in_channels=3,
    stem_type="cifar",
    drop_path_rate=0.1,
    layer_scale_init_value=1e-6,
    head_init_scale=1.0
):

    return ConvNeXt(
        in_channels=in_channels,
        num_classes=num_classes,
        depths=TINY_DEPTHS,
        dims=TINY_DIMS,
        drop_path_rate=drop_path_rate,
        layer_scale_init_value=(
            layer_scale_init_value
        ),
        stem_type=stem_type,
        head_init_scale=head_init_scale
    )


# ============================================================
# 4. GPU MEMORY REPORTING
# ============================================================

def print_gpu_memory(device):

    if device.type != "cuda":
        return

    torch.cuda.synchronize(device)

    free_memory, total_memory = (
        torch.cuda.mem_get_info(device)
    )

    print(
        "Current Allocated VRAM:",
        f"{torch.cuda.memory_allocated(device) / 1024**2:.4f} MiB"
    )

    print(
        "Current Reserved VRAM:",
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

    print(
        "Available Device VRAM:",
        f"{free_memory / 1024**2:.2f} MiB"
    )

    print(
        "Total Device VRAM:",
        f"{total_memory / 1024**2:.2f} MiB"
    )


# ============================================================
# 5. COMPLETE MODEL PARAMETER VALIDATION
# ============================================================

def validate_parameters(model):

    print("\n" + "=" * 65)
    print("TITAN - COMPLETE MODEL PARAMETER VALIDATION")
    print("=" * 65)

    backbone_total, _ = count_parameters(
        model.backbone
    )

    head_total, _ = count_parameters(
        model.head
    )

    total, trainable = count_parameters(model)

    if total != EXPECTED_PARAMETERS:

        raise RuntimeError(
            f"Expected {EXPECTED_PARAMETERS:,}, "
            f"received {total:,}."
        )

    if backbone_total + head_total != total:

        raise RuntimeError(
            "Component parameter mismatch."
        )

    if total != trainable:

        raise RuntimeError(
            "Unexpected frozen parameters."
        )

    parameter_bytes = sum(
        p.numel() * p.element_size()
        for p in model.parameters()
    )

    print(
        "Backbone Parameters:",
        f"{backbone_total:,}"
    )

    print(
        "Classification Head Parameters:",
        f"{head_total:,}"
    )

    print("Total Parameters:", f"{total:,}")

    print(
        "Trainable Parameters:",
        f"{trainable:,}"
    )

    print(
        "Parameter Memory:",
        f"{parameter_bytes / 1024**2:.4f} MiB"
    )

    print(
        "Total Parameter Tensors:",
        len(list(model.parameters()))
    )

    print("Parameter Validation: PASSED")


# ============================================================
# 6. END-TO-END FORWARD VALIDATION
# ============================================================

def validate_forward(model, device):

    print("\n" + "=" * 65)
    print("TITAN - COMPLETE MODEL FORWARD PASS")
    print("=" * 65)

    model.eval()

    x = torch.randn(
        BATCH_SIZE,
        3,
        IMAGE_SIZE,
        IMAGE_SIZE,
        device=device
    )

    with torch.inference_mode():

        features = model.forward_features(x)

        embeddings = model.forward_embedding(x)

        logits = model(x)

        reference_logits = (
            model.head.classifier(embeddings)
        )

        torch.testing.assert_close(
            logits,
            reference_logits,
            rtol=1e-5,
            atol=1e-6
        )

    expected_features = (
        BATCH_SIZE, 768, 4, 4
    )

    expected_embeddings = (
        BATCH_SIZE, 768
    )

    expected_logits = (
        BATCH_SIZE, NUM_CLASSES
    )

    if tuple(features.shape) != expected_features:

        raise RuntimeError(
            "Invalid backbone feature shape."
        )

    if tuple(embeddings.shape) != expected_embeddings:

        raise RuntimeError(
            "Invalid embedding shape."
        )

    if tuple(logits.shape) != expected_logits:

        raise RuntimeError(
            "Invalid classification shape."
        )

    for name, tensor in [
        ("Features", features),
        ("Embeddings", embeddings),
        ("Logits", logits)
    ]:

        if not torch.isfinite(tensor).all().item():

            raise RuntimeError(
                f"Invalid values in {name}."
            )

    print("Input Shape:", tuple(x.shape))

    print(
        "Backbone Features:",
        tuple(features.shape)
    )

    print(
        "Normalized Embeddings:",
        tuple(embeddings.shape)
    )

    print(
        "Classification Logits:",
        tuple(logits.shape)
    )

    print("Output Device:", logits.device)
    print("Output Dtype:", logits.dtype)

    print(
        "Logit Mean:",
        f"{logits.mean().item():.8f}"
    )

    print(
        "Logit Std:",
        f"{logits.std().item():.8f}"
    )

    print("Feature Validation: PASSED")
    print("Embedding Validation: PASSED")
    print("Classification Validation: PASSED")
    print("Forward Propagation: PASSED")


# ============================================================
# 7. COMPLETE GRADIENT VALIDATION
# ============================================================

def validate_gradients(model):

    gradient_tensors = 0
    gradient_elements = 0
    nonzero_gradient_elements = 0

    squared_norm = 0.0

    for name, parameter in model.named_parameters():

        if not parameter.requires_grad:
            continue

        if parameter.grad is None:

            raise RuntimeError(
                f"Missing gradient: {name}"
            )

        gradient = parameter.grad.detach()

        if not torch.isfinite(gradient).all().item():

            raise RuntimeError(
                f"Non-finite gradient: {name}"
            )

        gradient_tensors += 1

        gradient_elements += gradient.numel()

        nonzero_gradient_elements += (
            torch.count_nonzero(gradient).item()
        )

        squared_norm += (
            gradient.square().sum().item()
        )

    _, trainable = count_parameters(model)

    if gradient_elements != trainable:

        raise RuntimeError(
            "Gradient coverage mismatch."
        )

    global_norm = math.sqrt(squared_norm)

    if global_norm <= 0:

        raise RuntimeError(
            "All model gradients are zero."
        )

    print("Gradient Tensors:", gradient_tensors)

    print(
        "Gradient Elements:",
        f"{gradient_elements:,}"
    )

    print(
        "Nonzero Gradient Elements:",
        f"{nonzero_gradient_elements:,}"
    )

    print(
        "Gradient Coverage:",
        f"{gradient_elements / trainable * 100:.2f}%"
    )

    print(
        "Global Gradient L2 Norm:",
        f"{global_norm:.8f}"
    )

    print("Gradient Numerical Validation: PASSED")
    print("Gradient Coverage Validation: PASSED")


# ============================================================
# 8. FIRST COMPLETE OPTIMIZER UPDATE
# ============================================================

def validate_training_step(model, device):

    print("\n" + "=" * 65)
    print("TITAN - FIRST END-TO-END TRAINING STEP")
    print("=" * 65)

    model.train()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-4,
        weight_decay=0.05,
        foreach=False
    )

    criterion = nn.CrossEntropyLoss()

    images = torch.randn(
        BATCH_SIZE,
        3,
        IMAGE_SIZE,
        IMAGE_SIZE,
        device=device
    )

    labels = torch.tensor(
        [19, 47],
        dtype=torch.long,
        device=device
    )

    # Record representative model parameters

    tracked_parameters = {
        "stem": model.backbone.stem.conv.weight,
        "classifier": model.head.classifier.weight
    }

    before_update = {
        name: parameter.detach().clone()
        for name, parameter in tracked_parameters.items()
    }

    if device.type == "cuda":

        torch.cuda.reset_peak_memory_stats(device)

    # Clear previous gradients

    optimizer.zero_grad(set_to_none=True)

    # Forward propagation

    logits = model(images)

    # Classification objective

    loss = criterion(logits, labels)

    if not torch.isfinite(loss).item():

        raise RuntimeError(
            "Non-finite classification loss."
        )

    print("Input Shape:", tuple(images.shape))
    print("Target Labels:", labels.tolist())
    print("Logit Shape:", tuple(logits.shape))

    print(
        "Training Loss:",
        f"{loss.item():.8f}"
    )

    print("Forward Propagation: PASSED")

    # Backward propagation

    loss.backward()

    print("Backward Propagation: PASSED")

    validate_gradients(model)

    # First optimizer update

    optimizer.step()

    print("\nParameter Update Analysis:")

    for name, parameter in tracked_parameters.items():

        difference = (
            parameter.detach()
            - before_update[name]
        )

        max_change = (
            difference.abs().max().item()
        )

        mean_change = (
            difference.abs().mean().item()
        )

        if max_change <= 0:

            raise RuntimeError(
                f"Parameter did not update: {name}"
            )

        print(
            f"{name:<15} "
            f"Max Change: {max_change:.10f} | "
            f"Mean Change: {mean_change:.10f}"
        )

    for name, parameter in model.named_parameters():

        if not torch.isfinite(parameter).all().item():

            raise RuntimeError(
                f"Invalid updated parameter: {name}"
            )

    print("\nOptimizer: AdamW")
    print("Learning Rate: 0.0001")
    print("Weight Decay: 0.05")
    print("Optimizer Update: PASSED")
    print("Parameter Update Validation: PASSED")

    # Inspect actual optimizer state memory

    optimizer_state_bytes = sum(
        value.numel() * value.element_size()
        for state in optimizer.state.values()
        for value in state.values()
        if torch.is_tensor(value)
    )

    print(
        "Optimizer State Memory:",
        f"{optimizer_state_bytes / 1024**2:.4f} MiB"
    )

    print()

    print_gpu_memory(device)

    # Remove gradients after validation

    optimizer.zero_grad(set_to_none=True)

    print("End-to-End Training Step: PASSED")

    return loss.item()


# ============================================================
# 9. INFERENCE AND TOP-K PREDICTIONS
# ============================================================

def validate_inference(model, device):

    print("\n" + "=" * 65)
    print("TITAN - CLASSIFICATION INFERENCE")
    print("=" * 65)

    model.eval()

    images = torch.randn(
        BATCH_SIZE,
        3,
        IMAGE_SIZE,
        IMAGE_SIZE,
        device=device
    )

    with torch.inference_mode():

        logits = model(images)

        probabilities = torch.softmax(
            logits,
            dim=1
        )

        top5_probabilities, top5_indices = (
            probabilities.topk(
                k=5,
                dim=1
            )
        )

        top1_predictions = logits.argmax(
            dim=1
        )

        torch.testing.assert_close(
            probabilities.sum(dim=1),
            torch.ones(
                BATCH_SIZE,
                device=device
            )
        )

        if not torch.equal(
            top1_predictions,
            top5_indices[:, 0]
        ):

            raise RuntimeError(
                "Top-1 and Top-5 mismatch."
            )

        for index in range(BATCH_SIZE):

            print(f"\nSample {index + 1}:")

            print(
                "Top-1 Class:",
                top1_predictions[index].item()
            )

            print("Top-5 Predictions:")

            for rank in range(5):

                class_id = (
                    top5_indices[index, rank].item()
                )

                probability = (
                    top5_probabilities[index, rank]
                    .item()
                )

                print(
                    f"  Rank {rank + 1} | "
                    f"Class {class_id:02d} | "
                    f"Probability: {probability * 100:.4f}%"
                )

    print("\nProbability Validation: PASSED")
    print("Top-K Validation: PASSED")
    print("Inference Validation: PASSED")

    print(
        "Note: Predictions use synthetic inputs "
        "and are not an accuracy measurement."
    )

    return images


# ============================================================
# 10. EVALUATION CONSISTENCY
# ============================================================

def validate_evaluation(model, images):

    print("\n" + "=" * 65)
    print("TITAN - COMPLETE MODEL EVALUATION CONSISTENCY")
    print("=" * 65)

    model.eval()

    with torch.inference_mode():

        output_1 = model(images)

        output_2 = model(images)

    torch.testing.assert_close(
        output_1,
        output_2,
        rtol=1e-5,
        atol=1e-6
    )

    difference = (
        output_1 - output_2
    ).abs().max().item()

    print("Evaluation Mode:", not model.training)

    print(
        "Maximum Output Difference:",
        difference
    )

    print("Evaluation Consistency: PASSED")

    return output_1.detach().cpu()


# ============================================================
# 11. MODEL CHECKPOINT SAVING
# ============================================================

def save_checkpoint(model, training_loss):

    print("\n" + "=" * 65)
    print("TITAN - MODEL CHECKPOINT SAVING")
    print("=" * 65)

    CHECKPOINT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    checkpoint = {
        "format_version": 1,
        "architecture": "convnext_tiny",
        "model_config": model.get_config(),
        "model_state_dict": model.state_dict(),
        "training_steps": 1,
        "synthetic_training_loss": training_loss,
        "checkpoint_type": "smoke_test",
        "trained_on_real_dataset": False,
        "pytorch_version": str(torch.__version__)
    }

    # Write to a temporary file before replacing

    temporary_path = CHECKPOINT_PATH.with_suffix(
        ".tmp"
    )

    torch.save(
        checkpoint,
        temporary_path
    )

    temporary_path.replace(CHECKPOINT_PATH)

    if not CHECKPOINT_PATH.is_file():

        raise RuntimeError(
            "Checkpoint creation failed."
        )

    file_size = (
        CHECKPOINT_PATH.stat().st_size / 1024**2
    )

    print("Checkpoint Path:", CHECKPOINT_PATH)

    print(
        "Checkpoint Size:",
        f"{file_size:.4f} MiB"
    )

    print("Checkpoint Type: Synthetic smoke test")
    print("Checkpoint Saving: PASSED")


# ============================================================
# 12. CHECKPOINT RESTORATION
# ============================================================

def validate_checkpoint_restoration(
    images,
    reference_output,
    device
):

    print("\n" + "=" * 65)
    print("TITAN - CHECKPOINT RESTORATION")
    print("=" * 65)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=True
    )

    if checkpoint["format_version"] != 1:

        raise RuntimeError(
            "Unsupported checkpoint format."
        )

    restored_model = ConvNeXt(
        **checkpoint["model_config"]
    )

    restored_model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    restored_model = restored_model.to(device)

    restored_model.eval()

    with torch.inference_mode():

        restored_output = (
            restored_model(images)
            .detach()
            .cpu()
        )

    torch.testing.assert_close(
        restored_output,
        reference_output,
        rtol=1e-5,
        atol=1e-6
    )

    difference = (
        restored_output - reference_output
    ).abs().max().item()

    total, trainable = count_parameters(
        restored_model
    )

    if total != EXPECTED_PARAMETERS:

        raise RuntimeError(
            "Restored parameter count mismatch."
        )

    print(
        "Restored Architecture:",
        checkpoint["architecture"]
    )

    print(
        "Restored Parameters:",
        f"{total:,}"
    )

    print(
        "Restored Trainable Parameters:",
        f"{trainable:,}"
    )

    print(
        "Recorded Training Steps:",
        checkpoint["training_steps"]
    )

    print(
        "Maximum Prediction Difference:",
        difference
    )

    print("State Dictionary Loading: PASSED")
    print("Checkpoint Restoration: PASSED")
    print("Restored Inference Consistency: PASSED")

    return restored_model


# ============================================================
# 13. FINAL MODEL SUMMARY
# ============================================================

def print_model_summary(model):

    print("\n" + "=" * 65)
    print("TITAN - COMPLETE CONVNEXT TINY SUMMARY")
    print("=" * 65)

    total, trainable = count_parameters(model)

    config = model.get_config()

    print("Architecture: ConvNeXt Tiny")
    print("Implementation: Custom PyTorch")
    print("Stem Type:", config["stem_type"])
    print("Input Channels:", config["in_channels"])
    print("Input Resolution: 32 x 32")
    print("Stage Depths:", config["depths"])
    print("Channel Dimensions:", config["dims"])
    print("Total Stages:", len(config["depths"]))
    print("Total Blocks:", sum(config["depths"]))
    print("Output Classes:", config["num_classes"])
    print("DropPath Rate:", config["drop_path_rate"])
    print("Weight Initialization: Truncated Normal")
    print("Initialization Std: 0.02")
    print("Total Parameters:", f"{total:,}")
    print("Trainable Parameters:", f"{trainable:,}")
    print("Classification Head: Implemented")
    print("Optimizer Update: Validated")
    print("Checkpoint Lifecycle: Validated")
    print("Real Dataset Training: Pending")


# ============================================================
# 14. MAIN EXECUTION
# ============================================================

def main():

    torch.manual_seed(SEED)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("=" * 65)
    print("TITAN - COMPLETE CONVNEXT TINY ENGINE")
    print("=" * 65)

    print("PyTorch Version:", torch.__version__)
    print("CUDA Available:", torch.cuda.is_available())
    print("Selected Device:", device)

    if device.type == "cuda":

        torch.cuda.manual_seed_all(SEED)

        print(
            "GPU:",
            torch.cuda.get_device_name(device)
        )

        print_gpu_memory(device)

    # Assemble and initialize complete model

    model = convnext_tiny(
        num_classes=NUM_CLASSES,
        stem_type="cifar",
        drop_path_rate=0.1
    ).to(device)

    validate_parameters(model)

    validate_forward(model, device)

    training_loss = validate_training_step(
        model,
        device
    )

    images = validate_inference(
        model,
        device
    )

    reference_output = validate_evaluation(
        model,
        images
    )

    save_checkpoint(
        model,
        training_loss
    )

    # Release original model before restoration

    del model

    gc.collect()

    if device.type == "cuda":

        torch.cuda.empty_cache()

    restored_model = (
        validate_checkpoint_restoration(
            images,
            reference_output,
            device
        )
    )

    print_model_summary(restored_model)

    print("\n" + "=" * 65)
    print("TITAN - FINAL GPU MEMORY STATUS")
    print("=" * 65)

    print_gpu_memory(device)

    print("\n" + "=" * 65)
    print("TITAN - COMPLETE CONVNEXT TINY ASSEMBLY COMPLETED")
    print("=" * 65)


if __name__ == "__main__":

    main()
