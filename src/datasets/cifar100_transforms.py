
# ============================================================
# PROJECT TITAN
# CIFAR-100 Image Transformation Engine
# Phase 5 - Preprocessing and Data Augmentation
# ============================================================

import json
import torch
import numpy as np

from PIL import Image, ImageDraw
from torchvision import transforms

from cifar100_inspector import (
    PROJECT_ROOT,
    load_pickle_file,
    reconstruct_image
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

OUTPUT_PATH = PROJECT_ROOT / "outputs" / "datasets"

STATISTICS_PATH = OUTPUT_PATH / "dataset_statistics.json"

SPLIT_PATH = OUTPUT_PATH / "dataset_splits.npz"

AUGMENTATION_PATH = OUTPUT_PATH / "augmentation"

RANDOM_SEED = 42

NATIVE_IMAGE_SIZE = 32

DEFAULT_IMAGE_SIZE = 32


# ============================================================
# 2. LOAD NORMALIZATION STATISTICS
# ============================================================

def load_normalization_statistics():

    if not STATISTICS_PATH.is_file():

        raise FileNotFoundError(
            "Run cifar100_analyzer.py first."
        )

    with STATISTICS_PATH.open(
        "r",
        encoding="utf-8"
    ) as file:

        statistics = json.load(file)

    normalization = statistics["normalization"]

    mean = tuple(normalization["mean"])
    std = tuple(normalization["std"])

    if len(mean) != 3 or len(std) != 3:

        raise ValueError("Expected three RGB channels.")

    if not np.all(np.isfinite(mean)):

        raise ValueError("Invalid normalization mean.")

    if not np.all(np.isfinite(std)) or any(
        value <= 0 for value in std
    ):

        raise ValueError("Invalid standard deviation.")

    print("Normalization Mean:", mean)
    print("Normalization Std:", std)

    return mean, std


# ============================================================
# 3. TRAINING TRANSFORM PIPELINE
# ============================================================

def build_train_transform(
    mean,
    std,
    image_size=DEFAULT_IMAGE_SIZE
):

    operations = [

        transforms.RandomCrop(
            NATIVE_IMAGE_SIZE,
            padding=4,
            padding_mode="reflect"
        ),

        transforms.RandomHorizontalFlip(
            p=0.5
        )
    ]

    if image_size != NATIVE_IMAGE_SIZE:

        operations.append(
            transforms.Resize(
                (image_size, image_size),
                interpolation=(
                    transforms.InterpolationMode.BICUBIC
                ),
                antialias=True
            )
        )

    operations.extend([

        transforms.ToTensor(),

        transforms.Normalize(
            mean=mean,
            std=std
        )
    ])

    return transforms.Compose(operations)


# ============================================================
# 4. EVALUATION TRANSFORM PIPELINE
# ============================================================

def build_eval_transform(
    mean,
    std,
    image_size=DEFAULT_IMAGE_SIZE
):

    operations = []

    if image_size != NATIVE_IMAGE_SIZE:

        operations.append(
            transforms.Resize(
                (image_size, image_size),
                interpolation=(
                    transforms.InterpolationMode.BICUBIC
                ),
                antialias=True
            )
        )

    operations.extend([

        transforms.ToTensor(),

        transforms.Normalize(
            mean=mean,
            std=std
        )
    ])

    return transforms.Compose(operations)


# ============================================================
# 5. REVERSE NORMALIZATION FOR VISUALIZATION
# ============================================================

def denormalize_tensor(tensor, mean, std):

    mean_tensor = torch.as_tensor(
        mean,
        dtype=tensor.dtype,
        device=tensor.device
    ).view(3, 1, 1)

    std_tensor = torch.as_tensor(
        std,
        dtype=tensor.dtype,
        device=tensor.device
    ).view(3, 1, 1)

    image = tensor * std_tensor + mean_tensor

    return image.clamp(0, 1)


# ============================================================
# 6. TENSOR TO PIL IMAGE
# ============================================================

def tensor_to_image(tensor, mean, std):

    image_tensor = denormalize_tensor(
        tensor,
        mean,
        std
    )

    return transforms.ToPILImage()(
        image_tensor.detach().cpu()
    )


# ============================================================
# 7. VALIDATE MODEL INPUT TENSOR
# ============================================================

def validate_tensor(tensor, image_size):

    expected_shape = (
        3,
        image_size,
        image_size
    )

    if tuple(tensor.shape) != expected_shape:

        raise ValueError(
            f"Invalid tensor shape: {tensor.shape}"
        )

    if tensor.dtype != torch.float32:

        raise TypeError(
            f"Invalid tensor dtype: {tensor.dtype}"
        )

    if not torch.isfinite(tensor).all().item():

        raise ValueError(
            "Tensor contains NaN or Inf values."
        )

    return True


# ============================================================
# 8. INSPECT TRANSFORMED TENSOR
# ============================================================

def inspect_tensor(name, tensor):

    print("\n" + "-" * 60)
    print(name)
    print("-" * 60)

    print("Tensor Shape:", tuple(tensor.shape))
    print("Tensor Dtype:", tensor.dtype)
    print("Tensor Device:", tensor.device)

    print(
        f"Minimum Value: {tensor.min().item():.6f}"
    )

    print(
        f"Maximum Value: {tensor.max().item():.6f}"
    )

    print(
        f"Mean Value: {tensor.mean().item():.6f}"
    )

    print(
        f"Standard Deviation: "
        f"{tensor.std(unbiased=False).item():.6f}"
    )

    memory_bytes = (
        tensor.numel() * tensor.element_size()
    )

    print(
        f"Tensor Memory: "
        f"{memory_bytes / 1024:.4f} KiB"
    )

    print(
        "Contains NaN:",
        torch.isnan(tensor).any().item()
    )

    print(
        "Contains Inf:",
        torch.isinf(tensor).any().item()
    )


# ============================================================
# 9. AUGMENTATION VISUALIZATION
# ============================================================

def create_augmentation_gallery(
    image,
    train_transform,
    eval_transform,
    mean,
    std
):

    AUGMENTATION_PATH.mkdir(
        parents=True,
        exist_ok=True
    )

    rows = 2
    columns = 5

    display_size = 128
    cell_width = 160
    cell_height = 165

    gallery = Image.new(
        "RGB",
        (
            columns * cell_width,
            rows * cell_height
        ),
        color=(20, 24, 32)
    )

    draw = ImageDraw.Draw(gallery)

    samples = [

        ("Original", image),

        (
            "Evaluation",
            tensor_to_image(
                eval_transform(image),
                mean,
                std
            )
        )
    ]

    for index in range(8):

        augmented_tensor = train_transform(image)

        augmented_image = tensor_to_image(
            augmented_tensor,
            mean,
            std
        )

        samples.append(
            (
                f"Augmentation {index + 1}",
                augmented_image
            )
        )

    for position, (label, sample) in enumerate(
        samples
    ):

        row = position // columns
        column = position % columns

        x = column * cell_width + 16
        y = row * cell_height + 8

        sample = sample.resize(
            (display_size, display_size),
            Image.Resampling.NEAREST
        )

        gallery.paste(sample, (x, y))

        draw.text(
            (
                x + display_size // 2,
                y + display_size + 10
            ),
            label,
            fill=(255, 255, 255),
            anchor="mt"
        )

    gallery_path = (
        AUGMENTATION_PATH
        / "augmentation_gallery.png"
    )

    gallery.save(gallery_path)

    print("\nGallery Samples:", len(samples))
    print("Augmentation Gallery:", gallery_path)


# ============================================================
# 10. RESOLUTION AND MEMORY ANALYSIS
# ============================================================

def analyze_input_resolutions():

    print("\n" + "=" * 60)
    print("TITAN - INPUT RESOLUTION ANALYSIS")
    print("=" * 60)

    resolutions = [
        32,
        64,
        96,
        128,
        224
    ]

    batch_size = 16

    print(
        f"{'Resolution':<14}"
        f"{'Image KiB':>14}"
        f"{'Batch MiB':>14}"
    )

    print("-" * 42)

    for size in resolutions:

        image_bytes = 3 * size * size * 4

        batch_bytes = image_bytes * batch_size

        print(
            f"{size}x{size:<10}"
            f"{image_bytes / 1024:>14.4f}"
            f"{batch_bytes / 1024**2:>14.4f}"
        )

    print("\nBatch Size:", batch_size)

    print(
        "Note: Input tensor memory only. "
        "Model parameters, activations, gradients "
        "and optimizer states are excluded."
    )


# ============================================================
# 11. MAIN EXECUTION PIPELINE
# ============================================================

def main():

    torch.manual_seed(RANDOM_SEED)

    print("=" * 60)
    print("TITAN - IMAGE TRANSFORMATION ENGINE")
    print("=" * 60)

    mean, std = load_normalization_statistics()

    train_transform = build_train_transform(
        mean,
        std
    )

    eval_transform = build_eval_transform(
        mean,
        std
    )

    print("\nTraining Transform:")
    print(train_transform)

    print("\nEvaluation Transform:")
    print(eval_transform)

    train_data = load_pickle_file("train")

    metadata = load_pickle_file("meta")

    if not SPLIT_PATH.is_file():

        raise FileNotFoundError(
            "Dataset split indices not found."
        )

    with np.load(
        SPLIT_PATH,
        allow_pickle=False
    ) as splits:

        sample_index = int(
            splits["train_indices"][0]
        )

    fine_label = train_data["fine_labels"][
        sample_index
    ]

    class_name = metadata["fine_label_names"][
        fine_label
    ]

    image_array = reconstruct_image(
        train_data["data"][sample_index]
    )

    image = Image.fromarray(image_array)

    print("\nSample Index:", sample_index)
    print("Sample Class:", class_name)
    print("Original Image Size:", image.size)

    train_tensor = train_transform(image)

    eval_tensor = eval_transform(image)

    validate_tensor(
        train_tensor,
        DEFAULT_IMAGE_SIZE
    )

    validate_tensor(
        eval_tensor,
        DEFAULT_IMAGE_SIZE
    )

    inspect_tensor(
        "TRAINING TENSOR",
        train_tensor
    )

    inspect_tensor(
        "EVALUATION TENSOR",
        eval_tensor
    )

    # Evaluation must produce identical outputs
    # for the same input image.

    repeated_eval_tensor = eval_transform(image)

    deterministic = torch.equal(
        eval_tensor,
        repeated_eval_tensor
    )

    if not deterministic:

        raise RuntimeError(
            "Evaluation transform is not deterministic."
        )

    print(
        "\nEvaluation Deterministic:",
        deterministic
    )

    print("Tensor Validation: PASSED")

    create_augmentation_gallery(
        image,
        train_transform,
        eval_transform,
        mean,
        std
    )

    analyze_input_resolutions()

    print("\n" + "=" * 60)
    print("TITAN - IMAGE TRANSFORMATION COMPLETED")
    print("=" * 60)


if __name__ == "__main__":

    main()
