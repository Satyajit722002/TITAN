
# ============================================================
# PROJECT TITAN
# Custom CIFAR-100 Dataset and DataLoader Engine
# Phase 6.1 - Dataset, Batching and CUDA Transfer
# ============================================================

import torch
import numpy as np

from PIL import Image
from torch.utils.data import Dataset, DataLoader

from cifar100_inspector import (
    PROJECT_ROOT,
    load_pickle_file,
    reconstruct_image
)

from cifar100_transforms import (
    load_normalization_statistics,
    build_train_transform,
    build_eval_transform
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

OUTPUT_PATH = PROJECT_ROOT / "outputs" / "datasets"

SPLIT_PATH = OUTPUT_PATH / "dataset_splits.npz"

RANDOM_SEED = 42
BATCH_SIZE = 16
IMAGE_SIZE = 32
NUM_WORKERS = 0

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

PIN_MEMORY = DEVICE.type == "cuda"


# ============================================================
# 2. CUSTOM PYTORCH DATASET
# ============================================================

class CIFAR100Dataset(Dataset):

    def __init__(
        self,
        dataset,
        indices=None,
        transform=None
    ):

        self.images = dataset["data"]

        self.labels = np.asarray(
            dataset["fine_labels"],
            dtype=np.int64
        )

        self.coarse_labels = np.asarray(
            dataset["coarse_labels"],
            dtype=np.int64
        )

        self.transform = transform

        if indices is None:

            self.indices = np.arange(
                len(self.images),
                dtype=np.int64
            )

        else:

            self.indices = np.asarray(
                indices,
                dtype=np.int64
            )

        if len(self.images) != len(self.labels):

            raise ValueError(
                "Image and label counts do not match."
            )

        if len(self.images) != len(self.coarse_labels):

            raise ValueError(
                "Coarse label count does not match."
            )

        if self.indices.ndim != 1:

            raise ValueError("Indices must be one-dimensional.")

        if len(self.indices) == 0:

            raise ValueError("Dataset is empty.")

        if (
            self.indices.min() < 0
            or self.indices.max() >= len(self.images)
        ):

            raise IndexError("Invalid dataset indices.")

    def __len__(self):

        return len(self.indices)

    def __getitem__(self, index):

        actual_index = int(self.indices[index])

        flattened_image = self.images[actual_index]

        image_array = reconstruct_image(
            flattened_image
        )

        image = Image.fromarray(image_array)

        if self.transform is not None:

            image = self.transform(image)

        fine_label = int(
            self.labels[actual_index]
        )

        coarse_label = int(
            self.coarse_labels[actual_index]
        )

        return {
            "image": image,
            "label": fine_label,
            "coarse_label": coarse_label,
            "index": actual_index
        }


# ============================================================
# 3. LOAD SAVED DATASET SPLITS
# ============================================================

def load_dataset_splits():

    if not SPLIT_PATH.is_file():

        raise FileNotFoundError(
            "Run cifar100_analyzer.py first."
        )

    with np.load(
        SPLIT_PATH,
        allow_pickle=False
    ) as splits:

        train_indices = splits["train_indices"]

        validation_indices = splits[
            "validation_indices"
        ]

    if len(train_indices) != 45000:

        raise ValueError("Invalid training split size.")

    if len(validation_indices) != 5000:

        raise ValueError("Invalid validation split size.")

    overlap = np.intersect1d(
        train_indices,
        validation_indices
    )

    if len(overlap) != 0:

        raise ValueError("Dataset split overlap detected.")

    combined = np.concatenate(
        [train_indices, validation_indices]
    )

    if not np.array_equal(
        np.sort(combined),
        np.arange(50000)
    ):

        raise ValueError("Invalid dataset split coverage.")

    return train_indices, validation_indices


# ============================================================
# 4. BUILD TRAINING, VALIDATION AND TEST DATASETS
# ============================================================

def build_datasets(image_size=IMAGE_SIZE):

    print("\n" + "=" * 60)
    print("TITAN - BUILDING CUSTOM DATASETS")
    print("=" * 60)

    mean, std = load_normalization_statistics()

    train_transform = build_train_transform(
        mean,
        std,
        image_size=image_size
    )

    eval_transform = build_eval_transform(
        mean,
        std,
        image_size=image_size
    )

    train_data = load_pickle_file("train")
    test_data = load_pickle_file("test")

    train_indices, validation_indices = (
        load_dataset_splits()
    )

    train_dataset = CIFAR100Dataset(
        dataset=train_data,
        indices=train_indices,
        transform=train_transform
    )

    validation_dataset = CIFAR100Dataset(
        dataset=train_data,
        indices=validation_indices,
        transform=eval_transform
    )

    test_dataset = CIFAR100Dataset(
        dataset=test_data,
        transform=eval_transform
    )

    print("Training Dataset:", len(train_dataset))
    print("Validation Dataset:", len(validation_dataset))
    print("Testing Dataset:", len(test_dataset))

    print("Input Resolution:", image_size)
    print("Dataset Construction: PASSED")

    return (
        train_dataset,
        validation_dataset,
        test_dataset
    )


# ============================================================
# 5. BUILD DATALOADERS
# ============================================================

def build_dataloaders(
    train_dataset,
    validation_dataset,
    test_dataset,
    batch_size=BATCH_SIZE,
    num_workers=NUM_WORKERS,
    pin_memory=PIN_MEMORY
):

    print("\n" + "=" * 60)
    print("TITAN - BUILDING DATALOADERS")
    print("=" * 60)

    generator = torch.Generator()

    generator.manual_seed(RANDOM_SEED)

    common_options = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
        "persistent_workers": num_workers > 0,
        "drop_last": False
    }

    train_loader = DataLoader(
        train_dataset,
        shuffle=True,
        generator=generator,
        **common_options
    )

    validation_loader = DataLoader(
        validation_dataset,
        shuffle=False,
        **common_options
    )

    test_loader = DataLoader(
        test_dataset,
        shuffle=False,
        **common_options
    )

    print("Batch Size:", batch_size)
    print("Worker Processes:", num_workers)
    print("Pinned Memory Enabled:", pin_memory)

    print("Training Batches:", len(train_loader))
    print("Validation Batches:", len(validation_loader))
    print("Testing Batches:", len(test_loader))

    print("DataLoader Construction: PASSED")

    return (
        train_loader,
        validation_loader,
        test_loader
    )


# ============================================================
# 6. INSPECT INDIVIDUAL DATASET SAMPLE
# ============================================================

def inspect_sample(dataset, fine_names, coarse_names):

    print("\n" + "=" * 60)
    print("TITAN - INDIVIDUAL SAMPLE INSPECTION")
    print("=" * 60)

    sample = dataset[0]

    image = sample["image"]
    label = sample["label"]
    coarse_label = sample["coarse_label"]

    print("Original Dataset Index:", sample["index"])
    print("Image Shape:", tuple(image.shape))
    print("Image Dtype:", image.dtype)
    print("Image Device:", image.device)

    print("Fine Label:", label)
    print("Fine Class:", fine_names[label])

    print("Coarse Label:", coarse_label)
    print("Coarse Class:", coarse_names[coarse_label])

    print("Sample Inspection: PASSED")


# ============================================================
# 7. VALIDATE IMAGE BATCH
# ============================================================

def validate_batch(batch, image_size=IMAGE_SIZE):

    images = batch["image"]
    labels = batch["label"]

    coarse_labels = batch["coarse_label"]
    indices = batch["index"]

    if images.ndim != 4:

        raise ValueError("Expected NCHW image batch.")

    if tuple(images.shape[1:]) != (
        3, image_size, image_size
    ):

        raise ValueError(
            f"Invalid image dimensions: {images.shape}"
        )

    if images.dtype != torch.float32:

        raise TypeError("Expected FP32 images.")

    if labels.dtype != torch.int64:

        raise TypeError("Expected int64 labels.")

    if labels.shape != (len(images),):

        raise ValueError("Image and label counts differ.")

    if coarse_labels.shape != labels.shape:

        raise ValueError("Invalid coarse label shape.")

    if indices.shape != labels.shape:

        raise ValueError("Invalid sample index shape.")

    if not torch.isfinite(images).all().item():

        raise ValueError("Non-finite image values detected.")

    if labels.min().item() < 0 or labels.max().item() >= 100:

        raise ValueError("Invalid fine class labels.")

    if (
        coarse_labels.min().item() < 0
        or coarse_labels.max().item() >= 20
    ):

        raise ValueError("Invalid coarse class labels.")

    return True


# ============================================================
# 8. INSPECT DATALOADER BATCH
# ============================================================

def inspect_batch(loader, name):

    print("\n" + "=" * 60)
    print(f"TITAN - {name.upper()} BATCH INSPECTION")
    print("=" * 60)

    batch = next(iter(loader))

    validate_batch(batch)

    images = batch["image"]
    labels = batch["label"]

    memory_bytes = (
        images.numel() * images.element_size()
    )

    print("Image Batch Shape:", tuple(images.shape))
    print("Label Batch Shape:", tuple(labels.shape))

    print("Image Dtype:", images.dtype)
    print("Label Dtype:", labels.dtype)

    print("Batch Device:", images.device)
    print("Pinned Memory:", images.is_pinned())

    print(
        f"Image Batch Memory: "
        f"{memory_bytes / 1024**2:.6f} MiB"
    )

    print("Batch Labels:", labels.tolist())

    print(
        "Contains NaN:",
        torch.isnan(images).any().item()
    )

    print(
        "Contains Inf:",
        torch.isinf(images).any().item()
    )

    print("Batch Validation: PASSED")

    return batch


# ============================================================
# 9. CPU TO GPU DATA TRANSFER
# ============================================================

def transfer_batch_to_device(batch, device):

    print("\n" + "=" * 60)
    print("TITAN - DEVICE DATA TRANSFER")
    print("=" * 60)

    print("Target Device:", device)

    if device.type == "cuda":

        print(
            "GPU:",
            torch.cuda.get_device_name(device)
        )

        torch.cuda.synchronize(device)

        allocated_before = torch.cuda.memory_allocated(
            device
        )

    images = batch["image"].to(
        device,
        non_blocking=PIN_MEMORY
    )

    labels = batch["label"].to(
        device,
        non_blocking=PIN_MEMORY
    )

    if device.type == "cuda":

        torch.cuda.synchronize(device)

        allocated_after = torch.cuda.memory_allocated(
            device
        )

        print(
            f"Allocated VRAM Before: "
            f"{allocated_before / 1024**2:.6f} MiB"
        )

        print(
            f"Allocated VRAM After: "
            f"{allocated_after / 1024**2:.6f} MiB"
        )

        print(
            f"Additional Allocated VRAM: "
            f"{(allocated_after - allocated_before) / 1024**2:.6f} MiB"
        )

    print("Image Device:", images.device)
    print("Label Device:", labels.device)

    print("GPU Image Shape:", tuple(images.shape))
    print("GPU Label Shape:", tuple(labels.shape))

    if images.device != labels.device:

        raise RuntimeError("Device mismatch detected.")

    if not torch.equal(
        images.cpu(),
        batch["image"]
    ):

        raise RuntimeError("Image transfer validation failed.")

    if not torch.equal(
        labels.cpu(),
        batch["label"]
    ):

        raise RuntimeError("Label transfer validation failed.")

    print("Data Transfer Validation: PASSED")

    return images, labels


# ============================================================
# 10. VALIDATE EVALUATION REPRODUCIBILITY
# ============================================================

def validate_evaluation_loader(loader):

    print("\n" + "=" * 60)
    print("TITAN - EVALUATION REPRODUCIBILITY")
    print("=" * 60)

    first_batch = next(iter(loader))
    second_batch = next(iter(loader))

    same_images = torch.equal(
        first_batch["image"],
        second_batch["image"]
    )

    same_labels = torch.equal(
        first_batch["label"],
        second_batch["label"]
    )

    same_indices = torch.equal(
        first_batch["index"],
        second_batch["index"]
    )

    print("Identical Images:", same_images)
    print("Identical Labels:", same_labels)
    print("Identical Indices:", same_indices)

    if not all([
        same_images,
        same_labels,
        same_indices
    ]):

        raise RuntimeError(
            "Evaluation reproducibility failed."
        )

    print("Evaluation Reproducibility: PASSED")


# ============================================================
# 11. MAIN EXECUTION PIPELINE
# ============================================================

def main():

    torch.manual_seed(RANDOM_SEED)

    print("=" * 60)
    print("TITAN - CUSTOM DATASET AND DATALOADER ENGINE")
    print("=" * 60)

    print("PyTorch Version:", torch.__version__)
    print("CUDA Available:", torch.cuda.is_available())
    print("Selected Device:", DEVICE)

    metadata = load_pickle_file("meta")

    fine_names = metadata["fine_label_names"]
    coarse_names = metadata["coarse_label_names"]

    (
        train_dataset,
        validation_dataset,
        test_dataset
    ) = build_datasets()

    inspect_sample(
        train_dataset,
        fine_names,
        coarse_names
    )

    (
        train_loader,
        validation_loader,
        test_loader
    ) = build_dataloaders(
        train_dataset,
        validation_dataset,
        test_dataset
    )

    train_batch = inspect_batch(
        train_loader,
        "Training"
    )

    inspect_batch(
        validation_loader,
        "Validation"
    )

    inspect_batch(
        test_loader,
        "Testing"
    )

    transfer_batch_to_device(
        train_batch,
        DEVICE
    )

    validate_evaluation_loader(
        validation_loader
    )

    print("\n" + "=" * 60)
    print("TITAN - DATA PIPELINE VALIDATION COMPLETED")
    print("=" * 60)


if __name__ == "__main__":

    main()
