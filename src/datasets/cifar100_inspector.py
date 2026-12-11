
# ============================================================
# PROJECT TITAN
# CIFAR-100 Dataset Inspection Engine
# Phase 4.5 - RGB Reconstruction and Visualization
# ============================================================

import pickle
import numpy as np

from pathlib import Path
from PIL import Image, ImageDraw


# ============================================================
# 1. PATH CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "cifar100"
    / "cifar-100-python"
)

OUTPUT_PATH = PROJECT_ROOT / "outputs" / "datasets"


# ============================================================
# 2. DATASET FILE VALIDATION
# ============================================================

def validate_dataset():

    print("=" * 60)
    print("TITAN - DATASET VALIDATION")
    print("=" * 60)

    print("Project Root:", PROJECT_ROOT)
    print("Dataset Path:", DATASET_PATH)

    required_files = ["train", "test", "meta"]

    for filename in required_files:

        file_path = DATASET_PATH / filename

        if not file_path.is_file():
            raise FileNotFoundError(file_path)

        file_size = file_path.stat().st_size

        if file_size == 0:
            raise ValueError(f"Empty file: {file_path}")

        print(
            f"[FOUND] {filename} | "
            f"{file_size / 1024**2:.4f} MiB"
        )

    print("\nDataset file validation successful.")


# ============================================================
# 3. PICKLE DESERIALIZATION
# ============================================================

def load_pickle_file(filename):

    file_path = DATASET_PATH / filename

    # Only load trusted, verified dataset files.
    with file_path.open("rb") as file:

        return pickle.load(file, encoding="latin1")


# ============================================================
# 4. TRAINING AND TEST DATA INSPECTION
# ============================================================

def inspect_dataset(dataset, dataset_name, expected_samples):

    print("\n" + "=" * 60)
    print(f"TITAN - {dataset_name.upper()} DATA INSPECTION")
    print("=" * 60)

    images = dataset["data"]
    fine_labels = np.asarray(dataset["fine_labels"])
    coarse_labels = np.asarray(dataset["coarse_labels"])

    if not isinstance(images, np.ndarray):
        raise TypeError("Expected NumPy image array.")

    if images.shape != (expected_samples, 3072):
        raise ValueError(f"Invalid image shape: {images.shape}")

    if images.dtype != np.uint8:
        raise TypeError(f"Invalid image dtype: {images.dtype}")

    if fine_labels.shape != (expected_samples,):
        raise ValueError("Invalid fine label count.")

    if coarse_labels.shape != (expected_samples,):
        raise ValueError("Invalid coarse label count.")

    if fine_labels.min() < 0 or fine_labels.max() >= 100:
        raise ValueError("Invalid fine label values.")

    if coarse_labels.min() < 0 or coarse_labels.max() >= 20:
        raise ValueError("Invalid coarse label values.")

    print("Dictionary Keys:", list(dataset.keys()))
    print("Image Shape:", images.shape)
    print("Data Type:", images.dtype)
    print("Total Images:", len(images))
    print("Total Elements:", images.size)
    print("Minimum Pixel Value:", images.min())
    print("Maximum Pixel Value:", images.max())

    print(
        f"Image Array Memory: "
        f"{images.nbytes / 1024**2:.4f} MiB"
    )

    print("Unique Fine Classes:", len(np.unique(fine_labels)))
    print("Unique Coarse Classes:", len(np.unique(coarse_labels)))

    print(f"\n{dataset_name} dataset validation successful.")


# ============================================================
# 5. METADATA AND CLASS MAPPING
# ============================================================

def inspect_metadata(metadata):

    print("\n" + "=" * 60)
    print("TITAN - CLASS METADATA")
    print("=" * 60)

    fine_names = metadata["fine_label_names"]
    coarse_names = metadata["coarse_label_names"]

    if len(fine_names) != 100:
        raise ValueError("Expected 100 fine classes.")

    if len(coarse_names) != 20:
        raise ValueError("Expected 20 coarse classes.")

    print("Total Fine Classes:", len(fine_names))
    print("Total Coarse Classes:", len(coarse_names))

    print("\nFirst 10 Fine Classes:")

    for index, name in enumerate(fine_names[:10]):
        print(f"{index}: {name}")

    print("\nCoarse Classes:")

    for index, name in enumerate(coarse_names):
        print(f"{index}: {name}")

    return fine_names, coarse_names


# ============================================================
# 6. RGB IMAGE RECONSTRUCTION
# ============================================================

def reconstruct_image(flattened_image):

    if flattened_image.shape != (3072,):
        raise ValueError("Expected 3072 image values.")

    # Channel-first format: (3, 32, 32)
    image_chw = flattened_image.reshape(3, 32, 32)

    # Channel-last format: (32, 32, 3)
    image_hwc = image_chw.transpose(1, 2, 0)

    return np.ascontiguousarray(image_hwc)


# ============================================================
# 7. SINGLE IMAGE VISUALIZATION
# ============================================================

def save_sample_image(dataset, fine_names, coarse_names):

    print("\n" + "=" * 60)
    print("TITAN - RGB IMAGE RECONSTRUCTION")
    print("=" * 60)

    index = 0

    flattened_image = dataset["data"][index]

    fine_label = dataset["fine_labels"][index]
    coarse_label = dataset["coarse_labels"][index]

    image_array = reconstruct_image(flattened_image)

    print("Original Shape:", flattened_image.shape)
    print("CHW Shape:", (3, 32, 32))
    print("Reconstructed HWC Shape:", image_array.shape)

    print("Fine Label ID:", fine_label)
    print("Fine Class:", fine_names[fine_label])

    print("Coarse Label ID:", coarse_label)
    print("Coarse Class:", coarse_names[coarse_label])

    image = Image.fromarray(image_array)

    OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

    original_path = OUTPUT_PATH / "sample_original.png"
    enlarged_path = OUTPUT_PATH / "sample_enlarged.png"

    image.save(original_path)

    enlarged_image = image.resize(
        (320, 320),
        Image.Resampling.NEAREST
    )

    enlarged_image.save(enlarged_path)

    print("\nOriginal Image Saved:", original_path)
    print("Enlarged Image Saved:", enlarged_path)


# ============================================================
# 8. DATASET IMAGE GALLERY
# ============================================================

def create_image_gallery(dataset, fine_names):

    print("\n" + "=" * 60)
    print("TITAN - DATASET IMAGE GALLERY")
    print("=" * 60)

    rows = 4
    columns = 5

    image_size = 128
    cell_width = 160
    cell_height = 160

    gallery = Image.new(
        "RGB",
        (columns * cell_width, rows * cell_height),
        color=(20, 24, 32)
    )

    draw = ImageDraw.Draw(gallery)

    rng = np.random.default_rng(42)

    indices = rng.choice(
        len(dataset["data"]),
        size=rows * columns,
        replace=False
    )

    for position, index in enumerate(indices):

        image_array = reconstruct_image(
            dataset["data"][index]
        )

        label_id = dataset["fine_labels"][index]
        class_name = fine_names[label_id]

        image = Image.fromarray(image_array)

        image = image.resize(
            (image_size, image_size),
            Image.Resampling.NEAREST
        )

        row = position // columns
        column = position % columns

        x = column * cell_width + 16
        y = row * cell_height + 8

        gallery.paste(image, (x, y))

        draw.text(
            (x + image_size // 2, y + image_size + 10),
            class_name,
            fill=(255, 255, 255),
            anchor="mt"
        )

    OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

    gallery_path = OUTPUT_PATH / "cifar100_gallery.png"

    gallery.save(gallery_path)

    print("Gallery Images:", len(indices))
    print("Gallery Dimensions:", gallery.size)
    print("Gallery Saved:", gallery_path)


# ============================================================
# 9. MAIN EXECUTION PIPELINE
# ============================================================

def main():

    validate_dataset()

    train_data = load_pickle_file("train")
    test_data = load_pickle_file("test")
    metadata = load_pickle_file("meta")

    inspect_dataset(train_data, "Training", 50000)
    inspect_dataset(test_data, "Testing", 10000)

    fine_names, coarse_names = inspect_metadata(metadata)

    save_sample_image(
        train_data,
        fine_names,
        coarse_names
    )

    create_image_gallery(
        train_data,
        fine_names
    )

    print("\n" + "=" * 60)
    print("TITAN - DATASET INSPECTION COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()
