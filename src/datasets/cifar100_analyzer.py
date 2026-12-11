
# ============================================================
# PROJECT TITAN
# CIFAR-100 Statistical Analysis Engine
# Phase 4.6 - Dataset Statistics and Stratified Splitting
# ============================================================

import csv
import json
import numpy as np

from cifar100_inspector import (
    PROJECT_ROOT,
    load_pickle_file,
    validate_dataset,
    inspect_dataset
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

OUTPUT_PATH = PROJECT_ROOT / "outputs" / "datasets"

RANDOM_SEED = 42
NUM_FINE_CLASSES = 100
NUM_COARSE_CLASSES = 20
VALIDATION_RATIO = 0.10


# ============================================================
# 2. CLASS DISTRIBUTION ANALYSIS
# ============================================================

def analyze_class_distribution(
    dataset,
    dataset_name,
    fine_names,
    expected_per_class
):

    print("\n" + "=" * 60)
    print(f"TITAN - {dataset_name.upper()} CLASS DISTRIBUTION")
    print("=" * 60)

    fine_labels = np.asarray(
        dataset["fine_labels"],
        dtype=np.int64
    )

    coarse_labels = np.asarray(
        dataset["coarse_labels"],
        dtype=np.int64
    )

    fine_counts = np.bincount(
        fine_labels,
        minlength=NUM_FINE_CLASSES
    )

    coarse_counts = np.bincount(
        coarse_labels,
        minlength=NUM_COARSE_CLASSES
    )

    balanced = bool(
        np.all(fine_counts == expected_per_class)
    )

    print("Total Images:", len(fine_labels))
    print("Fine Classes:", np.count_nonzero(fine_counts))
    print("Coarse Classes:", np.count_nonzero(coarse_counts))

    print("Minimum Images Per Class:", fine_counts.min())
    print("Maximum Images Per Class:", fine_counts.max())
    print("Average Images Per Class:", fine_counts.mean())

    print("Dataset Balanced:", balanced)

    if not balanced:
        raise ValueError(
            f"{dataset_name} class distribution is invalid."
        )

    print("\nFirst 10 Fine Classes:")

    for index in range(10):

        print(
            f"{index:02d} | "
            f"{fine_names[index]:25s} | "
            f"{fine_counts[index]} images"
        )

    return fine_counts, coarse_counts


# ============================================================
# 3. FINE-TO-COARSE LABEL VALIDATION
# ============================================================

def validate_label_mapping(train_data, test_data):

    print("\n" + "=" * 60)
    print("TITAN - LABEL MAPPING VALIDATION")
    print("=" * 60)

    mapping = {}

    for dataset in (train_data, test_data):

        fine_labels = dataset["fine_labels"]
        coarse_labels = dataset["coarse_labels"]

        for fine, coarse in zip(
            fine_labels,
            coarse_labels
        ):

            fine = int(fine)
            coarse = int(coarse)

            if fine in mapping:

                if mapping[fine] != coarse:

                    raise ValueError(
                        f"Inconsistent mapping for class {fine}"
                    )

            else:

                mapping[fine] = coarse

    if len(mapping) != NUM_FINE_CLASSES:

        raise ValueError("Incomplete fine class mapping.")

    superclass_counts = np.bincount(
        list(mapping.values()),
        minlength=NUM_COARSE_CLASSES
    )

    if not np.all(superclass_counts == 5):

        raise ValueError(
            "Each superclass must contain five fine classes."
        )

    print("Fine Classes Mapped:", len(mapping))
    print("Coarse Classes:", len(superclass_counts))
    print("Fine Classes Per Superclass:", 5)
    print("Label Mapping Validation: PASSED")

    return mapping


# ============================================================
# 4. STRATIFIED TRAINING-VALIDATION SPLIT
# ============================================================

def create_stratified_split(labels):

    print("\n" + "=" * 60)
    print("TITAN - STRATIFIED DATASET SPLITTING")
    print("=" * 60)

    labels = np.asarray(labels, dtype=np.int64)

    rng = np.random.default_rng(RANDOM_SEED)

    train_indices = []
    validation_indices = []

    for class_id in range(NUM_FINE_CLASSES):

        class_indices = np.flatnonzero(
            labels == class_id
        )

        rng.shuffle(class_indices)

        validation_count = int(
            len(class_indices) * VALIDATION_RATIO
        )

        validation_indices.extend(
            class_indices[:validation_count]
        )

        train_indices.extend(
            class_indices[validation_count:]
        )

    train_indices = np.asarray(
        train_indices,
        dtype=np.int64
    )

    validation_indices = np.asarray(
        validation_indices,
        dtype=np.int64
    )

    rng.shuffle(train_indices)
    rng.shuffle(validation_indices)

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
        np.arange(len(labels))
    ):

        raise ValueError("Incomplete dataset split.")

    train_counts = np.bincount(
        labels[train_indices],
        minlength=NUM_FINE_CLASSES
    )

    validation_counts = np.bincount(
        labels[validation_indices],
        minlength=NUM_FINE_CLASSES
    )

    if not np.all(train_counts == 450):

        raise ValueError("Training split is unbalanced.")

    if not np.all(validation_counts == 50):

        raise ValueError("Validation split is unbalanced.")

    print("Random Seed:", RANDOM_SEED)
    print("Training Samples:", len(train_indices))
    print("Validation Samples:", len(validation_indices))
    print("Training Images Per Class:", train_counts[0])
    print("Validation Images Per Class:", validation_counts[0])
    print("Overlapping Samples:", len(overlap))
    print("Stratified Split Validation: PASSED")

    return train_indices, validation_indices


# ============================================================
# 5. RGB CHANNEL STATISTICS
# ============================================================

def calculate_channel_statistics(
    images,
    train_indices,
    batch_size=1000
):

    print("\n" + "=" * 60)
    print("TITAN - RGB CHANNEL STATISTICS")
    print("=" * 60)

    channel_sum = np.zeros(3, dtype=np.float64)

    channel_squared_sum = np.zeros(
        3,
        dtype=np.float64
    )

    total_pixels = 0

    for start in range(
        0,
        len(train_indices),
        batch_size
    ):

        indices = train_indices[
            start:start + batch_size
        ]

        batch = images[indices]

        batch = batch.reshape(
            -1, 3, 32, 32
        ).astype(np.float64)

        batch /= 255.0

        channel_sum += batch.sum(
            axis=(0, 2, 3)
        )

        channel_squared_sum += np.square(batch).sum(
            axis=(0, 2, 3)
        )

        total_pixels += len(batch) * 32 * 32

    mean = channel_sum / total_pixels

    variance = (
        channel_squared_sum / total_pixels
    ) - np.square(mean)

    std = np.sqrt(
        np.maximum(variance, 0.0)
    )

    if not np.all(np.isfinite(mean)):

        raise ValueError("Invalid channel mean.")

    if not np.all(np.isfinite(std)) or np.any(std <= 0):

        raise ValueError("Invalid channel standard deviation.")

    print("Images Analyzed:", len(train_indices))
    print("Pixels Per Channel:", total_pixels)
    print("Pixel Range: [0, 1]")

    channels = ["Red", "Green", "Blue"]

    print("\nChannel Statistics:")

    for index, channel in enumerate(channels):

        print(
            f"{channel:6s} | "
            f"Mean: {mean[index]:.6f} | "
            f"Std: {std[index]:.6f}"
        )

    return mean, std


# ============================================================
# 6. EXPORT ANALYSIS REPORTS
# ============================================================

def export_reports(
    fine_names,
    coarse_names,
    train_counts,
    test_counts,
    train_coarse_counts,
    test_coarse_counts,
    mapping,
    train_indices,
    validation_indices,
    labels,
    mean,
    std
):

    print("\n" + "=" * 60)
    print("TITAN - EXPORTING DATASET REPORTS")
    print("=" * 60)

    OUTPUT_PATH.mkdir(
        parents=True,
        exist_ok=True
    )

    labels = np.asarray(labels, dtype=np.int64)

    split_train_counts = np.bincount(
        labels[train_indices],
        minlength=NUM_FINE_CLASSES
    )

    split_validation_counts = np.bincount(
        labels[validation_indices],
        minlength=NUM_FINE_CLASSES
    )

    report = {
        "project": "TITAN",
        "dataset": "CIFAR-100",
        "image_shape_chw": [3, 32, 32],
        "image_dtype": "uint8",
        "total_images": 60000,
        "fine_classes": NUM_FINE_CLASSES,
        "coarse_classes": NUM_COARSE_CLASSES,
        "random_seed": RANDOM_SEED,
        "validation_ratio": VALIDATION_RATIO,
        "splits": {
            "train": len(train_indices),
            "validation": len(validation_indices),
            "test": int(test_counts.sum())
        },
        "normalization": {
            "channel_order": ["R", "G", "B"],
            "pixel_scale": "0_to_1",
            "computed_from": "training_subset_only",
            "mean": mean.tolist(),
            "std": std.tolist()
        },
        "fine_to_coarse_mapping": {
            fine_names[index]: coarse_names[mapping[index]]
            for index in range(NUM_FINE_CLASSES)
        }
    }

    json_path = OUTPUT_PATH / "dataset_statistics.json"

    with json_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(report, file, indent=4)

    csv_path = OUTPUT_PATH / "class_distribution.csv"

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "class_id",
            "fine_class",
            "coarse_class",
            "original_train_count",
            "train_count",
            "validation_count",
            "test_count"
        ])

        for index in range(NUM_FINE_CLASSES):

            writer.writerow([
                index,
                fine_names[index],
                coarse_names[mapping[index]],
                int(train_counts[index]),
                int(split_train_counts[index]),
                int(split_validation_counts[index]),
                int(test_counts[index])
            ])

    coarse_csv_path = (
        OUTPUT_PATH / "coarse_class_distribution.csv"
    )

    with coarse_csv_path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "class_id",
            "coarse_class",
            "original_train_count",
            "test_count"
        ])

        for index in range(NUM_COARSE_CLASSES):

            writer.writerow([
                index,
                coarse_names[index],
                int(train_coarse_counts[index]),
                int(test_coarse_counts[index])
            ])

    split_path = OUTPUT_PATH / "dataset_splits.npz"

    np.savez_compressed(
        split_path,
        train_indices=train_indices,
        validation_indices=validation_indices
    )

    print("Statistics Report:", json_path)
    print("Fine Class Distribution:", csv_path)
    print("Coarse Class Distribution:", coarse_csv_path)
    print("Dataset Split Indices:", split_path)

    print("\nAll reports exported successfully.")


# ============================================================
# 7. MAIN EXECUTION PIPELINE
# ============================================================

def main():

    validate_dataset()

    train_data = load_pickle_file("train")
    test_data = load_pickle_file("test")
    metadata = load_pickle_file("meta")

    inspect_dataset(train_data, "Training", 50000)
    inspect_dataset(test_data, "Testing", 10000)

    fine_names = metadata["fine_label_names"]
    coarse_names = metadata["coarse_label_names"]

    train_counts, train_coarse_counts = (
        analyze_class_distribution(
            train_data,
            "Training",
            fine_names,
            expected_per_class=500
        )
    )

    test_counts, test_coarse_counts = (
        analyze_class_distribution(
            test_data,
            "Testing",
            fine_names,
            expected_per_class=100
        )
    )

    mapping = validate_label_mapping(
        train_data,
        test_data
    )

    train_indices, validation_indices = (
        create_stratified_split(
            train_data["fine_labels"]
        )
    )

    mean, std = calculate_channel_statistics(
        train_data["data"],
        train_indices
    )

    export_reports(
        fine_names,
        coarse_names,
        train_counts,
        test_counts,
        train_coarse_counts,
        test_coarse_counts,
        mapping,
        train_indices,
        validation_indices,
        train_data["fine_labels"],
        mean,
        std
    )

    print("\n" + "=" * 60)
    print("TITAN - DATASET STATISTICAL ANALYSIS COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()
