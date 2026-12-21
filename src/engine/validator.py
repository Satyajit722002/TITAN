import csv
import json
import sys
import time
from pathlib import Path
from datetime import datetime, timezone

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]

for directory in (
    PROJECT_ROOT / "src" / "metrics",
    PROJECT_ROOT / "src" / "losses",
):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from classification_metrics import ClassificationMetrics
from classification_loss import build_loss


class ValidationEngine:
    def __init__(
        self,
        model,
        config,
        progress_interval=20,
        precision="fp32",
    ):
        self.model = model
        self.config = config
        self.device = torch.device(config.device)
        self.precision = precision
        self.progress_interval = progress_interval

        if precision not in ("fp32", "amp"):
            raise ValueError("Unsupported validation precision.")

        self.use_amp = precision == "amp"

        if self.use_amp and self.device.type != "cuda":
            raise ValueError("AMP validation requires CUDA.")

        if type(progress_interval) is not int or progress_interval < 0:
            raise ValueError("Invalid progress interval.")

        if next(model.parameters()).device != self.device:
            raise ValueError("Model and device mismatch.")

        self.criterion = build_loss(
            config,
            training=False,
        )

    def synchronize(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def prepare_batch(self, batch):
        images = batch["image"].to(
            self.device,
            non_blocking=self.config.pin_memory,
        )

        images = images.contiguous(memory_format=(
            torch.channels_last if self.config.memory_layout == "channels_last"
            else torch.contiguous_format
        ))

        targets = batch["label"].to(
            self.device,
            non_blocking=self.config.pin_memory,
        )

        expected_shape = (
            3,
            self.config.image_size,
            self.config.image_size,
        )

        if images.ndim != 4:
            raise ValueError("Expected NCHW images.")

        if tuple(images.shape[1:]) != expected_shape:
            raise ValueError("Incorrect image dimensions.")

        if targets.ndim != 1:
            raise ValueError("Expected one-dimensional targets.")

        if targets.dtype != torch.long:
            raise ValueError("Targets must use torch.long.")

        if images.shape[0] != targets.numel():
            raise ValueError("Batch size mismatch.")

        if targets.numel() == 0:
            raise ValueError("Empty validation batch.")

        return images, targets

    def get_gpu_memory(self):
        if self.device.type != "cuda":
            return None

        mib = 1024 ** 2

        free, total = torch.cuda.mem_get_info(self.device)

        return {
            "allocated_mib":
                torch.cuda.memory_allocated(self.device) / mib,
            "reserved_mib":
                torch.cuda.memory_reserved(self.device) / mib,
            "peak_allocated_mib":
                torch.cuda.max_memory_allocated(self.device) / mib,
            "peak_reserved_mib":
                torch.cuda.max_memory_reserved(self.device) / mib,
            "device_free_mib": free / mib,
            "device_total_mib": total / mib,
        }

    def print_progress(
        self,
        epoch,
        batch_index,
        total_batches,
        metrics,
        elapsed,
    ):
        samples = metrics.total_samples

        loss = metrics.loss_sum.item() / samples

        accuracy = (
            metrics.correct[1].item() / samples * 100
        )

        throughput = samples / max(elapsed, 1e-9)

        print(
            f"Validation {epoch:03d} | "
            f"Batch {batch_index:04d}/{total_batches:04d} | "
            f"Loss {loss:.4f} | "
            f"Top-1 {accuracy:.2f}% | "
            f"{throughput:.2f} img/s",
            flush=True,
        )

    @torch.inference_mode()
    def validate_epoch(
        self,
        validation_loader,
        epoch,
        batch_callback=None,
        include_confusion_matrix=True,
    ):
        total_batches = len(validation_loader)

        if total_batches == 0:
            raise ValueError("Validation DataLoader is empty.")

        # Preserve the original training/evaluation state
        # of every module, including mixed module states.
        original_modes = [
            (module, module.training)
            for module in self.model.modules()
        ]

        metrics = ClassificationMetrics(
            num_classes=self.config.num_classes,
            device=self.device,
        )

        self.synchronize()

        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

        start_time = time.perf_counter()

        try:
            self.model.eval()

            for batch_index, batch in enumerate(
                validation_loader,
                start=1,
            ):
                images, targets = self.prepare_batch(batch)

                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.float16,
                    enabled=self.use_amp,
                ):
                    logits = self.model(images)
                    loss = self.criterion(logits, targets)

                if not torch.isfinite(loss).item():
                    raise FloatingPointError(
                        "Non-finite validation loss."
                    )

                metrics.update(
                    logits,
                    targets,
                    loss,
                )

                should_print = (
                    self.progress_interval > 0
                    and (
                        batch_index % self.progress_interval == 0
                        or batch_index == total_batches
                    )
                )

                if should_print:
                    self.synchronize()

                    self.print_progress(
                        epoch,
                        batch_index,
                        total_batches,
                        metrics,
                        time.perf_counter() - start_time,
                    )

                if batch_callback is not None:
                    batch_callback(
                        epoch=epoch,
                        batch_index=batch_index,
                        total_batches=total_batches,
                        engine=self,
                    )

                del images, targets, logits, loss

        finally:
            for module, training_mode in original_modes:
                module.training = training_mode

        self.synchronize()

        elapsed = time.perf_counter() - start_time

        if metrics.total_batches != total_batches:
            raise RuntimeError("Validation batch count mismatch.")

        result = metrics.compute(
            include_confusion_matrix=include_confusion_matrix
        )

        result.update({
            "epoch": epoch,
            "model_name": self.config.model_name,
            "phase": "validation",
            "precision": self.precision,
            "device": str(self.device),
            "label_smoothing": 0.0,
            "elapsed_seconds": elapsed,
            "images_per_second":
                metrics.total_samples / max(elapsed, 1e-9),
            "mean_batch_time_ms":
                elapsed / total_batches * 1000,
            "gpu_memory": self.get_gpu_memory(),
        })

        return result


def print_validation_summary(result):
    print("\n" + "=" * 70)
    print("TITAN - VALIDATION EPOCH SUMMARY")
    print("=" * 70)

    print("Model:", result["model_name"])
    print("Epoch:", result["epoch"])
    print("Precision:", result["precision"])
    print("Samples:", result["total_samples"])
    print("Batches:", result["total_batches"])

    print(f"Validation Loss: {result['mean_loss']:.6f}")
    print(f"Top-1 Accuracy: {result['top1_accuracy']:.2f}%")
    print(f"Top-5 Accuracy: {result['top5_accuracy']:.2f}%")

    print(f"Macro Precision: {result['macro_precision']:.6f}")
    print(f"Macro Recall: {result['macro_recall']:.6f}")
    print(f"Macro F1: {result['macro_f1']:.6f}")
    print(f"Weighted F1: {result['weighted_f1']:.6f}")

    print(
        f"Validation Throughput: "
        f"{result['images_per_second']:.2f} images/s"
    )

    print(
        f"Validation Duration: "
        f"{result['elapsed_seconds']:.3f} seconds"
    )

    memory = result["gpu_memory"]

    if memory is not None:
        print(
            f"Peak Allocated VRAM: "
            f"{memory['peak_allocated_mib']:.2f} MiB"
        )

        print(
            f"Peak Reserved VRAM: "
            f"{memory['peak_reserved_mib']:.2f} MiB"
        )


def export_validation_report(
    result,
    output_dir=None,
    class_names=None,
):
    if output_dir is None:
        output_dir = (
            PROJECT_ROOT / "outputs" / "training" / "validation"
        )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    num_classes = len(result["per_class"])

    if class_names is None:
        class_names = [
            f"class_{index}"
            for index in range(num_classes)
        ]

    if len(class_names) != num_classes:
        raise ValueError("Incorrect class name count.")

    if "confusion_matrix" not in result:
        raise ValueError("Confusion matrix required for export.")

    timestamp = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S_%fZ"
    )

    prefix = (
        f"{result['model_name']}_"
        f"epoch_{result['epoch']:03d}_"
        f"{timestamp}"
    )

    json_path = output_dir / f"{prefix}.json"

    class_csv_path = (
        output_dir / f"{prefix}_class_metrics.csv"
    )

    matrix_csv_path = (
        output_dir / f"{prefix}_confusion_matrix.csv"
    )

    report = dict(result)
    report["class_names"] = list(class_names)

    with json_path.open("w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=4,
            allow_nan=False,
        )

    with class_csv_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        fieldnames = [
            "class_name",
            *result["per_class"][0].keys(),
        ]

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()

        for row in result["per_class"]:
            writer.writerow({
                "class_name":
                    class_names[row["class_index"]],
                **row,
            })

    with matrix_csv_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.writer(file)

        writer.writerow([
            "actual/predicted",
            *class_names,
        ])

        for index, row in enumerate(
            result["confusion_matrix"]
        ):
            writer.writerow([
                class_names[index],
                *row,
            ])

    return {
        "json": str(json_path),
        "class_metrics_csv": str(class_csv_path),
        "confusion_matrix_csv": str(matrix_csv_path),
    }
