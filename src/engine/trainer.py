import math
import sys
import time
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]

for directory in (
    PROJECT_ROOT / "src" / "losses",
    PROJECT_ROOT / "src" / "metrics",
    PROJECT_ROOT / "src" / "optimizers",
):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from classification_metrics import ClassificationMetrics
from optimizer import clip_gradients


class TrainingEngine:
    def __init__(
        self,
        model,
        optimizer,
        scheduler,
        criterion,
        config,
        progress_interval=20,
    ):
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.criterion = criterion
        self.config = config
        self.device = torch.device(config.device)

        self.use_amp = config.precision == "amp"
        self.accumulation_steps = config.accumulation_steps
        self.progress_interval = progress_interval

        if self.use_amp and self.device.type != "cuda":
            raise ValueError("AMP requires CUDA.")

        if type(progress_interval) is not int or progress_interval < 0:
            raise ValueError("Invalid progress interval.")

        if next(model.parameters()).device != self.device:
            raise ValueError(
                "Model and configuration device mismatch."
            )

        # Conservative AMP scaling for Quadro T1000.
        self.scaler = torch.amp.GradScaler(
            "cuda",
            init_scale=128.0,
            growth_factor=2.0,
            backoff_factor=0.5,
            growth_interval=2000,
            enabled=self.use_amp,
        )

        self.global_step = scheduler.completed_updates
        self.total_skipped_updates = 0
        self.completed_epochs = 0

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

        if images.ndim != 4:
            raise ValueError("Expected NCHW images.")

        if tuple(images.shape[1:]) != (
            3,
            self.config.image_size,
            self.config.image_size,
        ):
            raise ValueError("Incorrect image dimensions.")

        if targets.ndim != 1:
            raise ValueError("Expected one-dimensional targets.")

        if targets.dtype != torch.long:
            raise ValueError("Targets must use torch.long.")

        if images.shape[0] != targets.shape[0]:
            raise ValueError("Batch size mismatch.")

        if targets.numel() == 0:
            raise ValueError("Empty batch.")

        return images, targets

    def forward_batch(self, images, targets):
        with torch.autocast(
            device_type=self.device.type,
            dtype=torch.float16,
            enabled=self.use_amp,
        ):
            logits = self.model(images)
            loss = self.criterion(logits, targets)

        if not torch.isfinite(loss).item():
            raise FloatingPointError(
                "Non-finite training loss."
            )

        return logits, loss

    def backward_batch(self, loss, batch_size):
        # Accumulate sample-weighted gradients.
        summed_loss = loss * batch_size

        self.scaler.scale(summed_loss).backward()

    def optimizer_update(self, accumulated_samples):
        if accumulated_samples <= 0:
            raise ValueError("No accumulated samples.")

        if (
            self.scheduler.completed_updates
            >= self.scheduler.total_updates
        ):
            raise RuntimeError(
                "Optimizer update budget exhausted."
            )

        lr_used = self.scheduler.get_last_lr()[0]

        # Unscale before normalization and clipping.
        self.scaler.unscale_(self.optimizer)

        parameters = [
            p for p in self.model.parameters()
            if p.requires_grad and p.grad is not None
        ]

        if not parameters:
            raise RuntimeError("No gradients available.")

        # Normalize using the actual accumulated sample count.
        with torch.no_grad():
            for parameter in parameters:
                parameter.grad.div_(accumulated_samples)

        if self.use_amp:
            gradient_norm = torch.nn.utils.clip_grad_norm_(
                parameters,
                max_norm=self.config.gradient_clip_norm,
                error_if_nonfinite=False,
                foreach=False,
            )

            norm_value = gradient_norm.item()
            previous_scale = self.scaler.get_scale()

            if math.isfinite(norm_value):
                self.scaler.step(self.optimizer)
                self.scaler.update()

                skipped = (
                    self.scaler.get_scale() < previous_scale
                )

            else:
                # Prevent invalid parameter updates.
                self.scaler.update(
                    new_scale=previous_scale * 0.5
                )

                skipped = True

        else:
            gradient_norm = clip_gradients(
                self.model,
                self.config.gradient_clip_norm,
            )

            norm_value = gradient_norm.item()

            self.optimizer.step()
            skipped = False

        if skipped:
            self.total_skipped_updates += 1

            if self.use_amp:
                print(
                    f"[AMP WARNING] Optimizer update skipped | "
                    f"Gradient norm: {norm_value} | "
                    f"Previous scale: {previous_scale} | "
                    f"Current scale: {self.scaler.get_scale()}",
                    flush=True,
                )

        else:
            self.scheduler.step()
            self.global_step += 1

        self.optimizer.zero_grad(set_to_none=True)

        return {
            "skipped": skipped,
            "gradient_norm": (
                norm_value
                if math.isfinite(norm_value)
                else None
            ),
            "learning_rate_used": lr_used,
            "next_learning_rate":
                self.scheduler.get_last_lr()[0],
            "accumulated_samples": accumulated_samples,
        }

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

        mean_loss = metrics.loss_sum.item() / samples

        accuracy = (
            metrics.correct[1].item() / samples * 100
        )

        throughput = samples / max(elapsed, 1e-9)

        lr = self.scheduler.get_last_lr()[0]

        print(
            f"Epoch {epoch:03d} | "
            f"Batch {batch_index:04d}/{total_batches:04d} | "
            f"Loss {mean_loss:.4f} | "
            f"Top-1 {accuracy:.2f}% | "
            f"LR {lr:.8f} | "
            f"{throughput:.2f} img/s",
            flush=True,
        )

    def train_epoch(
        self,
        train_loader,
        epoch,
        batch_callback=None,
    ):
        total_batches = len(train_loader)

        if total_batches == 0:
            raise ValueError("Training DataLoader is empty.")

        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)

        metrics = ClassificationMetrics(
            num_classes=self.config.num_classes,
            device=self.device,
        )

        accumulated_samples = 0
        accumulated_batches = 0

        successful_updates = 0
        skipped_updates = 0

        gradient_norms = []
        update_sample_counts = []

        initial_lr = self.scheduler.get_last_lr()[0]

        self.synchronize()

        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

        start_time = time.perf_counter()

        try:
            for batch_index, batch in enumerate(
                train_loader,
                start=1,
            ):
                images, targets = self.prepare_batch(batch)

                batch_size = targets.numel()

                logits, loss = self.forward_batch(
                    images,
                    targets,
                )

                self.backward_batch(
                    loss,
                    batch_size,
                )

                metrics.update(
                    logits,
                    targets,
                    loss,
                )

                accumulated_samples += batch_size
                accumulated_batches += 1

                should_update = (
                    accumulated_batches >= self.accumulation_steps
                    or batch_index == total_batches
                )

                if should_update:
                    update = self.optimizer_update(
                        accumulated_samples
                    )

                    update_sample_counts.append(
                        accumulated_samples
                    )

                    if update["skipped"]:
                        skipped_updates += 1
                    else:
                        successful_updates += 1

                    if update["gradient_norm"] is not None:
                        gradient_norms.append(
                            update["gradient_norm"]
                        )

                    accumulated_samples = 0
                    accumulated_batches = 0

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
            self.optimizer.zero_grad(set_to_none=True)

        self.synchronize()

        elapsed = time.perf_counter() - start_time

        expected_updates = math.ceil(
            total_batches / self.accumulation_steps
        )

        if (
            successful_updates + skipped_updates
            != expected_updates
        ):
            raise RuntimeError(
                "Optimizer update count mismatch."
            )

        if self.global_step != self.scheduler.completed_updates:
            raise RuntimeError("Scheduler state mismatch.")

        result = metrics.compute(
            include_confusion_matrix=False
        )

        result.update({
            "epoch": epoch,
            "model_name": self.config.model_name,
            "precision": self.config.precision,
            "device": str(self.device),

            "elapsed_seconds": elapsed,

            "images_per_second":
                metrics.total_samples / max(elapsed, 1e-9),

            "mean_batch_time_ms":
                elapsed / total_batches * 1000,

            "physical_batch_size":
                self.config.batch_size,

            "accumulation_steps":
                self.accumulation_steps,

            "effective_batch_size":
                self.config.effective_batch_size,

            "successful_updates": successful_updates,
            "skipped_updates": skipped_updates,
            "expected_updates": expected_updates,
            "global_step": self.global_step,

            "update_sample_counts":
                update_sample_counts,

            "mean_gradient_norm": (
                sum(gradient_norms) / len(gradient_norms)
                if gradient_norms
                else None
            ),

            "max_gradient_norm": (
                max(gradient_norms)
                if gradient_norms
                else None
            ),

            "initial_learning_rate": initial_lr,

            "next_learning_rate":
                self.scheduler.get_last_lr()[0],

            "amp_scale": (
                self.scaler.get_scale()
                if self.use_amp
                else None
            ),

            "gpu_memory": self.get_gpu_memory(),
        })

        self.completed_epochs += 1

        return result

    def state_dict(self):
        return {
            "global_step": self.global_step,
            "completed_epochs": self.completed_epochs,
            "total_skipped_updates":
                self.total_skipped_updates,
            "scaler": self.scaler.state_dict(),
        }

    def load_state_dict(self, state):
        for key in (
            "global_step",
            "completed_epochs",
            "total_skipped_updates",
        ):
            if type(state[key]) is not int or state[key] < 0:
                raise ValueError(
                    f"Invalid engine state: {key}"
                )

        if state["global_step"] != self.scheduler.completed_updates:
            raise ValueError(
                "Engine and scheduler state mismatch."
            )

        self.scaler.load_state_dict(state["scaler"])

        self.global_step = state["global_step"]
        self.completed_epochs = state["completed_epochs"]

        self.total_skipped_updates = (
            state["total_skipped_updates"]
        )


def print_epoch_summary(result):
    print("\n" + "=" * 70)
    print("TITAN - TRAINING EPOCH SUMMARY")
    print("=" * 70)

    print("Model:", result["model_name"])
    print("Epoch:", result["epoch"])
    print("Precision:", result["precision"])
    print("Samples:", result["total_samples"])
    print("Batches:", result["total_batches"])

    print(f"Loss: {result['mean_loss']:.6f}")
    print(f"Top-1: {result['top1_accuracy']:.2f}%")
    print(f"Top-5: {result['top5_accuracy']:.2f}%")
    print(f"Macro F1: {result['macro_f1']:.6f}")

    print(
        "Successful Updates:",
        result["successful_updates"],
    )

    print(
        "Skipped Updates:",
        result["skipped_updates"],
    )

    print("Global Step:", result["global_step"])

    print(
        f"Throughput: "
        f"{result['images_per_second']:.2f} images/s"
    )

    print(
        f"Epoch Duration: "
        f"{result['elapsed_seconds']:.3f} seconds"
    )

    print(
        f"Next Learning Rate: "
        f"{result['next_learning_rate']:.10f}"
    )

    if result["amp_scale"] is not None:
        print(
            f"AMP Gradient Scale: "
            f"{result['amp_scale']:.2f}"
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

        print(
            f"Device Free VRAM: "
            f"{memory['device_free_mib']:.2f} MiB"
        )
