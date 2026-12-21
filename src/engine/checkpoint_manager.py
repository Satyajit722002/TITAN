import math
import os
import random
import shutil
import tempfile
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import torch


CHECKPOINT_VERSION = 1


def capture_rng_state():
    numpy_state = np.random.get_state()

    return {
        "python": random.getstate(),
        "numpy": {
            "algorithm": numpy_state[0],
            "keys": numpy_state[1].tolist(),
            "position": numpy_state[2],
            "has_gauss": numpy_state[3],
            "cached_gaussian": numpy_state[4],
        },
        "torch": torch.get_rng_state(),
        "cuda": (
            torch.cuda.get_rng_state_all()
            if torch.cuda.is_available()
            else None
        ),
    }


def restore_rng_state(state):
    random.setstate(state["python"])

    numpy_state = state["numpy"]

    np.random.set_state((
        numpy_state["algorithm"],
        np.asarray(
            numpy_state["keys"],
            dtype=np.uint32,
        ),
        numpy_state["position"],
        numpy_state["has_gauss"],
        numpy_state["cached_gaussian"],
    ))

    torch.set_rng_state(state["torch"].cpu())

    if state["cuda"] is not None:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA RNG state requires CUDA.")

        if len(state["cuda"]) != torch.cuda.device_count():
            raise RuntimeError("CUDA device count mismatch.")

        torch.cuda.set_rng_state_all([
            value.cpu()
            for value in state["cuda"]
        ])


def atomic_torch_save(payload, destination):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)

    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.stem}_",
        suffix=".tmp",
        dir=destination.parent,
    )

    temporary_path = Path(temporary_name)

    try:
        with os.fdopen(descriptor, "wb") as file:
            torch.save(payload, file)
            file.flush()
            os.fsync(file.fileno())

        os.replace(temporary_path, destination)

    finally:
        temporary_path.unlink(missing_ok=True)

    return destination


def atomic_copy(source, destination):
    source = Path(source)
    destination = Path(destination)

    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.stem}_",
        suffix=".tmp",
        dir=destination.parent,
    )

    os.close(descriptor)
    temporary_path = Path(temporary_name)

    try:
        shutil.copyfile(source, temporary_path)

        with temporary_path.open("rb+") as file:
            os.fsync(file.fileno())

        os.replace(temporary_path, destination)

    finally:
        temporary_path.unlink(missing_ok=True)

    return destination


class CheckpointManager:
    def __init__(
        self,
        config,
        output_dir=None,
        keep_last=3,
    ):
        if type(keep_last) is not int or keep_last < 0:
            raise ValueError("Invalid checkpoint retention count.")

        self.config = config
        self.keep_last = keep_last

        if output_dir is None:
            experiment_name = config.experiment_name

            if (
                not experiment_name
                or Path(experiment_name).name != experiment_name
                or experiment_name in (".", "..")
            ):
                raise ValueError("Invalid experiment name.")

            output_dir = (
                config.checkpoint_path / experiment_name
            )

        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.latest_path = self.output_dir / "latest.pt"
        self.best_path = self.output_dir / "best.pt"

        self.best_accuracy = None
        self.best_epoch = None
        self.last_saved_epoch = 0

    def build_payload(
        self,
        epoch,
        model,
        optimizer,
        scheduler,
        engine,
        train_result,
        validation_result,
        history,
        train_loader=None,
    ):
        generator = (
            getattr(train_loader, "generator", None)
            if train_loader is not None
            else None
        )

        return {
            "checkpoint_version": CHECKPOINT_VERSION,
            "created_at": datetime.now(
                timezone.utc
            ).isoformat(),

            "epoch": epoch,
            "model_name": self.config.model_name,
            "config": self.config.to_dict(),

            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "engine_state_dict": engine.state_dict(),

            "rng_state": capture_rng_state(),

            "dataloader_generator_state": (
                generator.get_state()
                if generator is not None
                else None
            ),

            "best_accuracy": self.best_accuracy,
            "best_epoch": self.best_epoch,

            "train_result": train_result,
            "validation_result": validation_result,
            "history": history,
        }

    def save(
        self,
        epoch,
        model,
        optimizer,
        scheduler,
        engine,
        train_result,
        validation_result,
        history=None,
        train_loader=None,
    ):
        if type(epoch) is not int or epoch <= 0:
            raise ValueError("Invalid checkpoint epoch.")

        if epoch <= self.last_saved_epoch:
            raise ValueError("Checkpoint epochs must increase.")

        if epoch != engine.completed_epochs:
            raise RuntimeError("Engine epoch mismatch.")

        if engine.global_step != scheduler.completed_updates:
            raise RuntimeError("Scheduler step mismatch.")

        if any(
            parameter.grad is not None
            for parameter in model.parameters()
        ):
            raise RuntimeError(
                "Checkpoint requires cleared gradients."
            )

        if train_result["epoch"] != epoch:
            raise ValueError("Training result epoch mismatch.")

        if validation_result["epoch"] != epoch:
            raise ValueError("Validation result epoch mismatch.")

        accuracy = float(
            validation_result["top1_accuracy"]
        )

        if not math.isfinite(accuracy) or not 0 <= accuracy <= 100:
            raise ValueError("Invalid validation accuracy.")

        previous_best = (
            self.best_accuracy,
            self.best_epoch,
        )

        is_best = (
            self.best_accuracy is None
            or accuracy > self.best_accuracy
        )

        if is_best:
            self.best_accuracy = accuracy
            self.best_epoch = epoch

        if history is None:
            history = []

        try:
            payload = self.build_payload(
                epoch,
                model,
                optimizer,
                scheduler,
                engine,
                train_result,
                validation_result,
                history,
                train_loader,
            )

            atomic_torch_save(
                payload,
                self.latest_path,
            )

        except Exception:
            (
                self.best_accuracy,
                self.best_epoch,
            ) = previous_best

            raise

        self.last_saved_epoch = epoch

        if is_best:
            atomic_copy(
                self.latest_path,
                self.best_path,
            )

        periodic_path = None

        if (
            self.keep_last > 0
            and epoch % self.config.checkpoint_interval == 0
        ):
            periodic_path = self.output_dir / (
                f"epoch_{epoch:04d}.pt"
            )

            atomic_copy(
                self.latest_path,
                periodic_path,
            )

            self.prune_checkpoints()

        result = {
            "epoch": epoch,
            "latest_path": str(self.latest_path),
            "best_path": (
                str(self.best_path)
                if self.best_path.exists()
                else None
            ),
            "periodic_path": (
                str(periodic_path)
                if periodic_path is not None
                else None
            ),
            "is_best": is_best,
            "best_accuracy": self.best_accuracy,
            "best_epoch": self.best_epoch,
            "checkpoint_size_mib": (
                self.latest_path.stat().st_size / 1024**2
            ),
        }

        print(
            f"[CHECKPOINT] Epoch {epoch} saved | "
            f"Best accuracy: {self.best_accuracy:.2f}% | "
            f"Size: {result['checkpoint_size_mib']:.2f} MiB",
            flush=True,
        )

        return result

    def prune_checkpoints(self):
        checkpoints = []

        for path in self.output_dir.glob("epoch_*.pt"):
            suffix = path.stem.removeprefix("epoch_")

            if suffix.isdigit():
                checkpoints.append((int(suffix), path))

        checkpoints.sort(
            key=lambda item: item[0],
            reverse=True,
        )

        for _, path in checkpoints[self.keep_last:]:
            path.unlink()

    def resolve_checkpoint(self, checkpoint="latest"):
        if checkpoint == "latest":
            path = self.latest_path
        elif checkpoint == "best":
            path = self.best_path
        else:
            path = Path(checkpoint)

        if not path.is_file():
            raise FileNotFoundError(
                f"Checkpoint not found: {path}"
            )

        return path

    def read_checkpoint(self, checkpoint="latest"):
        path = self.resolve_checkpoint(checkpoint)

        # Load onto CPU first to avoid unnecessary GPU
        # memory pressure during checkpoint recovery.
        payload = torch.load(
            path,
            map_location="cpu",
            weights_only=True,
        )

        if payload.get("checkpoint_version") != CHECKPOINT_VERSION:
            raise ValueError("Unsupported checkpoint version.")

        if payload.get("model_name") != self.config.model_name:
            raise ValueError("Checkpoint architecture mismatch.")

        return payload

    def validate_resume_config(self, saved_config):
        saved_config = {"optimizer_implementation": "standard", "memory_layout": "contiguous", **saved_config}
        current_config = self.config.to_dict()

        # Output locations may change when recovering.
        ignored_fields = {
            "checkpoint_dir",
            "log_dir",
            "output_dir",
        }

        differences = {}

        for key, current_value in current_config.items():
            if key in ignored_fields:
                continue

            saved_value = saved_config.get(key)

            if saved_value != current_value:
                differences[key] = {
                    "saved": saved_value,
                    "current": current_value,
                }

        if differences:
            raise ValueError(
                f"Incompatible resume configuration: "
                f"{differences}"
            )

    def restore(
        self,
        model,
        optimizer,
        scheduler,
        engine,
        checkpoint="latest",
        train_loader=None,
        restore_random_state=True,
    ):
        payload = self.read_checkpoint(checkpoint)

        self.validate_resume_config(payload["config"])

        if payload["epoch"] != (
            payload["engine_state_dict"]["completed_epochs"]
        ):
            raise RuntimeError("Invalid checkpoint epoch state.")

        if (
            payload["engine_state_dict"]["global_step"]
            != payload["scheduler_state_dict"]["completed_updates"]
        ):
            raise RuntimeError("Invalid checkpoint step state.")

        generator_state = payload[
            "dataloader_generator_state"
        ]

        generator = (
            getattr(train_loader, "generator", None)
            if train_loader is not None
            else None
        )

        if (
            restore_random_state
            and generator_state is not None
            and generator is None
        ):
            raise ValueError(
                "Saved DataLoader generator state requires "
                "a compatible training DataLoader."
            )

        model.load_state_dict(
            payload["model_state_dict"],
            strict=True,
        )

        optimizer.load_state_dict(
            payload["optimizer_state_dict"]
        )

        scheduler.load_state_dict(
            payload["scheduler_state_dict"]
        )

        engine.load_state_dict(
            payload["engine_state_dict"]
        )

        optimizer.zero_grad(set_to_none=True)

        self.best_accuracy = payload["best_accuracy"]
        self.best_epoch = payload["best_epoch"]
        self.last_saved_epoch = payload["epoch"]

        if restore_random_state:
            if generator_state is not None:
                generator.set_state(
                    generator_state.cpu()
                )

            restore_rng_state(payload["rng_state"])

        result = {
            "restored_epoch": payload["epoch"],
            "next_epoch": payload["epoch"] + 1,
            "global_step": engine.global_step,
            "best_accuracy": self.best_accuracy,
            "best_epoch": self.best_epoch,
            "history": payload["history"],
            "train_result": payload["train_result"],
            "validation_result": payload["validation_result"],
        }

        print(
            f"[RECOVERY] Restored epoch "
            f"{result['restored_epoch']} | "
            f"Next epoch: {result['next_epoch']} | "
            f"Global step: {result['global_step']}",
            flush=True,
        )

        return result

    def load_model_weights(
        self,
        model,
        checkpoint="best",
    ):
        payload = self.read_checkpoint(checkpoint)

        model.load_state_dict(
            payload["model_state_dict"],
            strict=True,
        )

        model.eval()

        return {
            "epoch": payload["epoch"],
            "best_accuracy": payload["best_accuracy"],
            "best_epoch": payload["best_epoch"],
            "model_name": payload["model_name"],
        }

    def storage_summary(self):
        files = sorted(self.output_dir.glob("*.pt"))

        entries = [
            {
                "filename": path.name,
                "size_mib": path.stat().st_size / 1024**2,
            }
            for path in files
        ]

        return {
            "directory": str(self.output_dir),
            "checkpoint_count": len(entries),
            "total_size_mib": sum(
                entry["size_mib"]
                for entry in entries
            ),
            "files": entries,
        }
