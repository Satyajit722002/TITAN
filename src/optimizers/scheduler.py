
import math


def calculate_training_steps(
    batches_per_epoch,
    epochs,
    accumulation_steps=1,
    warmup_epochs=5,
):
    values = (
        batches_per_epoch,
        epochs,
        accumulation_steps,
    )

    if any(type(v) is not int or v <= 0 for v in values):
        raise ValueError("Training counts must be positive integers.")

    if type(warmup_epochs) is not int:
        raise ValueError("Warmup epochs must be an integer.")

    if not 0 <= warmup_epochs < epochs:
        raise ValueError("Invalid warmup epoch count.")

    updates_per_epoch = math.ceil(
        batches_per_epoch / accumulation_steps
    )

    return {
        "batches_per_epoch": batches_per_epoch,
        "accumulation_steps": accumulation_steps,
        "updates_per_epoch": updates_per_epoch,
        "total_updates": updates_per_epoch * epochs,
        "warmup_updates": updates_per_epoch * warmup_epochs,
    }


class WarmupCosineScheduler:
    def __init__(
        self,
        optimizer,
        total_updates,
        warmup_updates=0,
        min_lr=1e-6,
        warmup_start_factor=0.01,
    ):
        if type(total_updates) is not int or total_updates <= 0:
            raise ValueError("Invalid total update count.")

        if type(warmup_updates) is not int:
            raise ValueError("Invalid warmup update count.")

        if not 0 <= warmup_updates < total_updates:
            raise ValueError("Invalid warmup update count.")

        if not math.isfinite(min_lr) or min_lr < 0:
            raise ValueError("Invalid minimum learning rate.")

        if not 0 < warmup_start_factor <= 1:
            raise ValueError("Invalid warmup start factor.")

        self.optimizer = optimizer
        self.total_updates = total_updates
        self.warmup_updates = warmup_updates
        self.min_lr = min_lr
        self.warmup_start_factor = warmup_start_factor

        self.base_lrs = [
            float(group["lr"])
            for group in optimizer.param_groups
        ]

        if any(
            not math.isfinite(lr) or lr <= 0 or lr < min_lr
            for lr in self.base_lrs
        ):
            raise ValueError("Invalid base learning rate.")

        self.completed_updates = 0

        self._apply_learning_rates()

    def calculate_lr(self, base_lr, update_index):
        index = min(
            max(update_index, 0),
            self.total_updates - 1,
        )

        if self.warmup_updates > 0:
            if index < self.warmup_updates:
                progress = (
                    (index + 1) / self.warmup_updates
                )

                factor = (
                    self.warmup_start_factor
                    + (1 - self.warmup_start_factor) * progress
                )

                return base_lr * factor

        decay_index = index - self.warmup_updates

        decay_updates = (
            self.total_updates - self.warmup_updates
        )

        if decay_updates <= 1:
            return self.min_lr

        progress = decay_index / (decay_updates - 1)

        cosine = (
            1 + math.cos(math.pi * progress)
        ) / 2

        return (
            self.min_lr
            + (base_lr - self.min_lr) * cosine
        )

    def _apply_learning_rates(self):
        for group, base_lr in zip(
            self.optimizer.param_groups,
            self.base_lrs,
        ):
            group["lr"] = self.calculate_lr(
                base_lr,
                self.completed_updates,
            )

    def step(self):
        if self.completed_updates >= self.total_updates:
            raise RuntimeError(
                "Training update budget exhausted."
            )

        self.completed_updates += 1

        self._apply_learning_rates()

    def get_last_lr(self):
        return [
            group["lr"]
            for group in self.optimizer.param_groups
        ]

    def state_dict(self):
        return {
            "total_updates": self.total_updates,
            "warmup_updates": self.warmup_updates,
            "min_lr": self.min_lr,
            "warmup_start_factor": self.warmup_start_factor,
            "base_lrs": list(self.base_lrs),
            "completed_updates": self.completed_updates,
        }

    def load_state_dict(self, state):
        current = self.state_dict()

        for key in current:
            if key == "completed_updates":
                continue

            if state[key] != current[key]:
                raise ValueError(
                    f"Incompatible scheduler setting: {key}"
                )

        updates = state["completed_updates"]

        if type(updates) is not int:
            raise ValueError("Invalid restored update count.")

        if not 0 <= updates <= self.total_updates:
            raise ValueError("Invalid restored update count.")

        self.completed_updates = updates

        self._apply_learning_rates()


def build_scheduler(optimizer, config, batches_per_epoch):
    steps = calculate_training_steps(
        batches_per_epoch=batches_per_epoch,
        epochs=config.epochs,
        accumulation_steps=config.accumulation_steps,
        warmup_epochs=config.warmup_epochs,
    )

    scheduler = WarmupCosineScheduler(
        optimizer=optimizer,
        total_updates=steps["total_updates"],
        warmup_updates=steps["warmup_updates"],
        min_lr=config.min_learning_rate,
    )

    return scheduler, steps
