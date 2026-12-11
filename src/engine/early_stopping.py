
import math


class EarlyStopping:
    def __init__(
        self,
        patience=15,
        min_delta=0.0,
        mode="max",
    ):
        if type(patience) is not int or patience <= 0:
            raise ValueError("Invalid patience.")

        if not math.isfinite(min_delta) or min_delta < 0:
            raise ValueError("Invalid minimum improvement.")

        if mode not in ("min", "max"):
            raise ValueError("Invalid monitoring mode.")

        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode

        self.best_score = None
        self.best_epoch = None
        self.bad_epochs = 0
        self.last_epoch = 0
        self.should_stop = False

    def is_improvement(self, score):
        if self.best_score is None:
            return True

        if self.mode == "max":
            return score > self.best_score + self.min_delta

        return score < self.best_score - self.min_delta

    def step(self, score, epoch):
        score = float(score)

        if not math.isfinite(score):
            raise ValueError("Non-finite monitored score.")

        if type(epoch) is not int or epoch <= self.last_epoch:
            raise ValueError("Invalid evaluation epoch.")

        if self.should_stop:
            raise RuntimeError(
                "Early stopping already triggered."
            )

        improved = self.is_improvement(score)

        if improved:
            self.best_score = score
            self.best_epoch = epoch
            self.bad_epochs = 0

        else:
            self.bad_epochs += 1

        self.last_epoch = epoch

        self.should_stop = (
            self.bad_epochs >= self.patience
        )

        return {
            "epoch": epoch,
            "score": score,
            "improved": improved,
            "best_score": self.best_score,
            "best_epoch": self.best_epoch,
            "bad_epochs": self.bad_epochs,
            "remaining_patience": max(
                0, self.patience - self.bad_epochs
            ),
            "should_stop": self.should_stop,
        }

    def state_dict(self):
        return {
            "patience": self.patience,
            "min_delta": self.min_delta,
            "mode": self.mode,
            "best_score": self.best_score,
            "best_epoch": self.best_epoch,
            "bad_epochs": self.bad_epochs,
            "last_epoch": self.last_epoch,
            "should_stop": self.should_stop,
        }

    def load_state_dict(self, state):
        for key in ("patience", "min_delta", "mode"):
            if state[key] != getattr(self, key):
                raise ValueError(
                    f"Incompatible early stopping setting: {key}"
                )

        for key in ("bad_epochs", "last_epoch"):
            if type(state[key]) is not int or state[key] < 0:
                raise ValueError(f"Invalid state: {key}")

        score = state["best_score"]
        best_epoch = state["best_epoch"]

        if score is not None and not math.isfinite(score):
            raise ValueError("Invalid best score.")

        if (score is None) != (best_epoch is None):
            raise ValueError("Inconsistent best score state.")

        if best_epoch is not None:
            if (
                type(best_epoch) is not int
                or not 1 <= best_epoch <= state["last_epoch"]
            ):
                raise ValueError("Invalid best epoch.")

        expected_stop = (
            state["bad_epochs"] >= self.patience
        )

        if state["should_stop"] != expected_stop:
            raise ValueError("Inconsistent stopping state.")

        for key in (
            "best_score",
            "best_epoch",
            "bad_epochs",
            "last_epoch",
            "should_stop",
        ):
            setattr(self, key, state[key])

    def restore_from_history(
        self,
        history,
        metric="val_top1_accuracy",
    ):
        # Reconstruct patience from committed epoch history.
        self.best_score = None
        self.best_epoch = None
        self.bad_epochs = 0
        self.last_epoch = 0
        self.should_stop = False

        for row in history:
            self.step(row[metric], row["epoch"])

        return self.state_dict()


def build_early_stopping(config):
    return EarlyStopping(
        patience=config.early_stopping_patience,
        min_delta=0.0,
        mode="max",
    )
