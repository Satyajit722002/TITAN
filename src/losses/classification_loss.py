
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class ClassificationLoss(nn.Module):
    def __init__(
        self,
        num_classes=100,
        label_smoothing=0.1,
        reduction="mean",
    ):
        super().__init__()

        if type(num_classes) is not int or num_classes < 2:
            raise ValueError("At least two classes are required.")

        if not math.isfinite(label_smoothing):
            raise ValueError("Label smoothing must be finite.")

        if not 0 <= label_smoothing < 1:
            raise ValueError("Invalid label smoothing.")

        if reduction not in ("mean", "sum", "none"):
            raise ValueError("Invalid reduction.")

        self.num_classes = num_classes
        self.label_smoothing = label_smoothing
        self.reduction = reduction

    def validate_inputs(self, logits, targets):
        if logits.ndim != 2:
            raise ValueError("Logits must have shape [B, C].")

        if logits.shape[1] != self.num_classes:
            raise ValueError("Incorrect number of classes.")

        if logits.shape[0] == 0:
            raise ValueError("Empty batches are not supported.")

        if targets.ndim != 1:
            raise ValueError("Targets must have shape [B].")

        if logits.shape[0] != targets.shape[0]:
            raise ValueError("Batch size mismatch.")

        if targets.dtype != torch.long:
            raise ValueError("Targets must use torch.long.")

        if not logits.is_floating_point():
            raise ValueError("Logits must be floating point.")

        if logits.device != targets.device:
            raise ValueError("Logits and targets must share a device.")

    def forward(self, logits, targets):
        self.validate_inputs(logits, targets)

        return F.cross_entropy(
            logits,
            targets,
            label_smoothing=self.label_smoothing,
            reduction=self.reduction,
        )

    def extra_repr(self):
        return (
            f"num_classes={self.num_classes}, "
            f"label_smoothing={self.label_smoothing}, "
            f"reduction={self.reduction}"
        )


def build_loss(config, training=True):
    return ClassificationLoss(
        num_classes=config.num_classes,
        label_smoothing=(
            config.label_smoothing if training else 0.0
        ),
        reduction="mean",
    )


def manual_cross_entropy(
    logits,
    targets,
    label_smoothing=0.0,
):
    num_classes = logits.shape[-1]

    log_probabilities = F.log_softmax(logits, dim=-1)

    target_distribution = F.one_hot(
        targets,
        num_classes=num_classes,
    ).to(dtype=log_probabilities.dtype)

    target_distribution = (
        (1 - label_smoothing) * target_distribution
        + label_smoothing / num_classes
    )

    losses = -(
        target_distribution * log_probabilities
    ).sum(dim=-1)

    return losses.mean()


if __name__ == "__main__":
    torch.manual_seed(42)

    logits = torch.randn(4, 100)
    targets = torch.tensor([1, 10, 25, 99])

    criterion = ClassificationLoss()

    actual = criterion(logits, targets)

    expected = manual_cross_entropy(
        logits,
        targets,
        label_smoothing=0.1,
    )

    torch.testing.assert_close(actual, expected)

    print("Classification Loss:", actual.item())
    print("Manual Reference:", expected.item())
    print("Loss Validation: PASSED")
    print("TITAN - CLASSIFICATION LOSS READY")
