
import math

import torch


def validate_predictions(logits, targets, num_classes):
    if logits.ndim != 2:
        raise ValueError("Logits must have shape [B, C].")

    if logits.shape[1] != num_classes:
        raise ValueError("Incorrect number of classes.")

    if targets.ndim != 1:
        raise ValueError("Targets must have shape [B].")

    if logits.shape[0] != targets.shape[0]:
        raise ValueError("Batch size mismatch.")

    if logits.shape[0] == 0:
        raise ValueError("Empty batch.")

    if targets.dtype != torch.long:
        raise ValueError("Targets must use torch.long.")

    if logits.device != targets.device:
        raise ValueError("Device mismatch.")

    if not logits.is_floating_point():
        raise ValueError("Logits must be floating point.")


@torch.no_grad()
def topk_correct(logits, targets, topk=(1, 5)):
    num_classes = logits.shape[-1]

    validate_predictions(logits, targets, num_classes)

    if not topk or any(
        type(k) is not int or k <= 0 or k > num_classes
        for k in topk
    ):
        raise ValueError("Invalid top-k configuration.")

    predictions = logits.topk(
        max(topk),
        dim=1,
        largest=True,
        sorted=True,
    ).indices

    matches = predictions.eq(targets.unsqueeze(1))

    return {
        k: matches[:, :k].any(dim=1).sum()
        for k in topk
    }


@torch.no_grad()
def topk_accuracy(logits, targets, topk=(1, 5)):
    correct = topk_correct(logits, targets, topk)

    return {
        f"top{k}_accuracy": (
            count.item() / targets.numel() * 100
        )
        for k, count in correct.items()
    }


def safe_divide(numerator, denominator):
    numerator = numerator.to(torch.float64)
    denominator = denominator.to(torch.float64)

    return torch.where(
        denominator > 0,
        numerator / denominator.clamp_min(1e-15),
        torch.zeros_like(numerator),
    )


@torch.no_grad()
def calculate_confusion_matrix(
    predictions,
    targets,
    num_classes=100,
):
    if predictions.shape != targets.shape:
        raise ValueError("Prediction and target shape mismatch.")

    if predictions.ndim != 1:
        raise ValueError("Expected one-dimensional labels.")

    if predictions.dtype != torch.long:
        raise ValueError("Predictions must use torch.long.")

    if targets.dtype != torch.long:
        raise ValueError("Targets must use torch.long.")

    if predictions.device != targets.device:
        raise ValueError("Device mismatch.")

    if num_classes < 2:
        raise ValueError("Invalid class count.")

    invalid = (
        (predictions < 0)
        | (predictions >= num_classes)
        | (targets < 0)
        | (targets >= num_classes)
    )

    if invalid.any().item():
        raise ValueError("Class index out of range.")

    encoded = targets * num_classes + predictions

    matrix = torch.bincount(
        encoded,
        minlength=num_classes ** 2,
    )

    return matrix.reshape(num_classes, num_classes)


@torch.no_grad()
def metrics_from_confusion_matrix(matrix):
    if matrix.ndim != 2:
        raise ValueError("Expected a two-dimensional matrix.")

    if matrix.shape[0] != matrix.shape[1]:
        raise ValueError("Confusion matrix must be square.")

    matrix = matrix.to(dtype=torch.float64, device="cpu")

    if not torch.isfinite(matrix).all().item():
        raise ValueError("Non-finite confusion matrix.")

    if (matrix < 0).any().item():
        raise ValueError("Negative confusion matrix counts.")

    total = matrix.sum()

    if total.item() == 0:
        raise ValueError("Confusion matrix is empty.")

    true_positive = matrix.diag()

    support = matrix.sum(dim=1)
    predicted_count = matrix.sum(dim=0)

    false_positive = predicted_count - true_positive
    false_negative = support - true_positive

    precision = safe_divide(
        true_positive,
        true_positive + false_positive,
    )

    recall = safe_divide(
        true_positive,
        true_positive + false_negative,
    )

    f1 = safe_divide(
        2 * precision * recall,
        precision + recall,
    )

    accuracy = true_positive.sum() / total

    weights = support / total

    macro_precision = precision.mean()
    macro_recall = recall.mean()
    macro_f1 = f1.mean()

    weighted_precision = (precision * weights).sum()
    weighted_recall = (recall * weights).sum()
    weighted_f1 = (f1 * weights).sum()

    micro_precision = safe_divide(
        true_positive.sum(),
        true_positive.sum() + false_positive.sum(),
    )

    micro_recall = safe_divide(
        true_positive.sum(),
        true_positive.sum() + false_negative.sum(),
    )

    micro_f1 = safe_divide(
        2 * micro_precision * micro_recall,
        micro_precision + micro_recall,
    )

    per_class = []

    for index in range(matrix.shape[0]):
        per_class.append({
            "class_index": index,
            "support": int(support[index].item()),
            "predicted_count": int(
                predicted_count[index].item()
            ),
            "true_positive": int(
                true_positive[index].item()
            ),
            "false_positive": int(
                false_positive[index].item()
            ),
            "false_negative": int(
                false_negative[index].item()
            ),
            "precision": precision[index].item(),
            "recall": recall[index].item(),
            "f1_score": f1[index].item(),
        })

    return {
        "total_samples": int(total.item()),
        "correct_predictions": int(
            true_positive.sum().item()
        ),
        "accuracy": accuracy.item() * 100,
        "macro_precision": macro_precision.item(),
        "macro_recall": macro_recall.item(),
        "macro_f1": macro_f1.item(),
        "weighted_precision": weighted_precision.item(),
        "weighted_recall": weighted_recall.item(),
        "weighted_f1": weighted_f1.item(),
        "micro_precision": micro_precision.item(),
        "micro_recall": micro_recall.item(),
        "micro_f1": micro_f1.item(),
        "per_class": per_class,
    }


class ClassificationMetrics:
    def __init__(
        self,
        num_classes=100,
        topk=(1, 5),
        device="cpu",
    ):
        if num_classes < 2:
            raise ValueError("Invalid class count.")

        if not topk or any(
            type(k) is not int or k <= 0 or k > num_classes
            for k in topk
        ):
            raise ValueError("Invalid top-k configuration.")

        self.num_classes = num_classes
        self.topk = tuple(sorted(set(topk)))
        self.device = torch.device(device)

        self.reset()

    def reset(self):
        self.total_samples = 0
        self.total_batches = 0

        self.loss_sum = torch.zeros(
            (),
            dtype=torch.float64,
            device=self.device,
        )

        self.correct = {
            k: torch.zeros(
                (),
                dtype=torch.long,
                device=self.device,
            )
            for k in self.topk
        }

        self.confusion_matrix = torch.zeros(
            self.num_classes,
            self.num_classes,
            dtype=torch.long,
            device=self.device,
        )

    @torch.no_grad()
    def update(self, logits, targets, loss):
        logits = logits.detach()
        targets = targets.detach()

        validate_predictions(
            logits,
            targets,
            self.num_classes,
        )

        batch_size = targets.numel()

        loss_tensor = torch.as_tensor(
            loss,
            dtype=torch.float64,
            device=self.device,
        ).detach()

        if loss_tensor.numel() != 1:
            raise ValueError("Expected scalar mean batch loss.")

        if not torch.isfinite(loss_tensor).item():
            raise ValueError("Non-finite loss.")

        if not torch.isfinite(logits).all().item():
            raise ValueError("Non-finite logits.")

        logits = logits.to(self.device)
        targets = targets.to(self.device)

        correct_counts = topk_correct(
            logits,
            targets,
            self.topk,
        )

        predictions = logits.argmax(dim=1)

        matrix = calculate_confusion_matrix(
            predictions,
            targets,
            self.num_classes,
        )

        self.loss_sum += loss_tensor.reshape(()) * batch_size

        for k, count in correct_counts.items():
            self.correct[k] += count

        self.confusion_matrix += matrix

        self.total_samples += batch_size
        self.total_batches += 1

    @torch.no_grad()
    def compute(self, include_confusion_matrix=True):
        if self.total_samples == 0:
            raise RuntimeError("No metrics have been collected.")

        matrix = self.confusion_matrix.detach().cpu()

        result = metrics_from_confusion_matrix(matrix)

        result["mean_loss"] = (
            self.loss_sum.item() / self.total_samples
        )

        result["total_batches"] = self.total_batches

        for k, count in self.correct.items():
            result[f"top{k}_accuracy"] = (
                count.item() / self.total_samples * 100
            )

        if include_confusion_matrix:
            result["confusion_matrix"] = matrix.tolist()

        return result


def format_metrics(metrics):
    fields = [
        f"Loss: {metrics['mean_loss']:.4f}",
        f"Accuracy: {metrics['accuracy']:.2f}%",
    ]

    if "top5_accuracy" in metrics:
        fields.append(
            f"Top-5: {metrics['top5_accuracy']:.2f}%"
        )

    fields.append(
        f"Macro F1: {metrics['macro_f1']:.4f}"
    )

    return " | ".join(fields)


if __name__ == "__main__":
    torch.manual_seed(42)

    logits = torch.randn(8, 100)
    targets = torch.randint(0, 100, (8,))

    loss = torch.nn.functional.cross_entropy(
        logits, targets
    )

    tracker = ClassificationMetrics()

    tracker.update(logits, targets, loss)

    result = tracker.compute()

    print(format_metrics(result))
    print("Samples:", result["total_samples"])
    print("TITAN - CLASSIFICATION METRICS READY")
