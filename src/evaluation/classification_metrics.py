"""Evaluation-only metrics; reuse TITAN's existing classification accumulator."""
import torch
import torch.nn.functional as F
from src.metrics.classification_metrics import ClassificationMetrics, validate_predictions


class EvaluationMetrics:
    def __init__(self, num_classes=100, top_k=(1, 5), expected_samples=None):
        if expected_samples is not None and (type(expected_samples) is not int or expected_samples <= 0):
            raise ValueError('Invalid expected sample count')
        self.expected_samples = expected_samples
        self.num_classes = num_classes
        self.base = ClassificationMetrics(num_classes=num_classes, topk=top_k, device='cpu')
        self.reset()

    def reset(self):
        self.base.reset()
        self.stable_correct = {k: 0 for k in self.base.topk}

    @torch.no_grad()
    def update(self, logits, targets):
        validate_predictions(logits, targets, self.num_classes)
        logits = logits.detach().to(device='cpu', dtype=torch.float64)
        targets = targets.detach().cpu()
        if not torch.isfinite(logits).all().item():
            raise ValueError('Non-finite logits')
        if ((targets < 0) | (targets >= self.num_classes)).any().item():
            raise ValueError('Target outside class range')
        if self.expected_samples is not None and self.base.total_samples + targets.numel() > self.expected_samples:
            raise ValueError('Too many evaluation samples')
        # Unsmoothened cross entropy equals categorical negative log likelihood.
        loss = F.cross_entropy(logits, targets, reduction='mean')
        self.base.update(logits, targets, loss)
        order = logits.argsort(dim=1, descending=True, stable=True)
        for k in self.stable_correct:
            self.stable_correct[k] += int((order[:, :k] == targets[:, None]).any(1).sum())

    def compute(self):
        if self.expected_samples is not None and self.base.total_samples != self.expected_samples:
            raise RuntimeError('Incomplete evaluation sample count')
        result = self.base.compute(include_confusion_matrix=True)
        for k, correct in self.stable_correct.items():
            result[f'top{k}_accuracy'] = 100 * correct / self.base.total_samples
        result['accuracy'] = 100 * sum(result['confusion_matrix'][j][j] for j in range(self.num_classes)) / self.base.total_samples
        result['nll'] = result['mean_loss']
        result['accuracy_unit'] = 'percent'
        result['precision_recall_f1_unit'] = 'fraction'
        return result
