"""Restore model weights only, never optimizer or RNG state."""
from dataclasses import dataclass
from pathlib import Path
import math
import sys
import torch
from configs.training_config import PROJECT_ROOT
from src.evaluation.checkpoint_discovery import resolve_experiment

@dataclass
class LoadedModel:
    model: torch.nn.Module
    metadata: dict


def registry_factory(**kwargs):
    # Existing registry uses top-level sibling imports.
    directory = str(PROJECT_ROOT / 'src/models')
    if directory not in sys.path:
        sys.path.insert(0, directory)
    from model_registry import build_model
    return build_model(**kwargs)


def load_checkpoint(config, project_root=PROJECT_ROOT, *, factory=None, gpu_guard=None):
    experiment, path = resolve_experiment(config, project_root)
    if config.device != 'cpu' and gpu_guard is None:
        raise RuntimeError('CUDA loading requires an explicit GPU safety guard')
    payload = torch.load(path, map_location='cpu', weights_only=True)
    if not isinstance(payload, dict) or payload.get('checkpoint_version') != 1:
        raise ValueError('Unsupported checkpoint format')
    saved = payload['config']
    if payload.get('model_name') != config.model_name or saved.get('model_name') != config.model_name:
        raise ValueError('Architecture mismatch')
    if saved.get('num_classes') != config.num_classes or saved.get('image_size') != config.image_size:
        raise ValueError('Model dimensions mismatch')
    epoch = payload['epoch']
    if type(epoch) is not int or not 1 <= epoch <= experiment.scheduled_epochs:
        raise ValueError('Invalid checkpoint epoch')
    if config.checkpoint == 'best' and epoch != payload['best_epoch']:
        raise ValueError('Best checkpoint epoch mismatch')
    accuracy = float(payload['best_accuracy'])
    if not math.isfinite(accuracy) or not 0 <= accuracy <= 100:
        raise ValueError('Invalid validation accuracy')
    if experiment.finished and config.checkpoint == 'best' and experiment.best_epoch != epoch:
        raise ValueError('Summary and best checkpoint disagree')
    rate = saved['drop_path_rate']
    if not math.isfinite(rate) or not 0 <= rate < 1:
        raise ValueError('Invalid DropPath rate')
    layout = saved.get('memory_layout', 'contiguous')
    if layout not in ('contiguous', 'channels_last'):
        raise ValueError('Unsupported memory layout')
    state = payload['model_state_dict']
    for key, tensor in state.items():
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f'Invalid state tensor: {key}')
        if tensor.is_floating_point() and not torch.isfinite(tensor).all().item():
            raise ValueError(f'Nonfinite weights: {key}')
    model = (factory or registry_factory)(model_name=config.model_name, num_classes=config.num_classes,
        image_size=config.image_size, drop_path_rate=rate, device='cpu')
    model.load_state_dict(state, strict=True)
    metadata = dict(experiment_id=experiment.experiment_id, model_name=config.model_name,
        checkpoint=str(path), epoch=epoch, best_epoch=payload['best_epoch'], best_accuracy=accuracy,
        training_status=experiment.status, training_finished=experiment.finished, memory_layout=layout,
        device=config.device, parameter_count=sum(p.numel() for p in model.parameters()))
    del state, payload
    model.eval().requires_grad_(False)
    if layout == 'channels_last':
        model.to(memory_format=torch.channels_last)
    if config.device != 'cpu':
        gpu_guard(config)
        model.to(config.device)
        gpu_guard(config)
    return LoadedModel(model, metadata)
