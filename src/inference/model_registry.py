"""Read-only inference registry; loading is explicit and never cached here."""
from dataclasses import asdict
from pathlib import Path
from configs.training_config import PROJECT_ROOT
from configs.inference_config import InferenceConfig
from src.evaluation.checkpoint_discovery import discover_experiments, resolve_experiment

class ModelRegistry:
    def __init__(self, project_root=PROJECT_ROOT):
        self.root = Path(project_root).resolve()

    def list_models(self):
        rows = []
        for exp in discover_experiments(self.root):
            row = asdict(exp)
            for key in ('best_path', 'latest_path'):
                row[key] = str(row[key]) if row[key] is not None else None
            row['training_finished'] = exp.finished
            row['inference_ready'] = exp.finished and exp.best_path is not None
            rows.append(row)
        return rows

    def resolve(self, config):
        if not isinstance(config, InferenceConfig):
            raise TypeError('Expected InferenceConfig')
        exp, path = resolve_experiment(config, self.root)
        if not path.resolve().is_relative_to(self.root / 'checkpoints/training'):
            raise ValueError('Checkpoint outside training directory')
        return exp, path

    def load(self, config, *, factory=None, gpu_guard=None):
        self.resolve(config)
        if config.device != 'cpu' and gpu_guard is None:
            raise RuntimeError('CUDA requires a safety guard')
        from src.evaluation.checkpoint_loader import load_checkpoint
        return load_checkpoint(config, self.root, factory=factory, gpu_guard=gpu_guard)
