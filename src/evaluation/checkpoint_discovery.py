"""Read-only discovery of non-smoke training experiments."""
from dataclasses import dataclass
from pathlib import Path
import json
from configs.training_config import PROJECT_ROOT, SUPPORTED_MODELS

@dataclass(frozen=True)
class Experiment:
    experiment_id: str
    model_name: str
    status: str
    completed_epochs: int
    scheduled_epochs: int
    best_epoch: int | None
    best_accuracy: float | None
    best_path: Path | None
    latest_path: Path | None

    @property
    def finished(self):
        return self.status in ('completed', 'early_stopped') and self.completed_epochs > 0


def read_json(path):
    with path.open(encoding='utf-8-sig') as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f'Expected JSON object: {path}')
    return data


def discover_experiments(project_root=PROJECT_ROOT):
    root = Path(project_root)
    reports = root / 'outputs/training/experiments'
    checkpoints = root / 'checkpoints/training'
    found = []
    for folder in sorted(reports.glob('*')):
        if not folder.is_dir() or not (folder / 'config.json').is_file():
            continue
        config = read_json(folder / 'config.json')
        name = config.get('model_name')
        if name not in SUPPORTED_MODELS or not folder.name.startswith(name + '_'):
            continue
        summary_path = folder / 'summary.json'
        summary = read_json(summary_path) if summary_path.is_file() else {}
        best = checkpoints / folder.name / 'best.pt'
        latest = checkpoints / folder.name / 'latest.pt'
        if not (best.is_file() or latest.is_file()):
            continue
        found.append(Experiment(folder.name, name, summary.get('status', 'unknown'),
            int(summary.get('completed_epochs', 0)), int(config['epochs']),
            summary.get('best_epoch'), summary.get('best_accuracy'),
            best if best.is_file() else None, latest if latest.is_file() else None))
    return found


def resolve_experiment(config, project_root=PROJECT_ROOT):
    matches = [e for e in discover_experiments(project_root) if e.experiment_id == config.experiment_id and e.model_name == config.model_name]
    if len(matches) != 1:
        raise FileNotFoundError(config.experiment_id)
    experiment = matches[0]
    if not experiment.finished and not config.allow_partial:
        raise ValueError('Experiment not confirmed finished; partial evaluation requires explicit opt-in')
    path = experiment.best_path if config.checkpoint == 'best' else experiment.latest_path
    if path is None:
        raise FileNotFoundError(f'Missing {config.checkpoint} checkpoint')
    return experiment, path
