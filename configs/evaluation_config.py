"""Independent, CPU-first evaluation configuration."""
from dataclasses import dataclass, asdict
from pathlib import Path
import math
import re
from configs.training_config import SUPPORTED_MODELS, PROJECT_ROOT

@dataclass(frozen=True)
class EvaluationConfig:
    model_name: str
    experiment_id: str
    checkpoint: str = 'best'
    device: str = 'cpu'
    batch_size: int = 16
    num_workers: int = 0
    seed: int = 42
    precision: str = 'fp32'
    num_classes: int = 100
    image_size: int = 32
    top_k: tuple = (1, 5)
    calibration_bins: int = 15
    thermal_limit_c: float = 80.0
    min_free_vram_mib: float = 512.0
    allow_partial: bool = False

    def __post_init__(self):
        if self.model_name not in SUPPORTED_MODELS:
            raise ValueError('Unsupported model')
        if not re.fullmatch(r'[A-Za-z0-9_-]+', self.experiment_id) or not self.experiment_id.startswith(self.model_name + '_'):
            raise ValueError('Invalid experiment ID')
        if self.checkpoint not in ('best', 'latest') or self.device not in ('cpu', 'cuda:0'):
            raise ValueError('Invalid checkpoint or device')
        if (self.precision, self.num_classes, self.image_size) != ('fp32', 100, 32):
            raise ValueError('Expected CIFAR-100 FP32 configuration')
        for value in (self.batch_size, self.calibration_bins):
            if type(value) is not int or value <= 0:
                raise ValueError('Expected positive integer')
        for value in (self.num_workers, self.seed):
            if type(value) is not int or value < 0:
                raise ValueError('Expected nonnegative integer')
        if self.top_k != (1, 5) or type(self.allow_partial) is not bool:
            raise ValueError('Invalid metric or partial-run policy')
        if not math.isfinite(self.thermal_limit_c) or not 0 < self.thermal_limit_c <= 80:
            raise ValueError('Invalid thermal limit')
        if not math.isfinite(self.min_free_vram_mib) or self.min_free_vram_mib < 512:
            raise ValueError('Invalid VRAM headroom')

    @property
    def pin_memory(self):
        return self.device == 'cuda:0'

    def to_dict(self):
        return asdict(self)
