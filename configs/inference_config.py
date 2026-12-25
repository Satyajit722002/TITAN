"""CPU-first configuration for external CIFAR-100 image inference."""
from dataclasses import asdict, dataclass
import math
import re

SUPPORTED_MODELS = ('convnext_tiny', 'convnext_small', 'swin_tiny', 'swin_small')

@dataclass(frozen=True)
class InferenceConfig:
    model_name: str
    experiment_id: str
    device: str = 'cpu'
    checkpoint: str = 'best'
    precision: str = 'fp32'
    image_size: int = 32
    num_classes: int = 100
    top_k: int = 5
    batch_size: int = 16
    max_image_bytes: int = 10 * 1024 * 1024
    max_image_pixels: int = 16_000_000
    confidence_threshold: float = 0.5
    thermal_limit_c: float = 80.0
    min_free_vram_mib: float = 512.0
    allow_partial: bool = False

    def __post_init__(self):
        if self.model_name not in SUPPORTED_MODELS:
            raise ValueError('Unsupported model')
        if not isinstance(self.experiment_id, str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,128}', self.experiment_id) or not self.experiment_id.startswith(self.model_name + '_') or self.experiment_id == self.model_name + '_':
            raise ValueError('Invalid experiment ID')
        if self.device not in ('cpu', 'cuda:0') or self.checkpoint != 'best' or self.precision != 'fp32':
            raise ValueError('Unsupported device, checkpoint or precision')
        for name, low, high in [('image_size',32,32), ('num_classes',100,100), ('top_k',1,100), ('batch_size',1,32), ('max_image_bytes',1,10*1024*1024), ('max_image_pixels',1,16_000_000)]:
            value = getattr(self, name)
            if type(value) is not int or not low <= value <= high:
                raise ValueError(f'Invalid {name}')
        for name, low, high in [('confidence_threshold',0,1), ('thermal_limit_c',1,80), ('min_free_vram_mib',512,4096)]:
            value = getattr(self, name)
            if type(value) not in (int,float) or not math.isfinite(value) or not low <= value <= high:
                raise ValueError(f'Invalid {name}')
        if type(self.allow_partial) is not bool:
            raise ValueError('Invalid partial-training policy')

    def to_dict(self):
        return asdict(self)
