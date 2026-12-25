"""Bounded CPU-only preprocessing of external images."""
import io
import json
from pathlib import Path
import warnings
import numpy as np
import torch
from PIL import Image, ImageOps
from configs.inference_config import InferenceConfig

STATISTICS_PATH = Path(__file__).resolve().parents[2] / 'outputs/datasets/dataset_statistics.json'
FORMATS = ('JPEG', 'PNG', 'WEBP')

class ImageValidationError(ValueError):
    pass

class ImagePreprocessor:
    def __init__(self, config: InferenceConfig, statistics_path=STATISTICS_PATH):
        self.config = config
        with Path(statistics_path).open(encoding='utf-8') as f:
            stats = json.load(f)['normalization']
        mean, std = (np.asarray(stats[k], dtype=np.float32) for k in ('mean','std'))
        if mean.shape != (3,) or std.shape != (3,) or not np.isfinite(mean).all() or not np.isfinite(std).all() or (std <= 0).any():
            raise ValueError('Invalid training normalization statistics')
        self.mean = torch.from_numpy(mean).view(3,1,1)
        self.std = torch.from_numpy(std).view(3,1,1)

    def preprocess(self, source):
        """Accept encoded bytes or a trusted local path; return tensor and metadata."""
        limit = self.config.max_image_bytes
        if isinstance(source, bytes):
            data = source
        elif isinstance(source, (str, Path)):
            path = Path(source)
            if not path.is_file():
                raise ImageValidationError('Expected a regular image file')
            with path.open('rb') as f:
                data = f.read(limit + 1)
        else:
            raise TypeError('Expected image bytes or local path')
        if not 0 < len(data) <= limit:
            raise ImageValidationError('Invalid encoded image size')
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('error', Image.DecompressionBombWarning)
                with Image.open(io.BytesIO(data), formats=FORMATS) as im:
                    fmt = im.format
                    width, height = im.size
                    if width * height > self.config.max_image_pixels:
                        raise ImageValidationError('Decoded pixel limit exceeded')
                    if getattr(im, 'n_frames', 1) != 1:
                        raise ImageValidationError('Animated images are unsupported')
                    im.verify()
                with Image.open(io.BytesIO(data), formats=FORMATS) as im:
                    im.load()
                    rgb = ImageOps.exif_transpose(im).convert('RGB')
                    resized = rgb.resize((32,32), Image.Resampling.BICUBIC)
                    pixels = np.array(resized, dtype=np.uint8, copy=True)
        except (OSError, SyntaxError, Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
            raise ImageValidationError('Invalid or unsupported image') from exc
        tensor = torch.from_numpy(pixels).permute(2,0,1).float().div_(255)
        tensor = ((tensor-self.mean)/self.std).contiguous()
        if not torch.isfinite(tensor).all():
            raise ImageValidationError('Nonfinite normalized tensor')
        return tensor, {'format':fmt,'original_width':width,'original_height':height,'encoded_bytes':len(data),'image_size':32}
